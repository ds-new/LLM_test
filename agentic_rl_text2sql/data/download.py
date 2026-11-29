#!/usr/bin/env python3
"""Download models / datasets for the ARL project from ModelScope (idempotent, resumable,
space-checked, verified). Only needs the `modelscope` package (CLI or SDK) + stdlib.

  python3 download.py list                    # show the resource table
  python3 download.py probe   [ids|groups]    # list remote files+sizes, no download
  python3 download.py download [ids|groups]   # default group: core
  python3 download.py verify  [ids|groups]
  python3 download.py extract-spider [--from spider_ms|omnisql|hf_spider]

Groups: core (ModelScope, needed for step 1+2), fallback (needs decision-agent approval:
22 GB OmniSQL zip, or Hugging Face via hf-mirror).
Layout: models -> $ARL_ROOT/models/<name>, raw datasets -> $ARL_ROOT/data/raw/<name>,
markers  -> <dir>/.arl_complete.json, logs/state -> $ARL_ROOT/state/data/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile

ARL_ROOT = os.environ.get("ARL_ROOT", "/root/autodl-tmp/arl")
DATA = os.path.join(ARL_ROOT, "data")
MODELS = os.path.join(ARL_ROOT, "models")
STATE = os.path.join(ARL_ROOT, "state", "data")
MAX_FRACTION_OF_FREE = 0.70  # ARL_BRIEF §3: stop if a step needs > 70 % of free space
GB = 1024 ** 3

# expected sizes: bytes, with source. "est" = estimate, not verified on ModelScope.
RESOURCES = {
    "qwen3_4b_instruct": dict(group="core", src="modelscope", kind="model", repo="Qwen/Qwen3-4B-Instruct-2507",
                              dir=os.path.join(MODELS, "Qwen3-4B-Instruct-2507"), size=8.06e9, check="model",
                              size_src="HF Qwen/Qwen3-4B-Instruct-2507 tree: 8.06 GB"),
    "dapo_openr1": dict(group="core", src="modelscope", kind="dataset", repo="open-r1/DAPO-Math-17k-Processed",
                        dir=os.path.join(DATA, "raw", "DAPO-Math-17k-Processed"), size=12.5e6, check="rows",
                        min_rows=17000, size_src="HF open-r1/DAPO-Math-17k-Processed: 12.5 MB"),
    "aime_ms": dict(group="core", src="modelscope", kind="dataset", repo="AI-ModelScope/aime_2024",
                    dir=os.path.join(DATA, "raw", "aime_2024_ai-modelscope"), size=1e6, check="rows", min_rows=30,
                    size_src="est (30 rows)"),
    "aime_h4": dict(group="core", src="modelscope", kind="dataset", repo="HuggingFaceH4/aime_2024",
                    dir=os.path.join(DATA, "raw", "aime_2024_h4"), size=1e6, check="rows", min_rows=30,
                    size_src="HF HuggingFaceH4/aime_2024: 81,670 B parquet"),
    "retool_sft": dict(group="core", src="modelscope", kind="dataset", repo="AI-ModelScope/ReTool-SFT",
                       dir=os.path.join(DATA, "raw", "ReTool-SFT"), size=5.1e6, check="rows", min_rows=2000,
                       size_src="HF JoeYing/ReTool-SFT: 5.1 MB"),
    "spider_ms": dict(group="core", src="modelscope", kind="dataset", repo="yuchen/Spider",
                      dir=os.path.join(DATA, "raw", "spider_ms_yuchen"), size=2.0e9, check="spider",
                      size_src="est; official spider_data.zip is 206 MB (HF HAL-9001/spider-databases)"),
    # ---- fallbacks: only after decision-agent approval -------------------------------
    "omnisql": dict(group="fallback", src="modelscope", kind="dataset", repo="seeklhy/OmniSQL-datasets",
                    dir=os.path.join(DATA, "raw", "OmniSQL-datasets"), size=22.2e9, check="files",
                    size_src="HF seeklhy/OmniSQL-datasets data.zip: 22.2 GB"),
    "hf_spider": dict(group="fallback", src="hf-mirror", kind="dataset", repo="HAL-9001/spider-databases",
                      dir=os.path.join(DATA, "raw", "spider_hf_hal9001"), size=0.21e9, check="files",
                      sha256={"spider_data.zip": "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"},
                      size_src="HF page: 206 MB, sha256 listed on card"),
    "hf_retool_sft_model": dict(group="fallback", src="hf-mirror", kind="model",
                                repo="font-info/qwen3-4b-sft-SGLang-RL",
                                dir=os.path.join(MODELS, "qwen3-4b-sft-SGLang-RL"), size=8.84e9, check="model",
                                size_src="HF commit 50ce0e6: shards 4,862,372,272 + 3,960,522,232 B"),
}
GROUPS = {g: [k for k, v in RESOURCES.items() if v["group"] == g] for g in ("core", "fallback")}


# --------------------------------------------------------------------------- helpers
def log(msg):
    line = time.strftime("%F %T ") + msg
    print(line, flush=True)
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, "download.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def resolve(names):
    if not names:
        names = ["core"]
    out = []
    for n in names:
        if n in GROUPS:
            out += GROUPS[n]
        elif n in RESOURCES:
            out.append(n)
        else:
            sys.exit(f"unknown resource/group {n!r}; known: {list(RESOURCES)} + {list(GROUPS)}")
    return list(dict.fromkeys(out))


def dir_bytes(d):
    tot = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


def local_files(d):
    out = {}
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if not x.startswith(".") and x != "._____temp"]
        for f in files:
            if f.startswith(".arl_") or f.startswith(".mdl") or f.startswith(".msc") or f == ".mv":
                continue
            p = os.path.join(root, f)
            out[os.path.relpath(p, d)] = os.path.getsize(p)
    return out


def sha256_file(p, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_space(path, need_bytes, what, force=False):
    os.makedirs(path, exist_ok=True)
    free = shutil.disk_usage(path).free
    log(f"[space] {what}: need ~{need_bytes / GB:.2f} GiB, free {free / GB:.2f} GiB on {path}")
    if need_bytes > MAX_FRACTION_OF_FREE * free and not force:
        raise SystemExit(f"STOP: {what} needs {need_bytes / GB:.2f} GiB > 70% of free "
                         f"{free / GB:.2f} GiB. Report to decision agent (or --force-space).")


# --------------------------------------------------------------------------- remote listing
def _http_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "arl-data/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def remote_files(res):
    """[{path,size,sha256}] for blobs, or raise. Tries the SDK first, then the REST API.
    NOTE: endpoint shapes are from the ModelScope SDK/REST as known on 2026-11; not verified
    from the cloud (no network). On failure the raw error is recorded in the probe file."""
    repo, kind = res["repo"], res["kind"]
    errors = []
    try:
        from modelscope.hub.api import HubApi  # noqa: PLC0415
        api = HubApi()
        if kind == "model":
            files = api.get_model_files(repo, recursive=True)
        else:
            owner, name = repo.split("/", 1)
            files = None
            if hasattr(api, "get_dataset_files"):
                try:
                    files = api.get_dataset_files(repo, recursive=True)
                except TypeError:
                    files = api.get_dataset_files(repo_id=repo, recursive=True)
            elif hasattr(api, "list_repo_tree"):
                files = api.list_repo_tree(dataset_name=name, namespace=owner, revision="master",
                                           root_path="/", recursive=True)
            if files is None:
                raise RuntimeError("no dataset listing method on HubApi")
            if isinstance(files, dict):
                files = files.get("Data", {}).get("Files", files.get("Files", []))
        return _norm_listing(files)
    except Exception as e:  # noqa: BLE001
        errors.append(f"sdk: {type(e).__name__}: {e}")
    try:
        if kind == "model":
            url = ("https://www.modelscope.cn/api/v1/models/" + repo +
                   "/repo/files?Revision=master&Recursive=True")
            files = _http_json(url)["Data"]["Files"]
        else:
            files, page = [], 1
            while True:
                url = ("https://www.modelscope.cn/api/v1/datasets/" + repo + "/repo/tree?" +
                       urllib.parse.urlencode({"Revision": "master", "Root": "/", "Recursive": "True",
                                               "PageNumber": page, "PageSize": 500}))
                batch = _http_json(url)["Data"]["Files"]
                files += batch
                if len(batch) < 500:
                    break
                page += 1
        return _norm_listing(files)
    except Exception as e:  # noqa: BLE001
        errors.append(f"rest: {type(e).__name__}: {e}")
    raise RuntimeError("; ".join(errors))


def _norm_listing(files):
    out = []
    for f in files:
        if not isinstance(f, dict):
            continue
        typ = str(f.get("Type", f.get("type", "blob"))).lower()
        if typ in ("tree", "dir", "folder"):
            continue
        path = f.get("Path") or f.get("path") or f.get("Name")
        out.append({"path": path, "size": int(f.get("Size", f.get("size", -1)) or 0),
                    "sha256": f.get("Sha256") or f.get("sha256")})
    return out


def probe(rid):
    res = RESOURCES[rid]
    rec = {"id": rid, "repo": res["repo"], "src": res["src"], "time": time.strftime("%F %T")}
    if res["src"] != "modelscope":
        rec["note"] = "not a ModelScope resource; skipped"
    else:
        try:
            files = remote_files(res)
            rec["ok"] = True
            rec["n_files"] = len(files)
            rec["total_bytes"] = sum(max(0, f["size"]) for f in files)
            rec["files"] = files
            if rid == "spider_ms":
                rec["spider_check"] = spider_listing_check(files)
        except Exception as e:  # noqa: BLE001
            rec["ok"] = False
            rec["error"] = str(e)
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, f"probe_{rid}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    short = {k: v for k, v in rec.items() if k != "files"}
    log(f"[probe] {json.dumps(short, ensure_ascii=False)[:2000]}")
    return rec


def spider_listing_check(files):
    paths = [f["path"] for f in files]
    sqlite = [p for p in paths if p.endswith(".sqlite")]
    zips = [p for p in paths if p.lower().endswith(".zip")]
    names = {os.path.basename(p) for p in paths}
    return {"n_sqlite": len(sqlite), "zips": zips,
            "has": {n: n in names for n in ("tables.json", "dev.json", "train_spider.json",
                                             "train_others.json", "test.json")},
            "complete_unzipped": len(sqlite) >= 166 and {"tables.json", "dev.json", "train_spider.json"} <= names,
            "verdict_hint": ("usable as-is" if len(sqlite) >= 166 else
                             "has zip(s): download + extract-spider, then verify" if zips else
                             "NOT complete (no .sqlite, no zip) -> use fallback")}


# --------------------------------------------------------------------------- download
def _run(cmd, env=None, logname="dl"):
    os.makedirs(STATE, exist_ok=True)
    lp = os.path.join(STATE, f"{logname}.log")
    log(f"[run] {' '.join(cmd)}  (log: {lp})")
    with open(lp, "a", encoding="utf-8") as lf:
        return subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)


def fetch(rid, retries=3):
    res = RESOURCES[rid]
    os.makedirs(res["dir"], exist_ok=True)
    env = dict(os.environ)
    for attempt in range(1, retries + 1):
        if res["src"] == "modelscope":
            # modelscope >= 1.40 CLI (verified on machine 2026-11-26):
            #   modelscope download [--repo-type {model,dataset}] [--local-dir D] repo_id
            rc = _run(["modelscope", "download", "--repo-type", res["kind"], "--local-dir", res["dir"],
                       res["repo"]], env, f"dl_{rid}") if shutil.which("modelscope") else 127
            if rc == 2:  # argparse error -> older CLI syntax
                flag = "--model" if res["kind"] == "model" else "--dataset"
                rc = _run(["modelscope", "download", flag, res["repo"], "--local_dir", res["dir"]],
                          env, f"dl_{rid}")
            if rc != 0:
                log(f"[dl] CLI rc={rc}; trying SDK snapshot_download")
                rc = _sdk_download(res)
        else:  # hf-mirror fallback
            env["HF_ENDPOINT"] = env.get("HF_ENDPOINT", "https://hf-mirror.com")
            exe = shutil.which("hf") or shutil.which("huggingface-cli")
            if not exe:
                raise SystemExit("huggingface_hub CLI not found (pip install huggingface_hub)")
            cmd = [exe, "download", res["repo"], "--local-dir", res["dir"]]
            if res["kind"] == "dataset":
                cmd[2:2] = ["--repo-type", "dataset"]
            rc = _run(cmd, env, f"dl_{rid}")
        if rc == 0:
            return True
        log(f"[dl] {rid} attempt {attempt}/{retries} failed rc={rc}; retry in {20 * attempt}s")
        time.sleep(20 * attempt)
    return False


def _sdk_download(res):
    try:
        if res["kind"] == "model":
            from modelscope import snapshot_download  # noqa: PLC0415
            snapshot_download(res["repo"], local_dir=res["dir"])
        else:
            try:
                from modelscope.hub.snapshot_download import dataset_snapshot_download  # noqa: PLC0415
                dataset_snapshot_download(res["repo"], local_dir=res["dir"])
            except ImportError:
                from modelscope import snapshot_download  # noqa: PLC0415
                snapshot_download(res["repo"], repo_type="dataset", local_dir=res["dir"])
        return 0
    except Exception as e:  # noqa: BLE001
        log(f"[dl] SDK failed: {type(e).__name__}: {e}")
        return 1


# --------------------------------------------------------------------------- verify
def verify_safetensors(p):
    size = os.path.getsize(p)
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 100 * 1024 * 1024:
            return f"bad header length {n}"
        hdr = json.loads(f.read(n))
    end = max((v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__"), default=0)
    if 8 + n + end != size:
        return f"size mismatch: header says {8 + n + end}, file {size}"
    return None


def verify(rid, full_hash=False, deep=False):
    res = RESOURCES[rid]
    d = res["dir"]
    problems, info = [], {}
    if not os.path.isdir(d):
        return {"ok": False, "problems": ["missing dir"]}
    loc = local_files(d)
    info["n_files"], info["bytes"] = len(loc), sum(loc.values())
    pf = os.path.join(STATE, f"probe_{rid}.json")
    if os.path.isfile(pf):
        pr = json.load(open(pf, encoding="utf-8"))
        if pr.get("ok"):
            for f in pr["files"]:
                if f["path"] in (".gitattributes",):
                    continue
                if f["path"] not in loc:
                    problems.append(f"missing {f['path']}")
                elif f["size"] > 0 and loc[f["path"]] != f["size"]:
                    problems.append(f"size {f['path']}: local {loc[f['path']]} != remote {f['size']}")
                elif f.get("sha256") and (full_hash or f["size"] < 200 * 1024 ** 2):
                    if sha256_file(os.path.join(d, f["path"])) != f["sha256"]:
                        problems.append(f"sha256 mismatch {f['path']}")
            info["checked_against_remote_listing"] = True
    for name, h in (res.get("sha256") or {}).items():
        p = os.path.join(d, name)
        if not os.path.isfile(p) or sha256_file(p) != h:
            problems.append(f"sha256 mismatch/missing {name}")
    chk = res["check"]
    if chk == "model":
        for need in ("config.json", "tokenizer_config.json"):
            if need not in loc:
                problems.append(f"missing {need}")
        st = [f for f in loc if f.endswith(".safetensors")]
        if not st:
            problems.append("no safetensors")
        idx = os.path.join(d, "model.safetensors.index.json")
        if os.path.isfile(idx):
            wm = set(json.load(open(idx))["weight_map"].values())
            miss = wm - set(st)
            if miss:
                problems.append(f"index references missing shards {sorted(miss)}")
        for f in st:
            e = verify_safetensors(os.path.join(d, f))
            if e:
                problems.append(f"{f}: {e}")
        info["shards"] = len(st)
        if deep:
            try:
                from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415
                AutoConfig.from_pretrained(d)
                tok = AutoTokenizer.from_pretrained(d)
                info["tokenizer_vocab"] = len(tok)
            except Exception as e:  # noqa: BLE001
                problems.append(f"transformers load failed: {e}")
    elif chk == "rows":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import prep_retool  # noqa: PLC0415
        try:
            n = sum(1 for _ in prep_retool.iter_rows(d))
            info["rows"] = n
            if n < res.get("min_rows", 1):
                problems.append(f"only {n} rows < {res['min_rows']}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"read failed: {type(e).__name__}: {e}")
    elif chk == "spider":
        info["spider"] = verify_spider_tree(d)
        zips = [f for f in loc if f.lower().endswith(".zip")]
        if not info["spider"]["ok"] and zips:
            for z in zips:  # raw download is a zip: check it opens and lists .sqlite members
                try:
                    with zipfile.ZipFile(os.path.join(d, z)) as zf:
                        bad = zf.testzip() if full_hash else None
                        n_sql = sum(1 for n in zf.namelist() if n.endswith(".sqlite"))
                    info.setdefault("zips", {})[z] = {"n_sqlite_members": n_sql, "crc_bad": bad}
                    if bad:
                        problems.append(f"zip CRC error in {z}: {bad}")
                except zipfile.BadZipFile as e:
                    problems.append(f"bad zip {z}: {e}")
            info["next_step"] = "python3 download.py extract-spider --from " + rid
        elif not info["spider"]["ok"]:
            problems.append("spider tree incomplete (zip not yet extracted? run extract-spider) : "
                            + json.dumps(info["spider"]["missing"]))
    ok = not problems
    rec = {"id": rid, "repo": res["repo"], "ok": ok, "problems": problems[:50], "info": info,
           "time": time.strftime("%F %T")}
    if ok:
        with open(os.path.join(d, ".arl_complete.json"), "w", encoding="utf-8") as f:
            json.dump(rec | {"files": loc}, f, ensure_ascii=False, indent=1)
    log(f"[verify] {rid}: ok={ok} {json.dumps(info, ensure_ascii=False)[:600]} {problems[:5]}")
    return rec


def verify_spider_tree(d):
    import sqlite3  # noqa: PLC0415
    roots = []
    for root, dirs, files in os.walk(d):
        if "tables.json" in files and "database" in dirs:
            roots.append(root)
    if not roots:
        return {"ok": False, "missing": ["tables.json+database/ not found"]}
    root = roots[0]
    need = ["tables.json", "dev.json", "train_spider.json", "train_others.json"]
    missing = [n for n in need if not os.path.isfile(os.path.join(root, n))]
    dbdir = os.path.join(root, "database")
    dbs = sorted(x for x in os.listdir(dbdir) if os.path.isfile(os.path.join(dbdir, x, x + ".sqlite")))
    bad = []
    for x in dbs:
        try:
            c = sqlite3.connect("file:" + os.path.join(dbdir, x, x + ".sqlite") + "?mode=ro", uri=True)
            if c.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                bad.append(x)
            c.close()
        except Exception:  # noqa: BLE001
            bad.append(x)
    ref = set()
    for n in ("dev.json", "train_spider.json", "train_others.json"):
        p = os.path.join(root, n)
        if os.path.isfile(p):
            ref |= {e["db_id"] for e in json.load(open(p, encoding="utf-8"))}
    miss_db = sorted(ref - set(dbs))
    if miss_db:
        missing.append(f"{len(miss_db)} referenced dbs missing: {miss_db[:10]}")
    return {"ok": not missing and not bad, "root": root, "n_db": len(dbs), "bad_db": bad,
            "missing": missing, "n_referenced_db": len(ref),
            "has_test": os.path.isfile(os.path.join(root, "test.json"))}


# --------------------------------------------------------------------------- spider extraction
def safe_extract(zpath, dest, member_filter=None):
    with zipfile.ZipFile(zpath) as z:
        members = [m for m in z.infolist() if not m.filename.startswith("__MACOSX")
                   and (member_filter is None or member_filter(m.filename))]
        need = sum(m.file_size for m in members)
        check_space(dest, need, f"extract {os.path.basename(zpath)} ({len(members)} members)")
        dest_abs = os.path.abspath(dest)
        for m in members:
            target = os.path.abspath(os.path.join(dest, m.filename))
            if not target.startswith(dest_abs + os.sep) and target != dest_abs:
                raise SystemExit(f"unsafe zip member {m.filename!r}")
            if m.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            if os.path.isfile(target) and os.path.getsize(target) == m.file_size:
                continue  # idempotent
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(m) as src, open(target + ".part", "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            os.replace(target + ".part", target)
    log(f"[extract] {zpath} -> {dest}: {len(members)} members, {need / GB:.2f} GiB")


def extract_spider(source):
    res = RESOURCES[source]
    dest = os.path.join(DATA, "spider_raw", source)
    zips = []
    for root, _, files in os.walk(res["dir"]):
        zips += [os.path.join(root, f) for f in files if f.lower().endswith(".zip")]
    if not zips:
        log(f"[extract] no zip in {res['dir']}; assuming already unpacked")
        return res["dir"]
    flt = None
    if source == "omnisql":
        # only the Spider part of OmniSQL's data.zip (data/spider/...)
        flt = lambda n: "/spider/" in ("/" + n)  # noqa: E731
    for zp in sorted(zips):
        safe_extract(zp, dest, flt)
    # nested zips inside the extracted tree (e.g. spider_data.zip inside a folder)
    for root, _, files in os.walk(dest):
        for f in files:
            if f.lower().endswith(".zip"):
                safe_extract(os.path.join(root, f), os.path.join(root, f[:-4] + "_unzipped"))
    return dest


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "probe", "download", "verify", "extract-spider"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--from", dest="src", default="spider_ms")
    ap.add_argument("--force-space", action="store_true")
    ap.add_argument("--full-hash", action="store_true", help="sha256 every file (slow for 8 GB)")
    ap.add_argument("--deep", action="store_true", help="also load tokenizer/config via transformers")
    ap.add_argument("--redownload", action="store_true", help="ignore .arl_complete.json marker")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        for k, v in RESOURCES.items():
            print(f"{k:22s} {v['group']:8s} {v['src']:10s} {v['repo']:40s} ~{v['size'] / 1e9:6.2f} GB  "
                  f"-> {v['dir']}   [{v['size_src']}]")
        return
    if a.cmd == "extract-spider":
        print(extract_spider(a.src))
        rid = a.src
        d = os.path.join(DATA, "spider_raw", rid)
        print(json.dumps(verify_spider_tree(d if os.path.isdir(d) else RESOURCES[rid]["dir"]), indent=1))
        return
    ids = resolve(a.names)
    if any(RESOURCES[i]["group"] == "fallback" for i in ids) and a.cmd == "download" \
            and os.environ.get("ARL_ALLOW_FALLBACK") != "1":
        sys.exit("fallback resources need decision-agent approval: set ARL_ALLOW_FALLBACK=1")
    summary = {}
    for rid in ids:
        res = RESOURCES[rid]
        if a.cmd == "probe":
            summary[rid] = {k: v for k, v in probe(rid).items() if k != "files"}
        elif a.cmd == "verify":
            summary[rid] = verify(rid, a.full_hash, a.deep)
        else:
            marker = os.path.join(res["dir"], ".arl_complete.json")
            if os.path.isfile(marker) and not a.redownload:
                v = verify(rid)
                if v["ok"]:
                    log(f"[skip] {rid} already complete")
                    summary[rid] = v
                    continue
            if res["src"] == "modelscope" and not os.path.isfile(os.path.join(STATE, f"probe_{rid}.json")):
                probe(rid)
            pf = os.path.join(STATE, f"probe_{rid}.json")
            total = res["size"]
            if os.path.isfile(pf):
                pr = json.load(open(pf, encoding="utf-8"))
                if pr.get("ok") and pr.get("total_bytes"):
                    total = pr["total_bytes"]
            have = dir_bytes(res["dir"]) if os.path.isdir(res["dir"]) else 0
            check_space(res["dir"], max(0, total - have) * 1.05, f"download {rid}", a.force_space)
            ok = fetch(rid)
            summary[rid] = verify(rid, a.full_hash, a.deep) if ok else {"ok": False, "problems": ["download failed"]}
    os.makedirs(STATE, exist_ok=True)
    with open(os.path.join(STATE, f"{a.cmd}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    bad = [k for k, v in summary.items() if v.get("ok") is False]
    print(json.dumps({k: v.get("ok") for k, v in summary.items()}, indent=1))
    if bad:
        sys.exit(f"FAILED: {bad}")


if __name__ == "__main__":
    main()
