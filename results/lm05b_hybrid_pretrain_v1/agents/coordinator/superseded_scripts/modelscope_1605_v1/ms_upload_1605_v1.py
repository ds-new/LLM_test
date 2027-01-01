#!/usr/bin/env python3
"""Upload the lm05b step-28612 HF export to the user's private ModelScope repo (user request 12-31 15:49; the user's
choices at 16:01: private, the HF export only, repo xiaobudain111/lm05b-hybrid-0.5B-base, license Apache-2.0). Uses the
ModelScope login already saved on this instance; this script reads and prints no token. It makes no copy of the export:
each file is uploaded from its own path.

Files: README.md (model card) and configuration.json from this folder, each checked against a fixed sha256; from
/root/autodl-tmp/exports/lm05b_28612: config.json, generation_config.json, tokenizer_config.json,
modeling_lm05b_floor.py, tokenizer.json and model.safetensors, each checked against lm05b_export.json's files_sha256,
and lm05b_export.json itself, checked against its registered sha256. verify_0900.json is not uploaded (it holds a GPU
UUID); the model card states its result.

Steps: 1) hash checks; 2) refuse if the repo already exists (a lookup error also refuses); 3) create the repo private,
without ModelScope's default configuration.json (ours is uploaded); 4) read the new repo back and stop unless its
visibility is private (1); 5) upload the files one by one, smallest first, model.safetensors last; 6) list the repo's
files and compare each name and size with the local file, and the sha256 where the hub reports one (required for
model.safetensors); 7) write ms_upload_1605.json and print its summary.

    cd /root/autodl-tmp/lm05b_agents/upload_1110 && ionice -c3 nice -n 19 /root/miniconda3/bin/python -I ms_upload_1605.py

Exit: 0 done and verified; 1 unexpected error (traceback printed); 2 refused before the repo was created;
3 the repo was created but a later step failed (see the record).
"""
import hashlib
import json
import os
import sys
import time
import traceback

REPO = "xiaobudain111/lm05b-hybrid-0.5B-base"
EXPORT = "/root/autodl-tmp/exports/lm05b_28612"
HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "ms_upload_1605.json")
LOCAL_SHA256 = {
    "README.md": "75a4e8700281daff211fe433cf41726591e77322495bdfac6ef24642fcba699c",
    "configuration.json": "e96bfb9f0a47277b838389a6eb72733d549756520043894fb9b83463404e7673",
}
EXPORT_INFO = "lm05b_export.json"
EXPORT_INFO_SHA256 = "cad962cc3bff438d63daee8771b369e86f29db2a608b48c1bd205696467324f8"
EXPORT_FILES = ("config.json", "generation_config.json", "tokenizer_config.json", "modeling_lm05b_floor.py",
                "tokenizer.json", "model.safetensors")
PRIVATE = 1  # modelscope.hub.constants.ModelVisibility.PRIVATE


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def say(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def write_record(rec):
    with open(RECORD + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(RECORD + ".tmp", RECORD)


def main() -> int:
    if os.path.exists(RECORD):
        say("refuse: exists " + RECORD)
        return 2
    t0 = time.time()
    rec = {"repo": REPO, "script_sha16": sha256(os.path.abspath(__file__))[:16], "started": time.strftime("%F %T"),
           "files": [], "created": False}
    # 1) hash checks
    files = []
    for name, want in LOCAL_SHA256.items():
        p = os.path.join(HERE, name)
        h = sha256(p)
        if h != want:
            say("refuse: %s has sha256 %s, expected %s" % (name, h[:16], want[:16]))
            return 2
        files.append((name, p, h, os.path.getsize(p)))
    info_p = os.path.join(EXPORT, EXPORT_INFO)
    if sha256(info_p) != EXPORT_INFO_SHA256:
        say("refuse: %s is not the registered export record" % info_p)
        return 2
    info = json.load(open(info_p))
    for name in EXPORT_FILES:
        p = os.path.join(EXPORT, name)
        h = sha256(p)
        if h != info["files_sha256"][name]:
            say("refuse: %s has sha256 %s, the export record says %s" % (name, h[:16], info["files_sha256"][name][:16]))
            return 2
        files.append((name, p, h, os.path.getsize(p)))
    files.append((EXPORT_INFO, info_p, EXPORT_INFO_SHA256, os.path.getsize(info_p)))
    files.sort(key=lambda x: (x[0] == "model.safetensors", x[3]))
    say("hash checks passed for %d files, %.2f GB" % (len(files), sum(x[3] for x in files) / 1e9))

    from modelscope.hub.api import HubApi
    api = HubApi()
    # 2) the repo must not exist yet
    try:
        exists = api.repo_exists(REPO, repo_type="model", re_raise=True)
    except Exception as e:  # noqa: BLE001
        say("refuse: could not look up %s (%s: %s)" % (REPO, type(e).__name__, str(e)[:200]))
        return 2
    if exists:
        say("refuse: %s already exists" % REPO)
        return 2
    # 3) create it private
    url = api.create_repo(REPO, visibility="private", repo_type="model", license="Apache License 2.0",
                          exist_ok=False, create_default_config=False)
    rec["created"] = True
    rec["url"] = str(url)
    write_record(rec)
    say("created %s" % url)
    # 4) it must read back as private before any file goes up
    m = api.get_model(REPO)
    vis = m.get("Visibility") if isinstance(m, dict) else None
    rec["visibility"] = vis
    if vis != PRIVATE:
        rec["stopped"] = "visibility %r is not private; no file was uploaded" % vis
        write_record(rec)
        say("STOP: " + rec["stopped"])
        return 3
    # 5) upload, smallest first
    for name, p, h, size in files:
        t = time.time()
        api.upload_file(path_or_fileobj=p, path_in_repo=name, repo_id=REPO, repo_type="model",
                        commit_message="add %s" % name, disable_tqdm=True)
        rec["files"].append({"name": name, "bytes": size, "sha256": h, "seconds": round(time.time() - t, 1)})
        write_record(rec)
        say("uploaded %s (%d B, %.1f s)" % (name, size, time.time() - t))
    # 6) compare with what the hub lists
    remote = {}
    for f in api.get_model_files(REPO, recursive=True, use_cookies=True):
        remote[f.get("Path") or f.get("Name")] = f
    problems = []
    for name, p, h, size in files:
        r = remote.get(name)
        if r is None:
            problems.append("%s missing on the hub" % name)
            continue
        if int(r.get("Size", -1)) != size:
            problems.append("%s size %s on the hub, %d here" % (name, r.get("Size"), size))
        rsha = (r.get("Sha256") or "").lower()
        if rsha and rsha != h:
            problems.append("%s sha256 %s on the hub, %s here" % (name, rsha[:16], h[:16]))
        if name == "model.safetensors" and not rsha:
            problems.append("model.safetensors has no sha256 on the hub")
    extra = sorted(set(remote) - {x[0] for x in files} - {".gitattributes"})
    rec.update({"remote_files": sorted(remote), "extra_remote_files": extra, "problems": problems,
                "seconds": round(time.time() - t0, 1), "finished": time.strftime("%F %T"), "ok": not problems})
    write_record(rec)
    say("remote check: %d files listed, extra %s, problems %s" % (len(remote), extra, problems))
    print(json.dumps({k: rec[k] for k in ("repo", "url", "visibility", "ok", "problems", "seconds")}), flush=True)
    return 0 if not problems else 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
