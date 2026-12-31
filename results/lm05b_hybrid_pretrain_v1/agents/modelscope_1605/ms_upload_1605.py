#!/usr/bin/env python3
"""Upload the lm05b step-28612 HF export to the user's private ModelScope repo (user request 12-31 15:49; the user's
choices at 16:01: private, the HF export only, repo xiaobudain111/lm05b-hybrid-0.5B-base, license Apache-2.0). Uses the
ModelScope login already saved on this instance; this script reads and prints no token, and cuts query strings out of
every error it prints. It makes no copy of the export: each file is uploaded from its own path.

v2 (red team rt_check_1610: B1, I1, m1, m2): the existence check no longer passes re_raise (a 404 means "does not
exist"; any other answer raises and refuses); every step after the repo is created records its error and exits 3;
visibility is read back without a revision, again right before model.safetensors and at the end, and "ok" needs
visibility 1 every time; --resume re-checks the repo and uploads only the files that are missing or differ.

Files: README.md (model card) and configuration.json from this folder, each checked against a fixed sha256; from
/root/autodl-tmp/exports/lm05b_28612: config.json, generation_config.json, tokenizer_config.json,
modeling_lm05b_floor.py, tokenizer.json and model.safetensors, each checked against lm05b_export.json's files_sha256,
and lm05b_export.json itself, checked against its registered sha256. verify_0900.json is not uploaded (it holds GPU
UUIDs); the model card states its result.

Steps: 1) hash checks; 2) refuse if the repo already exists; 3) create it private, without ModelScope's default
configuration.json (ours is uploaded); 4) read it back and stop unless its visibility is private (1); 5) upload the
files one by one, smallest first, model.safetensors last (visibility re-checked before it); 6) list the repo's files
and compare each name and size with the local file, and the sha256 where the hub reports one (required for
model.safetensors); 7) write the record and print its summary.

    cd /root/autodl-tmp/lm05b_agents/upload_1110 && ionice -c3 nice -n 19 /root/miniconda3/bin/python -I ms_upload_1605.py
    (after an exit 3:) the same command with --resume

Exit: 0 done and verified; 1 unexpected error before the repo was created (traceback printed, query strings cut);
2 refused before the repo was created; 3 the repo exists (created by this script) but a step failed or the check found
a problem (see the record; --resume continues).
"""
import hashlib
import json
import os
import re
import sys
import time
import traceback

REPO = "xiaobudain111/lm05b-hybrid-0.5B-base"
EXPORT = "/root/autodl-tmp/exports/lm05b_28612"
HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "ms_upload_1605.json")
LOCAL_SHA256 = {
    "README.md": "d8981faabd717d7f95462bf7e19447c6ed732a33f464bc31a001346a6b247089",
    "configuration.json": "e96bfb9f0a47277b838389a6eb72733d549756520043894fb9b83463404e7673",
}
EXPORT_INFO = "lm05b_export.json"
EXPORT_INFO_SHA256 = "cad962cc3bff438d63daee8771b369e86f29db2a608b48c1bd205696467324f8"
EXPORT_FILES = ("config.json", "generation_config.json", "tokenizer_config.json", "modeling_lm05b_floor.py",
                "tokenizer.json", "model.safetensors")
PRIVATE = 1  # modelscope.hub.constants.ModelVisibility.PRIVATE


def cut(text):
    """Error text without URL query strings (signed upload addresses) (m2)."""
    return re.sub(r"\?[^\s'\"<>)]*", "?<cut>", str(text))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def say(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def write_record(path, rec):
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(path + ".tmp", path)


def local_files():
    """[(name, path, sha256, size)] after the hash checks, smallest first, model.safetensors last; or an error text."""
    files = []
    for name, want in LOCAL_SHA256.items():
        p = os.path.join(HERE, name)
        h = sha256(p)
        if h != want:
            return "%s has sha256 %s, expected %s" % (name, h[:16], want[:16])
        files.append((name, p, h, os.path.getsize(p)))
    info_p = os.path.join(EXPORT, EXPORT_INFO)
    if sha256(info_p) != EXPORT_INFO_SHA256:
        return "%s is not the registered export record" % info_p
    info = json.load(open(info_p))
    for name in EXPORT_FILES:
        p = os.path.join(EXPORT, name)
        h = sha256(p)
        if h != info["files_sha256"][name]:
            return "%s has sha256 %s, the export record says %s" % (name, h[:16], info["files_sha256"][name][:16])
        files.append((name, p, h, os.path.getsize(p)))
    files.append((EXPORT_INFO, info_p, EXPORT_INFO_SHA256, os.path.getsize(info_p)))
    files.sort(key=lambda x: (x[0] == "model.safetensors", x[3]))
    return files


def visibility(api):
    m = api.get_model(REPO, revision=None)
    return m.get("Visibility") if isinstance(m, dict) else None


def remote_files(api):
    return {(f.get("Path") or f.get("Name")): f for f in api.get_model_files(REPO, recursive=True, use_cookies=True)}


def compare(files, remote):
    problems, todo = [], []
    for name, p, h, size in files:
        r = remote.get(name)
        if r is None:
            problems.append("%s missing on the hub" % name)
            todo.append(name)
            continue
        bad = False
        if int(r.get("Size", -1)) != size:
            problems.append("%s size %s on the hub, %d here" % (name, r.get("Size"), size))
            bad = True
        rsha = (r.get("Sha256") or "").lower()
        if rsha and rsha != h:
            problems.append("%s sha256 %s on the hub, %s here" % (name, rsha[:16], h[:16]))
            bad = True
        if name == "model.safetensors" and not rsha:
            problems.append("model.safetensors has no sha256 on the hub")
            bad = True
        if bad:
            todo.append(name)
    return problems, todo


def upload_and_check(api, files, names, rec, rec_path):
    """Upload the named files (in the order of `files`), with the visibility checks; then compare. Returns the exit."""
    for name, p, h, size in files:
        if name not in names:
            continue
        if name == "model.safetensors":
            v = visibility(api)
            rec["visibility_before_weights"] = v
            if v != PRIVATE:
                rec["stopped"] = "visibility %r before model.safetensors; it was not uploaded" % v
                write_record(rec_path, rec)
                say("STOP: " + rec["stopped"])
                return 3
        t = time.time()
        api.upload_file(path_or_fileobj=p, path_in_repo=name, repo_id=REPO, repo_type="model",
                        commit_message="add %s" % name, disable_tqdm=True)
        rec["files"].append({"name": name, "bytes": size, "sha256": h, "seconds": round(time.time() - t, 1)})
        write_record(rec_path, rec)
        say("uploaded %s (%d B, %.1f s)" % (name, size, time.time() - t))
    remote = remote_files(api)
    problems, _todo = compare(files, remote)
    v = visibility(api)
    if v != PRIVATE:
        problems.append("visibility %r at the end" % v)
    extra = sorted(set(remote) - {x[0] for x in files} - {".gitattributes"})
    rec.update({"remote_files": sorted(remote), "extra_remote_files": extra, "problems": problems,
                "visibility_end": v, "finished": time.strftime("%F %T"), "ok": not problems})
    write_record(rec_path, rec)
    say("remote check: %d files listed, extra %s, problems %s" % (len(remote), extra, problems))
    print(json.dumps({k: rec.get(k) for k in ("repo", "url", "visibility", "visibility_end", "ok", "problems")}),
          flush=True)
    return 0 if not problems else 3


def main(argv) -> int:
    resume = argv[1:] == ["--resume"]
    if argv[1:] and not resume:
        say("refuse: the only option is --resume")
        return 2
    files = local_files()
    if isinstance(files, str):
        say("refuse: " + files)
        return 2
    say("hash checks passed for %d files, %.2f GB" % (len(files), sum(x[3] for x in files) / 1e9))
    from modelscope.hub.api import HubApi
    api = HubApi()
    script = sha256(os.path.abspath(__file__))[:16]
    if resume:
        if not os.path.exists(RECORD) or not json.load(open(RECORD)).get("created"):
            say("refuse: --resume needs %s from a run that created the repo" % RECORD)
            return 2
        rec_path = os.path.join(HERE, "ms_upload_1605_resume_%s.json" % time.strftime("%H%M%S"))
        rec = {"repo": REPO, "script_sha16": script, "started": time.strftime("%F %T"), "resume_of": RECORD,
               "files": [], "created": True}
        try:
            v = visibility(api)
            rec["visibility"] = v
            if v != PRIVATE:
                rec["stopped"] = "visibility %r; nothing was uploaded" % v
                write_record(rec_path, rec)
                say("STOP: " + rec["stopped"])
                return 3
            _problems, todo = compare(files, remote_files(api))
            rec["to_upload"] = todo
            write_record(rec_path, rec)
            say("resume: %d files to upload: %s" % (len(todo), todo))
            return upload_and_check(api, files, set(todo), rec, rec_path)
        except Exception as e:  # noqa: BLE001
            rec["error"] = cut("%s: %s" % (type(e).__name__, e))[:500]
            write_record(rec_path, rec)
            say("ERROR after the repo was created: " + rec["error"])
            return 3
    if os.path.exists(RECORD):
        say("refuse: exists %s (use --resume)" % RECORD)
        return 2
    rec = {"repo": REPO, "script_sha16": script, "started": time.strftime("%F %T"), "files": [], "created": False}
    try:
        exists = api.repo_exists(REPO, repo_type="model")
    except Exception as e:  # noqa: BLE001
        say("refuse: could not look up %s (%s)" % (REPO, cut("%s: %s" % (type(e).__name__, e))[:300]))
        return 2
    if exists:
        say("refuse: %s already exists" % REPO)
        return 2
    url = api.create_repo(REPO, visibility="private", repo_type="model", license="Apache License 2.0",
                          exist_ok=False, create_default_config=False)
    rec["created"] = True
    rec["url"] = str(url)
    write_record(RECORD, rec)
    say("created %s" % url)
    try:
        v = visibility(api)
        rec["visibility"] = v
        if v != PRIVATE:
            rec["stopped"] = "visibility %r is not private; no file was uploaded" % v
            write_record(RECORD, rec)
            say("STOP: " + rec["stopped"])
            return 3
        return upload_and_check(api, files, {x[0] for x in files}, rec, RECORD)
    except Exception as e:  # noqa: BLE001
        rec["error"] = cut("%s: %s" % (type(e).__name__, e))[:500]
        write_record(RECORD, rec)
        say("ERROR after the repo was created: " + rec["error"])
        return 3


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        print(cut(traceback.format_exc()), file=sys.stderr, flush=True)
        sys.exit(1)
