# Download the final checkpoints of DataDecide-fineweb-edu-300M and -530M to the data disk (user approval 12-28 16:01,
# decision-sheet item 9 options B + C). The final default-seed branch is found from the repo's refs; every LFS file is
# checked against the sha256 that the hub lists for it; SOURCE.json records repo, branch, commit, bytes and the checks.
# Nothing in the repos is executed (DataDecide uses the old hf_olmo format; check_1415_ddconv.py converts it).
# Only the weights, config and tokenizer files: training/optim.pt (3.0 GB and 4.8 GB, optimizer state) is not needed.
import os, re, sys, json, time, shutil, hashlib
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi, snapshot_download
api = HfApi()
root = "/root/autodl-tmp/models/refs"
MIN_FREE_GB = 25.0
repos = [("allenai/DataDecide-fineweb-edu-300M", "datadecide-fwedu-300m"),
         ("allenai/DataDecide-fineweb-edu-530M", "datadecide-fwedu-530m")]
os.makedirs(root, exist_ok=True)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

for repo, short in repos:
    refs = api.list_repo_refs(repo)
    steps = sorted((int(m.group(1)), b.name) for b in refs.branches for m in [re.match(r"step(\d+)-seed-default$", b.name)] if m)
    print(repo, len(refs.branches), "branches;", len(steps), "default-seed steps; last three", steps[-3:], flush=True)
    step, rev = steps[-1]
    info = api.model_info(repo, revision=rev, files_metadata=True)
    files = [(s.rfilename, s.size, (s.lfs.sha256 if s.lfs else None)) for s in info.siblings if not s.rfilename.startswith("training/")]
    tot = sum((f[1] or 0) for f in files)
    print("  revision", rev, "commit", info.sha[:12], "files", len(files), "bytes", tot, flush=True)
    free = shutil.disk_usage("/root/autodl-tmp").free / 1e9
    if free - tot / 1e9 < MIN_FREE_GB:
        print("STOP disk guard: free", round(free, 1), "GB", flush=True)
        break
    dest = os.path.join(root, "%s_step%d" % (short, step))
    t0 = time.time(); ok = False
    for attempt in range(4):
        try:
            snapshot_download(repo, revision=info.sha, local_dir=dest, max_workers=2, ignore_patterns=["training/*"])
            ok = True
            break
        except Exception as e:
            print("  retry", attempt, repr(e)[:200], flush=True)
            time.sleep(60)
    if not ok:
        print("FAILED", repo, flush=True)
        continue
    checks = {}
    for name, size, lsha in files:
        p = os.path.join(dest, name)
        if not os.path.exists(p):
            checks[name] = "missing"; continue
        if os.path.getsize(p) != size:
            checks[name] = "size %d != %d" % (os.path.getsize(p), size); continue
        if lsha:
            checks[name] = "sha256 ok" if sha256(p) == lsha else "sha256 MISMATCH"
        else:
            checks[name] = "size ok"
    bad = [k for k, v in checks.items() if not v.endswith("ok")]
    json.dump({"repo": repo, "revision": rev, "step": step, "commit": info.sha, "bytes": tot, "checks": checks,
               "downloaded": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(dest, "SOURCE.json"), "w"), indent=1)
    print("  done", dest.split("/")[-1], round(tot / 1e9, 3), "GB", int(time.time() - t0), "s;", "all files verified" if not bad else "PROBLEMS: %s" % bad, flush=True)
print("ALL DONE", flush=True)
