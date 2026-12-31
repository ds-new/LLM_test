# Download the approved reference checkpoints (user approval 12-28 08:41) to the data disk.
import os, sys, time, json, shutil
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import HfApi, snapshot_download
api = HfApi()
items = [
    ("allenai/DataDecide-fineweb-edu-530M", "step32500-seed-default", "datadecide-fwedu-530m_step32500", 2.40),
    ("open-sci/open-sci-ref-v0.01-0.4b-nemotron-hq-300B-4096", "iter_0006000", "osr001-0.4b-nemotron-hq_iter6000", 0.82),
    ("open-sci/open-sci-ref-v0.01-0.4b-nemotron-hq-300B-4096", "iter_0008000", "osr001-0.4b-nemotron-hq_iter8000", 0.82),
    ("open-sci/open-sci-ref-v0.01-0.4b-dclm-300B-4096", "iter_0006000", "osr001-0.4b-dclm_iter6000", 0.82),
    ("open-sci/open-sci-ref-v0.01-0.4b-dclm-300B-4096", "iter_0008000", "osr001-0.4b-dclm_iter8000", 0.82),
]
root = "/root/autodl-tmp/models/refs"
MIN_FREE_GB = 30.0
os.makedirs(root, exist_ok=True)
for repo, rev, name, est in items:
    free = shutil.disk_usage("/root/autodl-tmp").free / 1e9
    if free - est < MIN_FREE_GB:
        print("STOP disk guard", name, "free", round(free, 1), "GB", flush=True)
        break
    dest = os.path.join(root, name)
    t0 = time.time()
    ok = False
    for attempt in range(4):
        try:
            snapshot_download(repo, revision=rev, local_dir=dest, max_workers=2)
            ok = True
            break
        except Exception as e:
            print("retry", name, attempt, repr(e)[:200], flush=True)
            time.sleep(60)
    if not ok:
        print("FAILED", name, flush=True)
        continue
    try:
        sha = api.model_info(repo, revision=rev).sha
    except Exception as e:
        sha = "unknown: " + repr(e)[:100]
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(dest) for f in fs)
    json.dump({"repo": repo, "revision": rev, "commit": sha, "bytes": sz, "downloaded": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(dest, "SOURCE.json"), "w"), indent=1)
    print("done", name, round(sz / 1e9, 3), "GB", int(time.time() - t0), "s", "commit", str(sha)[:12], flush=True)
print("ALL DONE", flush=True)
