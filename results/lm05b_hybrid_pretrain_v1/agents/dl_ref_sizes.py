import os, sys, json, re
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
d = json.load(open("dl_ref_refs.json"))
for r in ["allenai/DataDecide-fineweb-edu-530M", "allenai/DataDecide-dclm-baseline-530M"]:
    br = d[r]["branches"]
    for seed in ["default", "small-aux-2", "small-aux-3"]:
        steps = sorted(int(m.group(1)) for b in br for m in [re.match(r"step(\d+)-seed-" + seed + "$", b)] if m)
        print(r.split("/")[1], seed, len(steps), "max", steps[-1] if steps else None, "near30B", [s for s in steps if 24000 <= s <= 36000])
def size(repo, rev):
    try:
        info = api.model_info(repo, revision=rev, files_metadata=True)
        files = [(s.rfilename, s.size or 0) for s in info.siblings]
        tot = sum(x[1] for x in files)
        big = [(n, round(sz / 1e9, 3)) for n, sz in files if sz > 5e6]
        return round(tot / 1e9, 3), big
    except Exception as e:
        return "ERR " + repr(e)[:200], []
print("open-sci nemotron iter_0008000", size("open-sci/open-sci-ref-v0.01-0.4b-nemotron-hq-300B-4096", "iter_0008000"))
print("DataDecide fwedu step32500", size("allenai/DataDecide-fineweb-edu-530M", "step32500-seed-default"))
try:
    p = hf_hub_download("open-sci/open-sci-ref-v0.01-0.4b-nemotron-hq-300B-4096", "README.md")
    t = open(p, encoding="utf-8", errors="replace").read()
    for line in t.splitlines():
        l = line.lower()
        if any(k in l for k in ["batch", "warmup", "schedul", "cosine", "wsd", "cooldown", "learning rate", "lr ", "tokens per", "iteration"]):
            print("README:", line[:220])
except Exception as e:
    print("README ERR", repr(e)[:200])
