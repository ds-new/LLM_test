import os, sys, json
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import HfApi
api = HfApi()
repos = ["open-sci/open-sci-ref-v0.01-0.4b-nemotron-hq-300B-4096", "open-sci/open-sci-ref-v0.01-0.4b-dclm-300B-4096",
         "allenai/DataDecide-fineweb-edu-530M", "allenai/DataDecide-dclm-baseline-530M"]
out = {}
for r in repos:
    try:
        refs = api.list_repo_refs(r)
        out[r] = {"branches": sorted(b.name for b in refs.branches), "tags": sorted(t.name for t in refs.tags)}
    except Exception as e:
        out[r] = "ERR " + repr(e)[:300]
json.dump(out, open(sys.argv[1], "w"), indent=1)
for r, v in out.items():
    if isinstance(v, str):
        print(r, v); continue
    b = v["branches"]
    print(r, "branches", len(b), "tags", len(v["tags"]))
    print("   first:", b[:6])
    print("   last:", b[-6:])
