import os, sys, json
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import HfApi
api = HfApi()
out = {}
for author, q in [("open-sci", "0.4b"), ("allenai", "DataDecide")]:
    try:
        out[author] = sorted(m.id for m in api.list_models(author=author, search=q, limit=1000))
    except Exception as e:
        out[author] = "ERR " + repr(e)[:300]
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, v in out.items():
    if isinstance(v, str):
        print(k, v); continue
    print(k, len(v))
    for x in v:
        lx = x.lower()
        if k == "open-sci" or ("530m" in lx and ("fineweb" in lx or "dclm" in lx)):
            print("  ", x)
