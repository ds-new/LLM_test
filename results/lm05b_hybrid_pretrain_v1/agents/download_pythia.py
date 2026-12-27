import os
import sys
import time

sys.path.insert(0, "/root/autodl-tmp/lm05b")
from lm05b.data import fetch as F  # noqa: E402  (range downloads with retries and size checks)

# Pythia-410M checkpoints for the same-compute baseline (2,097,152 tokens per Pythia step):
# step14000 = 29.4B tokens (same tokens as lm05b's 30B), step19000 = 39.8B (about the same 6*N*D compute),
# step143000 = 300B (final, reference). Tokenizer files come from main (identical across checkpoints).
# Files are fetched through the mirror's resolve URLs: its /api route answered 429 (shared quota) at 17:21.
EP = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
REPO, ROOT = "EleutherAI/pythia-410m", "/root/autodl-tmp/models/pythia-410m"
revs = sys.argv[1:] or ["step14000", "step19000", "step143000"]
jobs = [("main", ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"])]
jobs += [(r, ["config.json", "model.safetensors"]) for r in revs]
for rev, files in jobs:
    for fn in files:
        local = os.path.join(ROOT, rev, fn)
        if os.path.exists(local):
            continue
        url = f"{EP}/{REPO}/resolve/{rev}/{fn}"
        for attempt in range(6):
            t0 = time.time()
            try:
                F.fetch_url(url, local, None, connections=8)
                mb = os.path.getsize(local) / 1e6
                print(f"[pythia] {rev}/{fn}: {mb:.1f} MB in {time.time() - t0:.0f}s", flush=True)
                break
            except Exception as e:
                print(f"[pythia] {rev}/{fn} attempt {attempt + 1} failed: {e!r}", flush=True)
                time.sleep(30 * (attempt + 1))
        else:
            raise SystemExit(f"[pythia] {rev}/{fn}: download failed")
print("[pythia] all downloads done", flush=True)
