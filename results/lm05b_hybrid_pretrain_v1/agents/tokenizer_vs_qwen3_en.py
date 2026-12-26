import json, os, sys
sys.path.insert(0, "/root/autodl-tmp/lm05b")
from tokenizers import Tokenizer
from lm05b.data.train_tokenizer import iter_texts

# English row of the tokenizer comparison, filled in at the 16:46 check (2026-12-25). The audit file 000_00000
# and the next files had been consumed by the data pass, so the newest complete FineWeb-Edu file is read through
# a hard link that survives the data pass deleting the raw file after tokenizing it.
LABEL = "HuggingFaceFW__fineweb-edu/sample/100BT/000_00006.parquet"
PATH = "/root/autodl-tmp/lm05b_agents/tmp/en_000_00006.parquet"
OUT = "/root/autodl-tmp/tokenizer/fertility_vs_qwen3.json"
toks = {"lm05b_64k": Tokenizer.from_file("/root/autodl-tmp/tokenizer/tokenizer.json"),
        "qwen3_151k": Tokenizer.from_file("/root/autodl-tmp/geo3k_runs/multiagent_v1/rounds/round_4/best_hf/tokenizer.json")}
docs = []
for t in iter_texts(PATH, "text"):
    docs.append(t)
    if len(docs) >= 2000:
        break
nb = sum(len(t.encode("utf-8")) for t in docs)
row = {"file": LABEL, "docs": len(docs), "bytes": nb}
for tn, tk in toks.items():
    nt = sum(len(e.ids) for e in tk.encode_batch(docs, add_special_tokens=False))
    row[tn] = {"tokens": nt, "bytes_per_token": round(nb / nt, 4)}
print("en_fineweb_edu", row["docs"], {k: row[k] for k in toks}, flush=True)
old = json.load(open(OUT))
old["sources"]["en_fineweb_edu"] = row
old["note"] = ("Documents: the first 2000 of the last file of each source at audit time (as fertility.json), "
               "except en_fineweb_edu: its audit file (000_00000) had already been consumed by the data pass, "
               "so the first 2000 documents of 000_00006 (downloaded 2026-12-25 16:45 by the lean60 pass) were used, "
               "the same documents for both tokenizers.")
tmp = OUT + ".tmp"
json.dump(old, open(tmp, "w"), indent=1)
os.replace(tmp, OUT)
print("written", OUT, flush=True)
