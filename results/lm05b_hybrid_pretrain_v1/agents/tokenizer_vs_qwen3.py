import json, os, sys
sys.path.insert(0, "/root/autodl-tmp/lm05b")
from tokenizers import Tokenizer
from lm05b.data.train_tokenizer import iter_texts

R = "/root/autodl-tmp/raw"
# the last file of each source at audit time (14:28), as lm05b.data.train_tokenizer.fertility_report reads it
files_all = {
    "en_fineweb_edu": R + "/HuggingFaceFW__fineweb-edu/sample/100BT/000_00001.parquet",
    "zh_fineweb_edu": R + "/opencsg__Fineweb-Edu-Chinese-V2.1/3_4/000023.parquet",
    "code_web": R + "/OpenCoder-LLM__opc-fineweb-code-corpus/data/train-00002-of-00510.parquet",
    "math": R + "/HuggingFaceTB__finemath/finemath-3plus/train-00000-of-00128.parquet",
    "zh_wiki": R + "/wikimedia__wikipedia/20231101.zh/train-00001-of-00006.parquet",
}
files = {"en_fineweb_edu": files_all["en_fineweb_edu"]}
toks = {"lm05b_64k": Tokenizer.from_file("/root/autodl-tmp/tokenizer/tokenizer.json"),
        "qwen3_151k": Tokenizer.from_file("/root/autodl-tmp/geo3k_runs/multiagent_v1/rounds/round_4/best_hf/tokenizer.json")}
out = {"vocab": {k: v.get_vocab_size() for k, v in toks.items()}, "sources": {}}
for name, path in files.items():
    if not os.path.exists(path):
        print(name, "missing", path); continue
    docs = []
    for t in iter_texts(path, "text"):
        docs.append(t)
        if len(docs) >= 2000:
            break
    nb = sum(len(t.encode("utf-8")) for t in docs)
    row = {"file": path.replace(R + "/", ""), "docs": len(docs), "bytes": nb}
    for tn, tk in toks.items():
        nt = sum(len(e.ids) for e in tk.encode_batch(docs, add_special_tokens=False))
        row[tn] = {"tokens": nt, "bytes_per_token": round(nb / nt, 4)}
    out["sources"][name] = row
    print(name, row["docs"], {k: row[k] for k in toks})
old = json.load(open("/root/autodl-tmp/tokenizer/fertility_vs_qwen3.json"))
old["sources"].update(out["sources"]); old["note"] = "en_fineweb_edu: 000_00000 (the audit file) was already consumed by the data pass; 000_00001 used instead, same docs for both tokenizers"
json.dump(old, open("/root/autodl-tmp/tokenizer/fertility_vs_qwen3.json", "w"), indent=1)
