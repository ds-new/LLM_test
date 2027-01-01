#!/usr/bin/env python3
"""Proposal v3 (proposal_c_code_1245.md a43ea402426286ae; adopted by the user 2026-12-31 12:13): the documents of the
code, math and Chinese half of framing (c). Selection only: no model is loaded and nothing is scored.

For each domain (code: data/tok/code; zh: data/tok/zh_fineweb_edu; math: data/tok/finemath), from its single val file:
- documents as check_1010_did201.py finds them: from a separator to the next one (or the file's end), kept when they
  have at least 32 tokens with the separator;
- exact copies by check_1010_did201.py's test (blake2b-8 of the document's native uint16 bytes, separator included,
  computed only for training documents whose (length, first two tokens) key matches a val document's) against every
  train shard of the nine sources: stage 1 fineweb_edu, zh_fineweb_edu, code, finemath, wiki; anneal
  fineweb_edu_score4, zh_fineweb_edu_score4, code_anneal, finemath4. Copies are counted per source and in total, and the
  duplicate rate is reported;
- among the documents without a copy in any source, 201 drawn with numpy default_rng(SEED + k) (k = 0, 1, 2 for code,
  zh, math) without replacement, then sorted by position;
- for each selected document: its scored tokens (the first 1025 tokens at most, separator first, so at most 1024
  predicted), the text of the predicted tokens decoded with our tokenizer (skip_special_tokens=False), its UTF-8 byte
  count and the text's sha256 (the scorers decode again and must match it);
- a descriptive distribution from the text only: code, pygments' guess_lexer name on the first 4000 characters; Chinese
  and math, the share of CJK characters and whether LaTeX markers occur.
Writes /root/autodl-tmp/lm05b_agents/c3_1230/c3sel_1230.json through a .tmp file; refuses to overwrite it.
    cd /root/autodl-tmp/lm05b_agents/c3_1230 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 nice -n 19 \
        /root/autodl-tmp/envs/lm05b_eval/bin/python -I c3sel_1230.py > c3sel_1230.log 2>&1
"""
import hashlib
import json
import os
import re
import resource
import sys
import time

import numpy as np

BASE = "/root/autodl-tmp/data/tok/"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "c3sel_1230.json")
TOKENIZER = "/root/autodl-tmp/tokenizer/tokenizer.json"
DOMAINS = (("code", "code"), ("zh", "zh_fineweb_edu"), ("math", "finemath"))
SOURCES = ("fineweb_edu", "zh_fineweb_edu", "code", "finemath", "wiki",
           "fineweb_edu_score4", "zh_fineweb_edu_score4", "code_anneal", "finemath4")
SEED = 20261231
N_SEL = 201
MAXLEN = 1024
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LATEX = re.compile(r"\\(frac|begin|end|sum|int|sqrt|left|right|cdot|alpha|beta|theta|pi)\b|\$")


def meta(d):
    return json.load(open(BASE + d + "/meta.json"))


def sha16_file(path):
    hh = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            hh.update(chunk)
    return hh.hexdigest()[:16]


# --- check_1010_did201.py's document and copy test, unchanged
def docs_of(a, sep):
    s = np.flatnonzero(a == sep)
    e = np.append(s[1:], len(a)) if len(s) else s
    k = (e - s) >= 32
    return s[k], e[k]


def keys_of(a, s, e):
    L = (e - s).astype(np.uint64)
    t1 = np.zeros(len(s), np.uint64); t2 = np.zeros(len(s), np.uint64)
    ok1 = (s + 1) < e; ok2 = (s + 2) < e
    t1[ok1] = a[s[ok1] + 1]; t2[ok2] = a[s[ok2] + 2]
    return (L << np.uint64(32)) | (t1 << np.uint64(16)) | t2


def h(x):
    return hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).digest()


def main() -> int:
    if os.path.exists(OUT):
        print("refuse: exists " + OUT, file=sys.stderr)
        return 2
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("refuse: run with CUDA_VISIBLE_DEVICES= (CPU only)", file=sys.stderr)
        return 2
    t0 = time.time()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    metas = {d: meta(d) for d in SOURCES}
    seps = {int(metas[d].get("sep_token_id", 0)) for d in SOURCES}
    dts = {metas[d]["dtype"] for d in SOURCES}
    if seps != {0} or dts != {"uint16"}:
        print(f"refuse: separators {seps} or dtypes {dts} differ from 0 / uint16", file=sys.stderr)
        return 2
    sep = 0
    # val documents of the three domains
    val = {}
    for name, d in DOMAINS:
        m = metas[d]
        if len(m.get("val", [])) != 1:
            print(f"refuse: {d} has {len(m.get('val', []))} val files", file=sys.stderr)
            return 2
        v = m["val"][0]
        path = BASE + d + "/" + v["file"]
        va = np.asarray(np.memmap(path, dtype=np.uint16, mode="r", shape=(int(v["n_tokens"]),)))
        vs, ve = docs_of(va, sep)
        vh = [h(va[vs[i]:ve[i]]) for i in range(len(vs))]
        val[name] = {"source": d, "file": v["file"], "path": path, "n_tokens": int(v["n_tokens"]),
                     "file_sha16": sha16_file(path), "va": va, "vs": vs, "ve": ve, "vh": vh,
                     "keys": keys_of(va, vs, ve)}
        print(f"{name}: {d}/{v['file']}, {int(v['n_tokens']):,} tokens, {len(vs):,} documents >= 32 tokens", flush=True)
    all_keys = np.unique(np.concatenate([val[n]["keys"] for n, _ in DOMAINS]))
    # one pass over every train shard of the nine sources
    found = {d: set() for d in SOURCES}
    shards = {}
    for d in SOURCES:
        md = metas[d]
        n_tok = 0
        for sh in md["train"]:
            a = np.memmap(BASE + d + "/" + sh["file"], dtype=np.uint16, mode="r", shape=(int(sh["n_tokens"]),))
            s, e = docs_of(a, sep)
            for i in np.flatnonzero(np.isin(keys_of(a, s, e), all_keys)).tolist():
                found[d].add(h(a[s[i]:e[i]]))
            n_tok += int(sh["n_tokens"])
            del a
        shards[d] = {"shards": len(md["train"]), "train_tokens": n_tok, "meta_sha16": sha16_file(BASE + d + "/meta.json"),
                     "candidate_hashes": len(found[d])}
        print(f"  scanned {d}: {len(md['train'])} shards, {n_tok:,} tokens, {len(found[d]):,} candidate hashes "
              f"({time.time() - t0:.0f}s)", flush=True)
    out = {"what": "proposal v3 document selection (code, zh, math); no scores", "seed": SEED, "n_sel": N_SEL,
           "maxlen": MAXLEN, "sources": SOURCES, "sources_info": shards, "tokenizer": TOKENIZER,
           "tokenizer_sha16": sha16_file(TOKENIZER), "domains": {}}
    try:
        from pygments.lexers import guess_lexer
    except ImportError:
        guess_lexer = None
    for k, (name, d) in enumerate(DOMAINS):
        V = val[name]
        n = len(V["vs"])
        src_of = [[s for s in SOURCES if V["vh"][i] in found[s]] for i in range(n)]
        copy = [i for i in range(n) if src_of[i]]
        clean = [i for i in range(n) if not src_of[i]]
        by_src = {s: sum(1 for i in range(n) if s in src_of[i]) for s in SOURCES}
        if len(clean) < N_SEL:
            print(f"refuse: {name} has only {len(clean)} clean documents", file=sys.stderr)
            return 2
        rng = np.random.default_rng(SEED + k)
        sel = sorted(int(x) for x in rng.choice(np.array(clean, dtype=np.int64), size=N_SEL, replace=False))
        rows, dist = [], {}
        for j, i in enumerate(sel):
            s0, e0 = int(V["vs"][i]), int(V["ve"][i])
            toks = np.asarray(V["va"][s0:min(e0, s0 + MAXLEN + 1)]).astype(np.int64)
            text = tok.decode(toks[1:].tolist(), skip_special_tokens=False)
            b = text.encode("utf-8")
            row = {"j": j, "doc": i, "start": s0, "end": e0, "doc_tokens": e0 - s0, "tokens_scored": int(len(toks) - 1),
                   "bytes": len(b), "text_sha16": hashlib.sha256(b).hexdigest()[:16],
                   "doc_hash": V["vh"][i].hex()}
            if name == "code":
                lang = "unknown"
                if guess_lexer is not None:
                    try:
                        lang = guess_lexer(text[:4000]).name
                    except Exception:  # noqa: BLE001 descriptive only
                        lang = "unknown"
                row["lexer_guess"] = lang
                dist[lang] = dist.get(lang, 0) + 1
            else:
                nchar = max(len(text), 1)
                row["cjk_share"] = round(len(CJK.findall(text)) / nchar, 4)
                row["latex"] = bool(LATEX.search(text))
            rows.append(row)
        if name != "code":
            shares = sorted(r["cjk_share"] for r in rows)
            dist = {"cjk_share_median": shares[len(shares) // 2], "docs_cjk_over_half": sum(1 for x in shares if x > 0.5),
                    "docs_with_latex": sum(1 for r in rows if r["latex"])}
        out["domains"][name] = {
            "source": d, "val_file": V["file"], "val_tokens": V["n_tokens"], "val_file_sha16": V["file_sha16"],
            "docs_ge32": n, "docs_with_copy": len(copy), "duplicate_rate": len(copy) / n, "copies_by_source": by_src,
            "docs_clean": len(clean), "seed": SEED + k, "selected": rows,
            "tokens_scored_total": sum(r["tokens_scored"] for r in rows), "bytes_total": sum(r["bytes"] for r in rows),
            "distribution": dist}
        print(f"{name}: {len(copy)} of {n} documents have an exact copy ({100 * len(copy) / n:.2f}%; by source "
              f"{ {s: c for s, c in by_src.items() if c} }); {len(clean)} clean; 201 drawn (seed {SEED + k}); "
              f"{out['domains'][name]['tokens_scored_total']:,} scored tokens, {out['domains'][name]['bytes_total']:,} bytes; "
              f"distribution {json.dumps(dist, ensure_ascii=False)[:300]}", flush=True)
    out["script_sha16"] = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    out["python"] = sys.version.split()[0]
    out["numpy"] = np.__version__
    out["seconds"] = round(time.time() - t0, 1)
    out["peak_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024, 2)
    out["time"] = time.strftime("%F %T")
    with open(OUT + ".tmp", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(f"wrote {OUT} ({out['seconds']}s, peak RSS {out['peak_rss_gib']} GiB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
