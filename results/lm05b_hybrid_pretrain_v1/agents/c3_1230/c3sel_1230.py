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
- head copies (red team rt_check_1235 I1; an addition to the adopted proposal, stricter): a document whose first
  min(64, L - 1) predicted tokens equal those of any training document in the nine sources (prefilter on the first four
  predicted tokens, then blake2b-8 of the head with its length) is counted as a head copy; exact and head copies are
  both reported per source, and both are left out of the pool;
- exact duplicates within the val split: only the first occurrence of a document hash stays in the pool;
- among the remaining documents, 201 drawn with numpy default_rng(SEED + k) (k = 0, 1, 2 for code, zh, math) without
  replacement, then sorted by position;
- for each selected document: its scored tokens (the first 1025 tokens at most, separator first, so at most 1024
  predicted), the text of the predicted tokens decoded with our tokenizer (skip_special_tokens=False), its UTF-8 byte
  count, the text's sha256 (the scorers decode again and must match it), the number of U+FFFD characters and whether the
  text ends with one (a cut inside a multi-byte character), and a 160-character preview for reading before scoring;
- a descriptive distribution from the text only: code, the share of lines with code punctuation and pygments'
  guess_lexer name on the first 4000 characters (a weak hint: the code source is code-related web pages, OpenCoder's
  opc-fineweb-code-corpus, not repository files); Chinese and math, the share of CJK characters, $...$ pairs and LaTeX
  commands.
The tokenizer's sha256 must equal every source meta.json's tokenizer_sha256_16 where the field exists.
Writes /root/autodl-tmp/lm05b_agents/c3_1230/c3sel_1230.json through a .tmp file; refuses to overwrite it.
    cd /root/autodl-tmp/lm05b_agents/c3_1230 && ionice -c3 nice -n 19 bash ../cloze_0900/env_0900.sh cpu \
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
LATEX_CMD = re.compile(r"\\(frac|begin|end|sum|int|sqrt|left|right|cdot|alpha|beta|theta|pi|times|le|ge)\b")
DOLLAR_PAIR = re.compile(r"\$[^$\n]{1,200}\$")
CODE_LINE = re.compile(r"[{};()=<>\[\]]|^\s*(def|class|import|from|return|if|for|while|#include|public|function|var|let|const)\b")
HEAD = 64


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


def head_keys_of(a, s, e):
    """Prefilter key for head copies: the first four predicted tokens (documents have >= 32 tokens)."""
    k = np.zeros(len(s), np.uint64)
    for o in range(1, 5):
        k = (k << np.uint64(16)) | a[s + o].astype(np.uint64)
    return k


def head_hash(a, s0, e0):
    n = min(HEAD, int(e0 - s0) - 1)
    return hashlib.blake2b(n.to_bytes(2, "little") + np.ascontiguousarray(a[s0 + 1:s0 + 1 + n]).tobytes(),
                           digest_size=8).digest()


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
    tok_sha = sha16_file(TOKENIZER)
    bad_tok = {d: metas[d]["tokenizer_sha256_16"] for d in SOURCES
               if metas[d].get("tokenizer_sha256_16") not in (None, tok_sha)}
    if bad_tok:
        print(f"refuse: tokenizer {tok_sha} differs from meta.json {bad_tok}", file=sys.stderr)
        return 2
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
        hh = [head_hash(va, vs[i], ve[i]) for i in range(len(vs))]
        val[name] = {"source": d, "file": v["file"], "path": path, "n_tokens": int(v["n_tokens"]),
                     "file_sha16": sha16_file(path), "va": va, "vs": vs, "ve": ve, "vh": vh, "hh": hh,
                     "keys": keys_of(va, vs, ve), "hkeys": head_keys_of(va, vs, ve)}
        print(f"{name}: {d}/{v['file']}, {int(v['n_tokens']):,} tokens, {len(vs):,} documents >= 32 tokens", flush=True)
    all_keys = np.unique(np.concatenate([val[n]["keys"] for n, _ in DOMAINS]))
    all_hkeys = np.unique(np.concatenate([val[n]["hkeys"] for n, _ in DOMAINS]))
    # one pass over every train shard of the nine sources: exact-copy and head-copy candidates
    found = {d: set() for d in SOURCES}
    hfound = {d: set() for d in SOURCES}
    shards = {}
    for d in SOURCES:
        md = metas[d]
        n_tok = 0
        for sh in md["train"]:
            a = np.memmap(BASE + d + "/" + sh["file"], dtype=np.uint16, mode="r", shape=(int(sh["n_tokens"]),))
            s, e = docs_of(a, sep)
            for i in np.flatnonzero(np.isin(keys_of(a, s, e), all_keys)).tolist():
                found[d].add(h(a[s[i]:e[i]]))
            for i in np.flatnonzero(np.isin(head_keys_of(a, s, e), all_hkeys)).tolist():
                hfound[d].add(head_hash(a, s[i], e[i]))
            n_tok += int(sh["n_tokens"])
            del a
        shards[d] = {"shards": len(md["train"]), "train_tokens": n_tok, "meta_sha16": sha16_file(BASE + d + "/meta.json"),
                     "candidate_hashes": len(found[d]), "head_candidate_hashes": len(hfound[d])}
        print(f"  scanned {d}: {len(md['train'])} shards, {n_tok:,} tokens, {len(found[d]):,} exact and "
              f"{len(hfound[d]):,} head candidates ({time.time() - t0:.0f}s)", flush=True)
    out = {"what": "proposal v3 document selection (code, zh, math); no scores", "seed": SEED, "n_sel": N_SEL,
           "maxlen": MAXLEN, "head_tokens": HEAD, "sources": SOURCES, "sources_info": shards, "tokenizer": TOKENIZER,
           "tokenizer_sha16": tok_sha, "domains": {}}
    try:
        import pygments
        from pygments.lexers import guess_lexer
        out["pygments"] = pygments.__version__
    except ImportError:
        guess_lexer = None
        out["pygments"] = None
    for k, (name, d) in enumerate(DOMAINS):
        V = val[name]
        n = len(V["vs"])
        src_of = [[s for s in SOURCES if V["vh"][i] in found[s]] for i in range(n)]
        hsrc_of = [[s for s in SOURCES if V["hh"][i] in hfound[s]] for i in range(n)]
        copy = [i for i in range(n) if src_of[i]]
        hcopy = [i for i in range(n) if hsrc_of[i] and not src_of[i]]
        by_src = {s: sum(1 for i in range(n) if s in src_of[i]) for s in SOURCES}
        hby_src = {s: sum(1 for i in range(n) if s in hsrc_of[i]) for s in SOURCES}
        seen, dup_in_val, clean = set(), 0, []
        for i in range(n):
            if src_of[i] or hsrc_of[i]:
                continue
            if V["vh"][i] in seen:
                dup_in_val += 1
                continue
            seen.add(V["vh"][i])
            clean.append(i)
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
                   "doc_hash": V["vh"][i].hex(), "replacement_chars": text.count("\ufffd"),
                   "ends_with_replacement": text.endswith("\ufffd"),
                   "preview": text[:160].replace("\n", "\\n")}
            if name == "code":
                lang = "unknown"
                if guess_lexer is not None:
                    try:
                        lang = guess_lexer(text[:4000]).name
                    except Exception:  # noqa: BLE001 descriptive only
                        lang = "unknown"
                row["lexer_guess"] = lang
                dist[lang] = dist.get(lang, 0) + 1
                lines = [ln for ln in text.splitlines() if ln.strip()]
                row["code_line_share"] = round(sum(1 for ln in lines if CODE_LINE.search(ln)) / max(len(lines), 1), 3)
            else:
                nchar = max(len(text), 1)
                row["cjk_share"] = round(len(CJK.findall(text)) / nchar, 4)
                row["latex_commands"] = len(LATEX_CMD.findall(text))
                row["dollar_pairs"] = len(DOLLAR_PAIR.findall(text))
            rows.append(row)
        if name != "code":
            shares = sorted(r["cjk_share"] for r in rows)
            dist = {"cjk_share_median": shares[len(shares) // 2], "docs_cjk_over_half": sum(1 for x in shares if x > 0.5),
                    "docs_with_latex_commands": sum(1 for r in rows if r["latex_commands"]),
                    "docs_with_dollar_pairs": sum(1 for r in rows if r["dollar_pairs"])}
        else:
            cl = sorted(r["code_line_share"] for r in rows)
            dist = {"lexer_guess": dist, "code_line_share_median": cl[len(cl) // 2],
                    "docs_code_lines_over_half": sum(1 for x in cl if x > 0.5)}
        out["domains"][name] = {
            "source": d, "val_file": V["file"], "val_tokens": V["n_tokens"], "val_file_sha16": V["file_sha16"],
            "docs_ge32": n, "docs_with_copy": len(copy), "duplicate_rate": len(copy) / n, "copies_by_source": by_src,
            "docs_with_head_copy_only": len(hcopy), "head_copy_rate": len(hcopy) / n, "head_copies_by_source": hby_src,
            "dup_within_val_dropped": dup_in_val, "docs_clean": len(clean), "seed": SEED + k, "selected": rows,
            "docs_with_replacement_char": sum(1 for r in rows if r["replacement_chars"]),
            "tokens_scored_total": sum(r["tokens_scored"] for r in rows), "bytes_total": sum(r["bytes"] for r in rows),
            "distribution": dist}
        print(f"{name}: {len(copy)} of {n} documents have an exact copy ({100 * len(copy) / n:.2f}%; by source "
              f"{ {s: c for s, c in by_src.items() if c} }); {len(hcopy)} more a head copy ({100 * len(hcopy) / n:.2f}%; "
              f"{ {s: c for s, c in hby_src.items() if c} }); {dup_in_val} repeated within val; {len(clean)} clean; "
              f"201 drawn (seed {SEED + k}); "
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
