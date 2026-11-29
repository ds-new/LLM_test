#!/usr/bin/env python3
"""Convert ModelScope copies of DAPO-Math-17k / AIME-2024 / ReTool-SFT into the files the
slime ReTool example expects.

Target format (= HF zhuzilin/dapo-math-17k and zhuzilin/aime-2024, which the example's
retool_qwen3_4b_rl.sh reads with `--input-key prompt --label-key label --apply-chat-template`):
    {"prompt": [{"role": "user", "content": "<DAPO instruction + problem>"}], "label": "<answer>"}
SFT target (= examples/retool/sft_data_processing.py output, read with `--input-key messages`):
    ReTool-SFT.parquet with one column `messages` = [{"role","content"}, ...]

Accepted inputs (auto-detected by column names; .jsonl / .json / .parquet):
  dapo : (a) zhuzilin format  prompt(list|str) + label
         (b) open-r1/DAPO-Math-17k-Processed  prompt(str, bare problem) + source_prompt(list) + reward_model.ground_truth
         (c) BytedTsinghua-SIA/DAPO-Math-17k  prompt(list) + reward_model.ground_truth  (1.79M rows, duplicated -> dedup)
  aime : (a) zhuzilin format; (b) problem/Problem + answer/Answer (HuggingFaceH4/aime_2024, AI-ModelScope/aime_2024 ...)
         -> wrapped in the same DAPO instruction template as the training prompts.
Parquet needs pyarrow (present in the slime env); jsonl/json need only the stdlib.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

# DAPO-Math-17k instruction template. Used only if it cannot be derived from the data
# itself (derivation: source_prompt content split around the bare problem text, see
# derive_template). Text is from the DAPO-Math-17k prompt column (first words verified on
# the HF viewer: "Solve the following math problem step by step."; the remainder must be
# confirmed on the machine -- prep prints the derived template for comparison).
FALLBACK_PREFIX = ("Solve the following math problem step by step. The last line of your response "
                   "should be of the form Answer: $Answer (without quotes) where $Answer is the "
                   "answer to the problem.\n\n")
FALLBACK_SUFFIX = "\n\nRemember to put your answer on its own line after \"Answer:\"."

EXPECTED = {"dapo": 17398, "aime": 30, "sft": 2000}  # HF row counts (zhuzilin x2, JoeYing)


# --------------------------------------------------------------------------- io
def iter_rows(path: str):
    files = []
    if os.path.isdir(path):
        for ext in ("parquet", "jsonl", "json"):
            files += sorted(glob.glob(os.path.join(path, "**", f"*.{ext}"), recursive=True))
        files = [f for f in files if not os.path.basename(f).startswith((".", "dataset_infos",
                                                                          "dataset_info", "state"))]
    else:
        files = [path]
    if not files:
        raise FileNotFoundError(f"no parquet/jsonl/json under {path}")
    for f in files:
        if f.endswith(".parquet"):
            import pyarrow.parquet as pq  # noqa: PLC0415
            for batch in pq.ParquetFile(f).iter_batches():
                for r in batch.to_pylist():
                    yield f, r
        elif f.endswith(".jsonl"):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        yield f, json.loads(line)
        else:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                continue  # metadata json, not rows
            for r in data:
                yield f, r


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _get(r, *names):
    low = {k.lower(): k for k in r}
    for n in names:
        if n.lower() in low:
            return r[low[n.lower()]]
    return None


def _as_messages(p):
    if isinstance(p, str):
        return [{"role": "user", "content": p}]
    p = list(p)
    return [{"role": m["role"], "content": m["content"]} for m in p]


def _user_text(msgs):
    return "\n".join(m["content"] for m in msgs if m["role"] == "user")


def derive_template(rows):
    """From open-r1 rows: source_prompt content == prefix + problem + suffix."""
    for r in rows:
        sp, bare = r.get("source_prompt"), r.get("prompt")
        if sp is None or not isinstance(bare, str) or not bare.strip():
            continue
        full = _user_text(_as_messages(sp))
        i = full.find(bare.strip())
        if i > 0:
            return full[:i], full[i + len(bare.strip()):]
    return None


# --------------------------------------------------------------------------- dapo
def convert_dapo(src, dst):
    pairs = list(iter_rows(src))
    if not pairs:
        raise ValueError("no rows")
    rows = [r for _, r in pairs]
    r0 = rows[0]
    subset_note = None
    if "source_prompt" in r0:
        kind = "open-r1"
        # open-r1 has subsets all / en / cn (en+cn == all). If several subsets were
        # downloaded, keep only files under an 'all' path component / 'all*' file name.
        def is_all(f):
            rel = os.path.relpath(f, src) if os.path.isdir(src) else os.path.basename(f)
            parts = rel.split(os.sep)
            return any(p == "all" or p.startswith("all-") or p.startswith("all_") for p in parts)
        files = {f for f, _ in pairs}
        if len(files) > 1 and any(is_all(f) for f in files):
            rows = [r for f, r in pairs if is_all(f)]
            subset_note = "kept 'all' subset files only"
    elif "reward_model" in r0:
        kind = "bytedtsinghua"
    elif "label" in r0:
        kind = "zhuzilin"
    else:
        raise ValueError(f"unknown dapo schema, columns={list(r0)}")
    out, seen, dup = [], set(), 0
    for r in rows:
        if kind == "open-r1":
            msgs = _as_messages(r["source_prompt"])
            label = (r.get("reward_model") or {}).get("ground_truth") or r.get("solution")
        elif kind == "bytedtsinghua":
            msgs = _as_messages(r["prompt"])
            label = r["reward_model"]["ground_truth"]
        else:
            msgs = _as_messages(r["prompt"])
            label = r["label"]
        key = _user_text(msgs)
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        out.append({"prompt": msgs, "label": str(label).strip()})
    write_jsonl(dst, out)
    tmpl = derive_template(rows) if kind == "open-r1" else None
    return {"kind": kind, "subset_note": subset_note, "rows_in": len(rows), "rows_out": len(out),
            "dups_dropped": dup,
            "expected_hf_rows": EXPECTED["dapo"], "derived_template": tmpl}


# --------------------------------------------------------------------------- aime
def _norm_answer(a):
    s = str(a).strip()
    try:
        return str(int(float(s))) if float(s) == int(float(s)) else s
    except ValueError:
        return s


def convert_aime(src, dst, template=None):
    prefix, suffix = template or (FALLBACK_PREFIX, FALLBACK_SUFFIX)
    out = []
    for _, r in iter_rows(src):
        if "label" in r and "prompt" in r:
            out.append({"prompt": _as_messages(r["prompt"]), "label": _norm_answer(r["label"])})
            continue
        prob, ans = _get(r, "problem", "question"), _get(r, "answer")
        if prob is None or ans is None:
            raise ValueError(f"unknown aime schema, columns={list(r)}")
        out.append({"prompt": [{"role": "user", "content": prefix + str(prob).strip() + suffix}],
                    "label": _norm_answer(ans)})
    write_jsonl(dst, out)
    return {"rows_out": len(out), "expected_hf_rows": EXPECTED["aime"],
            "template_source": "derived" if template else "fallback_constant"}


# --------------------------------------------------------------------------- sft
def convert_sft(src, dst):
    out = []
    for _, r in iter_rows(src):
        msgs = r.get("messages")
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        conv = []
        for t in msgs:
            if t["role"] not in ("user", "assistant", "system"):
                raise ValueError(f"Unknown role: {t['role']}")  # same check as sft_data_processing.py
            conv.append({"role": t["role"], "content": t["content"]})
        out.append({"messages": conv})
    if dst.endswith(".parquet"):
        import pyarrow as pa  # noqa: PLC0415
        import pyarrow.parquet as pq  # noqa: PLC0415
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        pq.write_table(pa.Table.from_pylist(out), dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    else:
        write_jsonl(dst, out)
    return {"rows_out": len(out), "expected_hf_rows": EXPECTED["sft"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dapo-src")
    ap.add_argument("--aime-src")
    ap.add_argument("--sft-src")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/arl/data/retool")
    a = ap.parse_args(argv)
    rep = {}
    tmpl = None
    if a.dapo_src:
        rep["dapo"] = convert_dapo(a.dapo_src, os.path.join(a.out_dir, "dapo-math-17k", "dapo-math-17k.jsonl"))
        tmpl = rep["dapo"].get("derived_template")
        if tmpl and tmpl != (FALLBACK_PREFIX, FALLBACK_SUFFIX):
            print("NOTE: derived DAPO template differs from the built-in fallback; using derived:\n"
                  f"  prefix={tmpl[0]!r}\n  suffix={tmpl[1]!r}", file=sys.stderr)
    if a.aime_src:
        rep["aime"] = convert_aime(a.aime_src, os.path.join(a.out_dir, "aime-2024", "aime-2024.jsonl"), tmpl)
    if a.sft_src:
        rep["sft"] = convert_sft(a.sft_src, os.path.join(a.out_dir, "ReTool-SFT", "ReTool-SFT.parquet"))
    for k, v in rep.items():
        exp, got = v.get("expected_hf_rows"), v.get("rows_out")
        v["count_matches_hf"] = (exp == got)
        if exp and got and abs(got - exp) > 0.01 * exp:
            print(f"WARNING {k}: {got} rows, HF reference has {exp}", file=sys.stderr)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "prep_retool_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return rep


if __name__ == "__main__":
    main()
