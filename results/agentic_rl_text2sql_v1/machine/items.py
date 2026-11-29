#!/usr/bin/env python3
"""arl_analysis: compact per-item post-hoc evaluation data + fixed example trajectories (so that the cloud side
needs no machine access after shutdown). CPU only; reads eval/final/<model>/<set>/trajectories.jsonl.

Outputs in --out:
  items_meta_<set>.csv   one row per item (file order): idx,id,db_id,gold_empty,hard (approx. Spider hardness,
                         supplement.hardness), n_join, n_select, has_group, has_order, has_agg
  items_cols.txt         columnar per-item codes, one line per (model,set,field): "model|set|field|<string>"
                         string has one char per item in items_meta order ('.' = item missing):
                         csr/cr/cs/co: correct_strict_rescored / correct_rescored / correct_strict / correct (0/1)
                         sub: submitted (0/1); nt: n_turns (digit, 9 = >=9); ne: n_exec (digit); terr: tool error in
                         episode (0/1); inv: invalid call (0/1); const: constant submit (0/1); st: status (c completed,
                         t truncated, a aborted, o other); rep: same normalised SQL executed >=2 times (0/1);
                         seq: submitted SQL equals an executed SQL (0/1)
  samples_dev.jsonl      dev, 30 fixed items (smallest md5(id)), models A_it149,B_it59,C_it119,B_it149,C_it149 (+base):
                         question, gold_sql, per-turn action/sql/exec_ok/n_rows/error, submitted_sql, correctness;
                         response_text only for the first 5 of the 30 items (size).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from supplement import hardness, norm_sql  # noqa: E402

ARL = "/root/autodl-tmp/arl"
SETS = {"val": "val_nonempty.jsonl", "dev": "dev.jsonl", "test": "test.jsonl"}
SAMPLE_MODELS = ["A_it149", "B_it59", "C_it119", "B_it149", "C_it149", "base"]


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-root", default=os.path.join(ARL, "eval/final"))
    ap.add_argument("--data", default=os.path.join(ARL, "data/spider_clean"))
    ap.add_argument("--out", default=os.path.join(ARL, "analysis/out"))
    a = ap.parse_args(argv)
    models = sorted(d for d in os.listdir(a.final_root)
                    if os.path.isdir(os.path.join(a.final_root, d)) and os.path.exists(os.path.join(a.final_root, d, "model.json")))
    lines = []
    for s, fn in SETS.items():
        if not os.path.exists(os.path.join(a.data, fn)):
            continue
        rows = load(os.path.join(a.data, fn))
        ids = [r.get("id") or (r.get("metadata") or {}).get("id") for r in rows]
        pos = {i: k for k, i in enumerate(ids)}
        with open(os.path.join(a.out, f"items_meta_{s}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "id", "db_id", "gold_empty", "hard", "n_join", "n_select", "has_group", "has_order", "has_agg"])
            for k, r in enumerate(rows):
                md = r.get("metadata") or {}
                g = md.get("gold_sql") or r.get("label") or ""
                gl = g.lower()
                ge = md.get("gold_is_empty")
                ge = 1 if (ge is True or str(ge) == "True") else 0
                w.writerow([k, ids[k], md.get("db_id"), ge, hardness(g), len(re.findall(r"\bjoin\b", gl)),
                            len(re.findall(r"\bselect\b", gl)), int("group by" in gl), int("order by" in gl),
                            int(bool(re.search(r"\b(count|sum|avg|min|max)\s*\(", gl)))])
        for m in models:
            p = os.path.join(a.final_root, m, s, "trajectories.jsonl")
            if not os.path.exists(p):
                continue
            recs = load(p)
            n = len(ids)
            cols = {k: ["."] * n for k in ("csr", "cr", "cs", "co", "sub", "nt", "ne", "terr", "inv", "const", "st", "rep", "seq")}
            for r in recs:
                k = pos.get(r["id"])
                if k is None:
                    continue
                b = lambda x: "." if x is None else str(int(bool(x)))
                cols["csr"][k] = b(r.get("correct_strict_rescored"))
                cols["cr"][k] = b(r.get("correct_rescored"))
                cols["cs"][k] = b(r.get("correct_strict"))
                cols["co"][k] = b(r.get("correct"))
                cols["sub"][k] = b(r.get("submitted"))
                cols["nt"][k] = str(min(9, int(r.get("n_turns") or 0)))
                cols["ne"][k] = str(min(9, int(r.get("n_exec") or 0)))
                cols["terr"][k] = b((r.get("n_tool_errors") or 0) > 0)
                cols["inv"][k] = b((r.get("n_invalid_calls") or 0) > 0)
                cols["const"][k] = b(r.get("constant_submit"))
                st = r.get("status")
                cols["st"][k] = {"completed": "c", "truncated": "t", "aborted": "a"}.get(st, "o")
                ex = [norm_sql(t.get("sql")) for t in (r.get("turns") or []) if t.get("action") == "execute" and t.get("sql")]
                cols["rep"][k] = str(int(len(ex) != len(set(ex))))
                ss = norm_sql(r.get("submitted_sql"))
                cols["seq"][k] = str(int(bool(ss) and ss in set(ex)))
            for fld, v in cols.items():
                lines.append(f"{m}|{s}|{fld}|{''.join(v)}")
    open(os.path.join(a.out, "items_cols.txt"), "w").write("\n".join(lines) + "\n")
    # fixed dev samples
    dev = load(os.path.join(a.data, SETS["dev"]))
    q = {r["id"]: ((r.get("metadata") or {}).get("question"), (r.get("metadata") or {}).get("gold_sql") or r.get("label"),
                   (r.get("metadata") or {}).get("db_id")) for r in dev}
    pick = sorted(q, key=lambda i: hashlib.md5(i.encode()).hexdigest())[:30]
    full_text = set(pick[:5])
    with open(os.path.join(a.out, "samples_dev.jsonl"), "w") as f:
        for m in SAMPLE_MODELS:
            p = os.path.join(a.final_root, m, "dev", "trajectories.jsonl")
            if not os.path.exists(p):
                continue
            byid = {r["id"]: r for r in load(p)}
            for i in pick:
                r = byid.get(i)
                if not r:
                    continue
                rec = {"model": m, "id": i, "db_id": q[i][2], "question": q[i][0], "gold_sql": q[i][1],
                       "correct_strict_rescored": r.get("correct_strict_rescored"), "correct": r.get("correct"),
                       "submitted_sql": r.get("submitted_sql"), "status": r.get("status"), "n_turns": r.get("n_turns"),
                       "turns": [{k: t.get(k) for k in ("turn", "action", "sql", "exec_ok", "n_rows", "error_type", "error")}
                                 for t in (r.get("turns") or [])]}
                if i in full_text:
                    rec["response_text"] = r.get("response_text")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print({"models": models, "lines": len(lines), "samples": len(pick)})


if __name__ == "__main__":
    main()
