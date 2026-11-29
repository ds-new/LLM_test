#!/usr/bin/env python3
"""arl_analysis supplementary analyses (D14-3; NOT part of the main conclusions). CPU only, read-only.
Reads post-hoc evaluation trajectories (final_eval.sh output) and writes small csvs to --out:
  supp_hardness.csv   accuracy by APPROXIMATE Spider hardness (no official labels in our data: a regex
                      re-implementation of Spider's component counting on the gold SQL; see hardness())
  supp_db.csv         accuracy per database (dev; plus val/test)
  supp_repeat.csv     repeated execution of the same SQL inside one trajectory (normalised text)
  supp_const.csv      constant submissions (no FROM): count, judged correct, top examples
  supp_discord.csv    paired items where exactly one of two models is right: turns / executes of both
Metric: correct_strict_rescored (main, D13) when present, else correct.
  python3 supplement.py --final-root /root/autodl-tmp/arl/eval/final --out /root/autodl-tmp/arl/analysis/out
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract  # noqa: E402  (classify_models)

AGG = re.compile(r"\b(count|sum|avg|min|max)\s*\(", re.I)
FROM_RE = re.compile(r"\bfrom\b", re.I)


def _strip_strings(sql):
    return re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"", "''", sql)


def hardness(sql):
    """Approximation of Spider's eval hardness (component1 / component2 / others counting) from the SQL text.
    component1: WHERE, GROUP BY, ORDER BY, LIMIT, JOIN (>1 table), each OR, each LIKE.
    component2: nested SELECTs + set operations (UNION/INTERSECT/EXCEPT), counted as number of extra SELECTs.
    others: >1 aggregate, >1 selected column, >1 WHERE condition, >1 GROUP BY column (top-level clause only)."""
    s = " " + _strip_strings(sql).lower() + " "
    n_select = len(re.findall(r"\bselect\b", s))
    comp2 = max(0, n_select - 1)
    top = s
    # top-level: cut at first set op or nested select is hard with regex; use the text before the 2nd SELECT
    m = [x.start() for x in re.finditer(r"\bselect\b", s)]
    if len(m) > 1:
        top = s[:m[1]]
    comp1 = sum(bool(re.search(p, s)) for p in (r"\bwhere\b", r"\bgroup\s+by\b", r"\border\s+by\b", r"\blimit\b"))
    comp1 += int(bool(re.search(r"\bjoin\b", s)) or bool(re.search(r"\bfrom\s+\w+(\s+as\s+\w+)?\s*,", s)))
    comp1 += len(re.findall(r"\bor\b", s)) + len(re.findall(r"\blike\b", s))
    others = 0
    others += int(len(AGG.findall(top)) > 1)
    sel = re.search(r"\bselect\b(.*?)\bfrom\b", top)
    if sel:
        depth, parts = 0, 1
        for ch in sel.group(1):
            depth += ch == "("
            depth -= ch == ")"
            parts += ch == "," and depth == 0
        others += int(parts > 1)
    wh = re.search(r"\bwhere\b(.*?)(\bgroup\s+by\b|\border\s+by\b|\blimit\b|$)", top)
    if wh:
        conds = len(re.findall(r"\band\b", wh.group(1))) - len(re.findall(r"\bbetween\b", wh.group(1))) + len(re.findall(r"\bor\b", wh.group(1)))
        others += int(conds >= 1)
    gb = re.search(r"\bgroup\s+by\b(.*?)(\bhaving\b|\border\s+by\b|\blimit\b|$)", top)
    if gb:
        others += int("," in gb.group(1))
    if comp1 <= 1 and others == 0 and comp2 == 0:
        return "easy"
    if (others <= 2 and comp1 <= 1 and comp2 == 0) or (comp1 <= 2 and others < 2 and comp2 == 0):
        return "medium"
    if (others > 2 and comp1 <= 2 and comp2 == 0) or (2 < comp1 <= 3 and others <= 2 and comp2 == 0) or \
       (comp1 <= 1 and others == 0 and comp2 <= 1):
        return "hard"
    return "extra"


def norm_sql(q):
    return re.sub(r"\s+", " ", (q or "").strip().rstrip(";")).lower()


def load(root, m, s):
    p = os.path.join(root, m, s, "trajectories.jsonl")
    if not os.path.exists(p):
        return None
    return [json.loads(l) for l in open(p) if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-root", default="/root/autodl-tmp/arl/eval/final")
    ap.add_argument("--out", default="/root/autodl-tmp/arl/analysis/out")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.final_root):
        print("no final root; nothing to do")
        return 0
    info = extract.classify_models(a.final_root)
    sel = {}
    for G in "ABC":
        p = os.path.join(a.out, f"select_{G}.json")
        if os.path.exists(p):
            sel[G] = json.load(open(p)).get("selected_iter")
    bases = [m for m, i in info.items() if i["group"] == "base"]
    order = (["base"] if "base" in bases else bases[:1]) + \
        [m for G in "ABC" for m, i in sorted(info.items()) if i["group"] == G and i["iter"] == sel.get(G)]
    role = {m: (info[m]["group"] if info[m]["group"] != "base" else "base") for m in order}
    H, D, RP, CS = [], [], [], []
    data = {}
    for m in order:
        for s in ("val", "dev", "test"):
            recs = load(a.final_root, m, s)
            if not recs:
                continue
            recs = [r for r in recs if not r.get("rescore_gold_error")]
            met = "correct_strict_rescored" if all(r.get("correct_strict_rescored") is not None for r in recs) else "correct"
            data[(m, s)] = (recs, met)
            hb = defaultdict(list)
            for r in recs:
                hb[hardness(r.get("gold_sql") or "")].append(float(r[met]))
            for b in ("easy", "medium", "hard", "extra"):
                if hb[b]:
                    H.append([m, role[m], s, met, b, len(hb[b]), round(sum(hb[b]) / len(hb[b]), 4)])
            db = defaultdict(list)
            for r in recs:
                db[r["db_id"]].append(float(r[met]))
            for d in sorted(db):
                D.append([m, role[m], s, met, d, len(db[d]), round(sum(db[d]) / len(db[d]), 4)])
            rep = dup = sub_eq = 0
            for r in recs:
                ex = [norm_sql(t.get("sql")) for t in (r.get("turns") or []) if t.get("action") == "execute" and t.get("sql")]
                c = Counter(ex)
                d = sum(v - 1 for v in c.values() if v > 1)
                rep += d > 0
                dup += d
                ss = norm_sql(r.get("submitted_sql"))
                sub_eq += bool(ss) and ss in c
            n = len(recs)
            RP.append([m, role[m], s, n, round(rep / n, 4), round(dup / n, 4), round(sub_eq / n, 4),
                       round(sum(r.get("n_exec", 0) for r in recs) / n, 4)])
            cons = [r for r in recs if r.get("submitted_sql") is not None and not FROM_RE.search(str(r["submitted_sql"]))]
            ex = Counter(re.sub(r"\s+", " ", str(r["submitted_sql"]))[:60] for r in cons).most_common(3)
            CS.append([m, role[m], s, n, len(cons), sum(int(r[met]) for r in cons), " | ".join(f"{k} x{v}" for k, v in ex)])
    # discordant items
    DS = []
    name = {role[m]: m for m in order}
    for la, lb in (("A", "C"), ("A", "B"), ("C", "B"), ("base", "A")):
        if la not in name or lb not in name:
            continue
        for s in ("dev", "test", "val"):
            if (name[la], s) not in data or (name[lb], s) not in data:
                continue
            (ra, met), (rb, _) = data[(name[la], s)], data[(name[lb], s)]
            ib = {r["id"]: r for r in rb}
            cats = defaultdict(list)
            for x in ra:
                y = ib.get(x["id"])
                if y is None:
                    continue
                k = {(1, 0): f"only_{la}", (0, 1): f"only_{lb}", (1, 1): "both", (0, 0): "neither"}[(int(x[met]), int(y[met]))]
                cats[k].append((x, y))
            for k in (f"only_{la}", f"only_{lb}", "both", "neither"):
                v = cats.get(k, [])
                if not v:
                    DS.append([f"{lb}-{la}", s, k, 0, "", "", "", ""])
                    continue
                mean = lambda f: round(sum(f(p) for p in v) / len(v), 3)
                DS.append([f"{lb}-{la}", s, k, len(v), mean(lambda p: p[0]["n_turns"]), mean(lambda p: p[1]["n_turns"]),
                           mean(lambda p: p[0]["n_exec"]), mean(lambda p: p[1]["n_exec"])])

    def dump(fn, hdr, rows):
        with open(os.path.join(a.out, fn), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(rows)
    dump("supp_hardness.csv", ["model", "role", "set", "metric", "bucket", "n", "acc"], H)
    dump("supp_db.csv", ["model", "role", "set", "metric", "db_id", "n", "acc"], D)
    dump("supp_repeat.csv", ["model", "role", "set", "n", "traj_with_repeated_exec", "extra_execs_per_traj", "submit_equals_an_exec", "avg_exec"], RP)
    dump("supp_const.csv", ["model", "role", "set", "n", "n_const_submit", "n_const_correct", "top_examples"], CS)
    dump("supp_discord.csv", ["pair", "set", "category", "n_items", "turns_first", "turns_second", "exec_first", "exec_second"], DS)
    print({"models": order, "hardness_rows": len(H), "db_rows": len(D), "discord_rows": len(DS)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
