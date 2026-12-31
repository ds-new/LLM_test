#!/usr/bin/env python3
"""Distribution of the reference shortest path L* (metrics.py) over a dataset -- answers "is the task long
enough?" with numbers instead of guesses. CPU only, read-only; run on the machine for Spider / BIRD.

  python task_stats.py --data spider_clean/val_nonempty.jsonl [--db-root DIR] [--out stats.json] [--limit N]

Prints / writes: per-question L*, gold-table count, lookup-literal count, database table counts, and
histograms (overall and by database size). Works for single records and session records (sessions.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics  # noqa: E402
import sql_tools as T  # noqa: E402
from episode import task_from_sample  # noqa: E402
from sql_env import SQLiteExecutor  # noqa: E402


def _hist(xs):
    h = {}
    for x in xs:
        h[x] = h.get(x, 0) + 1
    return {str(k): v for k, v in sorted(h.items())}


def _pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def analyse(records: list[dict], db_root: str | None, env: SQLiteExecutor) -> dict:
    items = []
    for r in records:
        task = task_from_sample(r.get("metadata") or {}, r.get("label"), r.get("prompt"), db_root)
        feats = [metrics.question_features(env, task.db_path, q, g, e)
                 for q, g, e in zip(task.questions, task.golds, task.evidence)]
        items.append({"id": r.get("id"), "db_id": task.db_id, "k": task.k,
                      "db_tables": len(T.get_catalog(task.db_path).tables),
                      "n_gold_tables": [f["n_gold_tables"] for f in feats],
                      "n_lookup": [f["n_lookup"] for f in feats],
                      "L_star": metrics.shortest_path(feats)})
    Ls = [i["L_star"] for i in items]
    out = {
        "n": len(items),
        "L_star_hist": _hist(Ls),
        "L_star_mean": sum(Ls) / len(Ls) if Ls else None,
        "L_star_p50": _pct(Ls, 0.5), "L_star_p90": _pct(Ls, 0.9),
        "frac_L_ge_6": sum(L >= 6 for L in Ls) / len(Ls) if Ls else None,
        "gold_tables_hist": _hist([x for i in items for x in i["n_gold_tables"]]),
        "lookup_hist": _hist([x for i in items for x in i["n_lookup"]]),
        "frac_questions_needing_lookup": (sum(x > 0 for i in items for x in i["n_lookup"])
                                          / max(1, sum(len(i["n_lookup"]) for i in items))),
        "db_tables_hist_by_question": _hist([i["db_tables"] for i in items]),
    }
    by_size = {}
    for i in items:
        b = "1-3" if i["db_tables"] <= 3 else "4-6" if i["db_tables"] <= 6 else "7-10" if i["db_tables"] <= 10 else "11+"
        by_size.setdefault(b, []).append(i["L_star"])
    out["L_star_mean_by_db_size"] = {k: {"n": len(v), "mean": sum(v) / len(v)} for k, v in sorted(by_size.items())}
    out["items"] = items
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--db-root", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    with open(a.data) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if a.limit:
        recs = recs[: a.limit]
    env = SQLiteExecutor()
    try:
        res = analyse(recs, a.db_root, env)
    finally:
        env.shutdown()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=1))
    return res


if __name__ == "__main__":
    main()
