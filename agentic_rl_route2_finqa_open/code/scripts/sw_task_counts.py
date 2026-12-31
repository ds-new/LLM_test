#!/usr/bin/env python3
"""Predeclared task-group counts on the dev rows (EVAL_PLAN deviation 17 supplement 9):
  python3 sw_task_counts.py MODEL[,MODEL...] [A:B ...]   (A:B = exact McNemar on the 36 weak-task episodes)"""
import json, math, sys
E = "/root/autodl-tmp/arl/r2/eval/sw_dev/"
WEAK = ("boil", "change-the-state-of-matter-of", "chemistry-mix", "freeze", "melt")
BIG = ("measure-melting-point-known-substance", "test-conductivity", "test-conductivity-of-unknown-substances", "use-thermometer")
def load(m):
    return {r["label"]: r for r in map(json.loads, open(E + m + "/rows.jsonl")) if "summary" in r}
def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
D = {m: load(m) for m in sys.argv[1].split(",")}
for m, R in D.items():
    mp = [r for r in R.values() if r["task"] == "measure-melting-point-known-substance"]
    wk = [r for r in R.values() if r["task"] in WEAK]
    bg = [r for r in R.values() if r["task"] in BIG]
    print("%s: melting-point completed %d/%d negative %d | weak-5 completed %d/%d (%s) | big-4 completed %d/%d | all completed %d/%d negative %d" % (
        m, sum(r["summary"]["success"] for r in mp), len(mp), sum(r["summary"]["score"] < 0 for r in mp),
        sum(r["summary"]["success"] for r in wk), len(wk),
        " ".join("%s %d/%d" % (t[:6], sum(r["summary"]["success"] for r in wk if r["task"] == t), sum(1 for r in wk if r["task"] == t)) for t in WEAK),
        sum(r["summary"]["success"] for r in bg), len(bg), sum(r["summary"]["success"] for r in R.values()), len(R),
        sum(r["summary"]["score"] < 0 for r in R.values())))
for p in sys.argv[2:]:
    a, b = p.split(":")
    ks = [k for k in D[a] if k in D[b] and D[a][k]["task"] in WEAK]
    oa = sum(D[a][k]["summary"]["success"] and not D[b][k]["summary"]["success"] for k in ks)
    ob = sum(D[b][k]["summary"]["success"] and not D[a][k]["summary"]["success"] for k in ks)
    print("weak-5 %s vs %s: n=%d only_%s=%d only_%s=%d mcnemar_p=%.3g" % (a, b, len(ks), a, oa, b, ob, mcnemar(oa, ob)))
