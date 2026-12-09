#!/usr/bin/env python3
"""Per-episode view of dev episodes of one task: python3 swdiag.py MODEL TASK [N] [full]
prints gold length, step limit, score, end, invalid count, where the score rose, and the run-length-compressed commands
(model vs gold)."""
import json, sys
R = "/root/autodl-tmp/arl/r2/"
m, task = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
full = len(sys.argv) > 4
gold = {}
for l in open(R + "data/sw/sw_dev.jsonl"):
    d = json.loads(l); gold[d["label"]] = d["metadata"]["sw"]
def rle(cmds):
    out = []
    for c in cmds:
        if out and out[-1][0] == c: out[-1][1] += 1
        else: out.append([c, 1])
    return " ; ".join(c if k == 1 else f"{c} x{k}" for c, k in out)
rows = [json.loads(l) for l in open(R + f"eval/sw_dev/{m}/rows.jsonl")]
rows = [r for r in rows if r["task"] == task and "summary" in r]
print(f"=== {m} {task}: {len(rows)} episodes; scores {[r['summary']['score'] for r in rows]}")
for r in rows[:n]:
    s, g = r["summary"], gold[r["label"]]
    T = r["turns"]
    ups = [(t["t"], t["score_after"]) for t in T if t.get("score_after", 0) != t.get("score_before", 0)]
    inv = [t.get("cmd") or t.get("tool") for t in T if t.get("invalid")]
    print(f"--- {r['label']} gold_len={g['gold_len']} limit={s['limit']} steps={s['steps']} score={s['score']} end={s['end']} invalid={s['n_invalid']}")
    print("  task:", g["task_desc"][:230])
    print("  score changes (step, score):", ups)
    cm = [str(t.get("cmd") or "<" + str(t.get("tool")) + ">") for t in T]
    x = rle(cm)
    print("  model:", x if full else (x[:900] + (" …" if len(x) > 900 else "")))
    y = rle(g["gold"])
    print("  gold :", y if full else (y[:700] + (" …" if len(y) > 700 else "")))
    if inv: print("  invalid cmds (first 6):", inv[:6])
    o = r.get("observations") or []
    if o: print("  last obs:", json.dumps(o[-1], ensure_ascii=False)[:260])
