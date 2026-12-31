#!/usr/bin/env python3
"""Round 7: pick successful RL training episodes (train variations only) as extra demonstration candidates.
  python sw_harvest.py --r2 R2 --runs sw_rl3_A_s1,sw_rl3_B_s1,sw_rl2_T_s1 --demos sw_demos.jsonl --out sw_harvest_rows.jsonl [--k 3 --full 60]
For every task that has fewer than --full gold demonstrations: per variation, the up to --k shortest distinct
successful command sequences (act commands only, invalid ones removed, different from the gold sequence).
Output rows look like sw_train rows with metadata.sw.gold = the harvested commands, so that sw_demos.py replays
them through the environment (kept only if the replay reaches 100). Labels: <label>#h<i>."""
import argparse, collections, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--r2", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--demos", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=3); ap.add_argument("--full", type=int, default=60)
a = ap.parse_args()
rows = {}
for f in ("sw_train.jsonl", "sw_train_bal.jsonl"):
    for l in open(os.path.join(a.r2, "data/sw", f)):
        r = json.loads(l)
        assert r["metadata"]["sw"]["split"] == "train"
        rows.setdefault(r["label"], r)
ngold = collections.Counter(json.loads(l)["task"] for l in open(a.demos) if l.strip())
small = sorted(t for t in {r["metadata"]["sw"]["task"] for r in rows.values()} if ngold[t] < a.full)
cand = collections.defaultdict(dict)  # label -> {cmd tuple: (n_steps, run)}
seen = collections.Counter(); succ = collections.Counter()
for run in a.runs.split(","):
    for f in sorted(glob.glob(os.path.join(a.r2, "ckpt", run, "trace", "*.jsonl"))):
        for l in open(f):
            e = json.loads(l)
            r = rows.get(e["label"])
            if r is None or r["metadata"]["sw"]["task"] not in small:
                continue
            seen[e["label"]] += 1
            if not e["summary"]["success"]:
                continue
            succ[e["label"]] += 1
            cmds = tuple(t["cmd"] for t in e["turns"] if t.get("tool") == "act" and t.get("cmd") and not t.get("invalid"))
            if cmds and cmds != tuple(r["metadata"]["sw"]["gold"]):
                cand[e["label"]].setdefault(cmds, (len(cmds), run))
out = []; st = collections.defaultdict(lambda: collections.Counter())
for lab in sorted(rows):
    m = rows[lab]["metadata"]["sw"]
    if m["task"] not in small:
        continue
    t = st[m["task"]]; t["variations"] += 1; t["episodes"] += seen[lab]; t["successes"] += succ[lab]
    t["variations_with_success"] += succ[lab] > 0; t["distinct_sequences"] += len(cand[lab])
    for i, (cmds, (n, run)) in enumerate(sorted(cand[lab].items(), key=lambda kv: (kv[1][0], kv[0]))[: a.k]):
        sp = dict(m); sp["gold"] = list(cmds); sp["harvest"] = {"from": run, "n_cmds": n}
        out.append({"prompt": rows[lab]["prompt"], "label": "%s#h%d" % (lab, i), "metadata": {"sw": sp}})
        t["picked"] += 1
with open(a.out, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in out)
stats = {"runs": a.runs.split(","), "k": a.k, "small_tasks": small, "gold_demos": {t: ngold[t] for t in small},
         "per_task": {t: dict(c) for t, c in st.items()}, "rows": len(out)}
json.dump(stats, open(os.path.splitext(a.out)[0] + ".stats.json", "w"), indent=1)
print(json.dumps(stats))
