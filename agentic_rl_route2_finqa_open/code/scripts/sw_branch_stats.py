#!/usr/bin/env python3
"""sw_branch_stats.py TRACE.jsonl BAL.jsonl [N] -- readings of a run with shared-prefix branching:
(a) within-group standard deviation of the return by position of the branch step (t / gold length, thirds; groups
    without a shared prefix = 'from the start'); (b) per task, the third with the largest spread; (c) replay divergence."""
import collections, json, statistics, sys  # noqa: E401

trace, bal, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8
gold = {}
for line in open(bal):
    r = json.loads(line)
    gold[r["label"]] = int(r["metadata"]["sw"]["gold_len"])
G = collections.defaultdict(list)
why = collections.Counter()
tot = 0
for line in open(trace):
    d = json.loads(line)
    b = d.get("branch")
    if not b or not d["label"].startswith("sw-train"):
        continue
    tot += 1
    why[b.get("fallback") or "shared"] += 1
    G[(d["rollout_id"], d["sample_index"] // n)].append((d, b))
B = collections.defaultdict(list)       # bucket -> within-group std of the return
T = collections.defaultdict(lambda: collections.defaultdict(list))
for mem in G.values():
    if len(mem) < 4:
        continue
    lab, task = mem[0][0]["label"], mem[0][0]["task"]
    ts = [b["t"] for _, b in mem]
    t = max(ts)
    share = [d["summary"]["return"] for d, b in mem if b["t"] == t] if t > 0 else [d["summary"]["return"] for d, _ in mem]
    if len(share) < 4:
        continue
    sd = statistics.pstdev(share)
    k = "from the start" if t == 0 else ("first third", "middle third", "last third")[min(2, int(3 * t / max(1, gold.get(lab, t + 1))))]
    B[k].append(sd)
    T[task][k].append(sd)
order = ("from the start", "first third", "middle third", "last third")
print("within-group std of the return by branch position: " +
      " | ".join(f"{k} {statistics.mean(B[k]):.3f} (n={len(B[k])})" for k in order if B[k]))
top = []
for task, d in sorted(T.items()):
    c = {k: statistics.mean(v) for k, v in d.items() if k != "from the start" and len(v) >= 3}
    if c:
        k = max(c, key=c.get)
        top.append(f"{task[:22]}: {k} {c[k]:.2f}")
print("largest spread after the branch, per task: " + "; ".join(top))
print(f"samples {tot}: " + ", ".join(f"{k} {v} ({100.0 * v / max(1, tot):.1f}%)" for k, v in why.most_common()))
