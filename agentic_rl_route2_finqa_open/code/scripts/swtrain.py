#!/usr/bin/env python3
"""Training-time performance per task from a run's trace: python3 swtrain.py RUN  -> per task, per third of training:
episodes, mean score (negative -> 0), completion rate, step-limit rate, negative rate."""
import json, sys, collections
R = "/root/autodl-tmp/arl/r2/ckpt/" + sys.argv[1] + "/trace/trace.jsonl"
A = collections.defaultdict(lambda: collections.defaultdict(list))
nmax = 0
for l in open(R):
    e = json.loads(l)
    s = e["summary"]; rid = e["rollout_id"]; nmax = max(nmax, rid)
    A[e["task"]][rid].append((max(0, s["score"]), bool(s["success"]), s["end"] == "step_limit", s["score"] < 0))
n = nmax + 1
cut = [(0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)]
tot = collections.Counter()
print(f"{sys.argv[1]}: {n} steps; per task: [first third | middle | last third] = episodes score completion% steplimit% negative%")
for t in sorted(A):
    out = []
    for a, b in cut:
        x = [v for r in range(a, b) for v in A[t].get(r, [])]
        if not x: out.append("   -"); continue
        out.append("%3d %5.1f %3.0f%% %3.0f%% %3.0f%%" % (len(x), sum(v[0] for v in x) / len(x), 100 * sum(v[1] for v in x) / len(x),
                                                    100 * sum(v[2] for v in x) / len(x), 100 * sum(v[3] for v in x) / len(x)))
    tot[t] = sum(len(v) for v in A[t].values())
    print("%-34s %s" % (t[:34], " | ".join(out)))
N = sum(tot.values())
print("share of sampled episodes:", ", ".join("%s %.0f%%" % (t[:14], 100 * c / N) for t, c in tot.most_common()))
