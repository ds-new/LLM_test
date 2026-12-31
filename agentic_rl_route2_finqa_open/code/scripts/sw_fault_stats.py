#!/usr/bin/env python3
"""sw_fault_stats.py NAME ROWS.jsonl -- recovery statistics of a dev evaluation run with spurious failures.
A failed step is 'retried' when the next act step of the episode sends the same command again."""
import json, sys  # noqa: E401

name, path = sys.argv[1], sys.argv[2]
n_ep = n_f = r1 = r2 = last = 0
ep_f, ep_c = [0, 0], [0, 0]  # [episodes, completed] with / without a failure
for line in open(path):
    d = json.loads(line)
    turns, ok = d["turns"], bool(d["summary"]["success"])
    n_ep += 1
    acts = [t for t in turns if t.get("tool") == "act"]
    had = False
    for i, t in enumerate(acts):
        if not t.get("fault"):
            continue
        had = True
        n_f += 1
        nxt = [a.get("cmd") for a in acts[i + 1:i + 3]]
        if not nxt:
            last += 1
        r1 += bool(nxt[:1] and nxt[0] == t.get("cmd"))
        r2 += t.get("cmd") in nxt
    b = ep_f if had else ep_c
    b[0] += 1
    b[1] += ok
pct = lambda a, b: "%.1f%%" % (100.0 * a / b) if b else "n/a"  # noqa: E731
print(f"{name}: episodes={n_ep} failed_steps={n_f} retried_next={pct(r1, n_f)} retried_within_2={pct(r2, n_f)} "
      f"failure_was_last_act={last} | completion with a failure {ep_f[1]}/{ep_f[0]} ({pct(ep_f[1], ep_f[0])}), "
      f"without {ep_c[1]}/{ep_c[0]} ({pct(ep_c[1], ep_c[0])})")
