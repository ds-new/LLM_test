#!/usr/bin/env python3
"""Paired comparison of two sw_eval outputs (rows.jsonl) on the same dev episodes: A - B.
Score = final ScienceWorld score (negative -> 0), 0..100. Macro = mean over tasks of the task mean.
Intervals: bootstrap, 2,000 resamples, over episodes within each task (macro) / over all episodes (micro)."""
import json
import random
import sys


def load(p):
    d = {}
    for line in open(p):
        r = json.loads(line)
        if "summary" not in r:  # infrastructure failure: not comparable, dropped from the pairing
            continue
        d[r["label"]] = (r["task"], max(0.0, float(r["summary"]["score"])), bool(r["summary"]["success"]))
    return d


def main(a, b):
    A, B = load(a), load(b)
    ks = sorted(set(A) & set(B))
    if not ks:
        print("no common episodes")
        return 1
    by = {}
    for k in ks:
        by.setdefault(A[k][0], []).append(k)
    mac = lambda X, sel: sum(sum(X[k][1] for k in v) / len(v) for v in sel.values()) / len(sel)  # noqa: E731
    d = [A[k][1] - B[k][1] for k in ks]
    rng = random.Random(0)
    bm, bM = [], []
    for _ in range(2000):
        s = [d[rng.randrange(len(d))] for _ in d]
        bm.append(sum(s) / len(s))
        sel = {t: [v[rng.randrange(len(v))] for _ in v] for t, v in by.items()}
        bM.append(mac(A, sel) - mac(B, sel))
    bm.sort()
    bM.sort()
    q = lambda x, p: x[min(len(x) - 1, int(p * len(x)))]  # noqa: E731
    print("n=%d tasks=%d macro A=%.1f B=%.1f diff=%+.1f boot95=[%+.1f,%+.1f] | micro diff=%+.1f boot95=[%+.1f,%+.1f] | "
          "success A=%.3f B=%.3f | A_higher=%d B_higher=%d" % (
              len(ks), len(by), mac(A, by), mac(B, by), mac(A, by) - mac(B, by), q(bM, 0.025), q(bM, 0.975),
              sum(d) / len(d), q(bm, 0.025), q(bm, 0.975),
              sum(A[k][2] for k in ks) / len(ks), sum(B[k][2] for k in ks) / len(ks),
              sum(x > 0 for x in d), sum(x < 0 for x in d)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
