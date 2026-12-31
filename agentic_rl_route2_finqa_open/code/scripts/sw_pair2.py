#!/usr/bin/env python3
"""Paired comparison of two sw_eval outputs (rows.jsonl) on the same dev episodes, A - B, on BOTH primary metrics
(EVAL_PLAN deviation 17 supplement 8): score (final ScienceWorld score, negative -> 0, 0..100) and completion
(success = score >= 100). Macro = mean over tasks of the task mean. Intervals: bootstrap, 2,000 resamples, over
episodes within each task. Also: completed episodes, exact McNemar on completion, step-limit and negative-score counts."""
import json
import math
import random
import sys


def load(p):
    d = {}
    for line in open(p):
        r = json.loads(line)
        if "summary" not in r:  # infrastructure failure: dropped from the pairing
            continue
        s = r["summary"]
        d[r["label"]] = (r["task"], max(0.0, float(s["score"])), 1.0 if s["success"] else 0.0,
                         s.get("end") == "step_limit", float(s["score"]) < 0)
    return d


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)


def main(a, b):
    A, B = load(a), load(b)
    ks = sorted(set(A) & set(B))
    if not ks:
        print("no common episodes")
        return 1
    by = {}
    for k in ks:
        by.setdefault(A[k][0], []).append(k)
    mac = lambda X, sel, j: sum(sum(X[k][j] for k in v) / len(v) for v in sel.values()) / len(sel)  # noqa: E731
    rng = random.Random(0)
    bs, bc = [], []
    for _ in range(2000):
        sel = {t: [v[rng.randrange(len(v))] for _ in v] for t, v in by.items()}
        bs.append(mac(A, sel, 1) - mac(B, sel, 1))
        bc.append(100 * (mac(A, sel, 2) - mac(B, sel, 2)))
    bs.sort()
    bc.sort()
    q = lambda x, p: x[min(len(x) - 1, int(p * len(x)))]  # noqa: E731
    onlyA = sum(A[k][2] > B[k][2] for k in ks)
    onlyB = sum(A[k][2] < B[k][2] for k in ks)
    print("n=%d tasks=%d | SCORE macro A=%.1f B=%.1f diff=%+.1f boot95=[%+.1f,%+.1f] | COMPLETION macro A=%.1f%% B=%.1f%% "
          "diff=%+.1fpt boot95=[%+.1f,%+.1f] | completed A=%d B=%d only_A=%d only_B=%d mcnemar_p=%.3g | "
          "step_limit A=%d B=%d | negative A=%d B=%d" % (
              len(ks), len(by), mac(A, by, 1), mac(B, by, 1), mac(A, by, 1) - mac(B, by, 1), q(bs, 0.025), q(bs, 0.975),
              100 * mac(A, by, 2), 100 * mac(B, by, 2), 100 * (mac(A, by, 2) - mac(B, by, 2)), q(bc, 0.025), q(bc, 0.975),
              sum(A[k][2] for k in ks), sum(B[k][2] for k in ks), onlyA, onlyB, mcnemar(onlyA, onlyB),
              sum(A[k][3] for k in ks), sum(B[k][3] for k in ks), sum(A[k][4] for k in ks), sum(B[k][4] for k in ks)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
