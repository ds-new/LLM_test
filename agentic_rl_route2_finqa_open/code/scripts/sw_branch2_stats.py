#!/usr/bin/env python3
"""sw_branch2_stats.py RUN_DIR BAL.jsonl -- readings of a run with SW_BRANCH=2 / SW_CREDIT=branch, from
trace/branch_adv.jsonl: (a) in the same prompt group, spread of the return among the episodes from the start against
the spread among the continuations from the branch state, by position of the branch step (t / gold length, thirds);
(b) size of the prefix credit |Vt - V0| against the continuation credit |R - Vt|, by position; (c) how the groups split."""
import collections, json, os, statistics, sys  # noqa: E401

run, bal = sys.argv[1], sys.argv[2]
gold = {}
for line in open(bal):
    r = json.loads(line)
    gold[r["label"]] = int(r["metadata"]["sw"]["gold_len"])
order = ("first third", "middle third", "last third")
sd0, sdt, pre, suf = (collections.defaultdict(list) for _ in range(4))
n = two = 0
tok_pre = tok_all = 0
for line in open(os.path.join(run, "trace", "branch_adv.jsonl")):
    r = json.loads(line)
    n += 1
    if not r["n_shared"]:
        continue
    two += 1
    M = r["members"]
    fol = [m for m in M if m["role"] == "branch" and "prefix_len" in m]
    tr = [m for m in M if m["role"] == "trunk"][0]
    start = [m for m in M if m not in fol]
    k = order[min(2, int(3 * r["t"] / max(1, gold.get(r["label"], r["t"] + 1))))]
    if len(start) >= 3 and len(fol) >= 2:
        sd0[k].append(statistics.pstdev([m["R"] for m in start]))
        sdt[k].append(statistics.pstdev([m["R"] for m in [tr] + fol]))
    pre[k].append(abs(r["Vt"] - r["V0"]))
    suf[k] += [abs(m["R"] - r["Vt"]) for m in [tr] + fol]
    tok_pre += tr["prefix_train_tokens"]
mean = statistics.mean
print("spread of the return, episodes from the start vs continuations from the branch state (same groups): " +
      " | ".join(f"{k} {mean(sd0[k]):.3f} vs {mean(sdt[k]):.3f} (n={len(sd0[k])})" for k in order if sd0[k]))
print("mean credit size, prefix |Vt-V0| vs continuation |R-Vt|: " +
      " | ".join(f"{k} {mean(pre[k]):.3f} vs {mean(suf[k]):.3f} (n={len(pre[k])})" for k in order if pre[k]))
print(f"groups {n}: two-level credit in {two} ({100.0 * two / max(1, n):.1f}%), ordinary {n - two}; "
      f"trained prefix tokens of the trunks {tok_pre}")
