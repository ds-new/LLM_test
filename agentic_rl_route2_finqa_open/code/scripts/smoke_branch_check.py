#!/usr/bin/env python3
"""smoke_branch_check.py RUN_DIR [N_SAMPLES] -- checks of the 2-step smoke with shared-prefix branching (SW_BRANCH=1).
Prints one line starting with OK or FAIL."""
import collections, json, os, sys  # noqa: E401

run, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
bad = []
ro, ev = [], []
for line in open(os.path.join(run, "metrics.jsonl")):
    d = json.loads(line)
    (ro if d.get("kind") == "rollout" else ev if d.get("kind") == "eval" else []).append(d)
if len(ro) != 2:
    bad.append(f"{len(ro)} rollouts")
if len(ev) < 2:
    bad.append(f"{len(ev)} evaluations")
if any("eval/sw_dev/branch_rate" in d for d in ev):
    bad.append("branching in an evaluation")
G = collections.defaultdict(dict)
tot = shared = 0
why = collections.Counter()
for line in open(os.path.join(run, "trace", "trace.jsonl")):
    d = json.loads(line)
    S, T, b = d["summary"], d["turns"], d.get("branch")
    if S.get("reward_mode") != "v3":
        bad.append("reward_mode " + str(S.get("reward_mode"))); break  # noqa: E702
    if abs(sum(t["reward"] for t in T) - S["return"]) > 1e-9:
        bad.append("step rewards do not add up in " + d["label"]); break  # noqa: E702
    if not d["label"].startswith("sw-train"):
        if b:
            bad.append("branch record in an evaluation episode")
        continue
    if not b:
        bad.append("training episode without a branch record"); break  # noqa: E702
    tot += 1
    shared += b["t"] > 0
    why[b.get("fallback") or "shared"] += 1
    if b["trunk"] != (d["sample_index"] % n == 0):
        bad.append("trunk is not sample 0 of its group")
    G[(d["rollout_id"], d["sample_index"] // n)][d["sample_index"] % n] = (d, b)
n_groups = n_shared_groups = 0
for key, mem in G.items():
    n_groups += 1
    if 0 not in mem or mem[0][1]["t"] == 0:
        if any(b["t"] > 0 for _, b in mem.values()):
            bad.append(f"group {key}: members share a prefix the trunk did not publish")
        continue
    n_shared_groups += 1
    d0, b0 = mem[0]
    t = b0["t"]
    lab = {d["label"] for d, _ in mem.values()}
    if len(lab) != 1:
        bad.append(f"group {key}: more than one task")
    for d, b in mem.values():
        if b["t"] not in (0, t):
            bad.append(f"group {key}: branch step {b['t']} != {t}")
        if b["t"] == t:
            if len(d["turns"]) < t or [x.get("cmd") for x in d["turns"][:t]] != [x.get("cmd") for x in d0["turns"][:t]]:
                bad.append(f"group {key}: prefix commands differ from the trunk")
            if [x["span"] for x in d["turns"][:t]] != [x["span"] for x in d0["turns"][:t]]:
                bad.append(f"group {key}: prefix spans differ from the trunk")
            if [x["score_after"] for x in d["turns"][:t]] != [x["score_after"] for x in d0["turns"][:t]]:
                bad.append(f"group {key}: prefix scores differ from the trunk")
rate = shared / max(1, tot)
if rate < 0.30:
    bad.append(f"only {100 * rate:.0f}% of the samples share a prefix")
if why["diverged"] > 0.10 * tot:
    bad.append(f"{why['diverged']} diverged replays")
if why["timeout"]:
    bad.append(f"{why['timeout']} timeouts")
mr = [d.get("finrl/sw_branch_rate", -1) for d in ro]
msg = (f"training episodes={tot}, groups={n_groups} (with a shared prefix {n_shared_groups}), samples sharing a prefix "
       f"{shared} ({100 * rate:.0f}%; metrics {mr}), others: {dict((k, v) for k, v in why.items() if k != 'shared')}; prefix "
       f"commands / spans / scores equal to the trunk; evaluation without branching; all reward_mode=v3, step rewards add up")
print(("FAIL " + "; ".join(bad[:4]) + " | " if bad else "OK ") + msg)
