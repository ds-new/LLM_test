#!/usr/bin/env python3
"""smoke_fault_check.py RUN_DIR -- checks of the 2-step smoke with spurious failures in training (SW_FAULT_P=0.10).
Prints one line starting with OK or FAIL."""
import json, os, sys  # noqa: E401

run = sys.argv[1]
bad = []
ro, ev = [], []
for line in open(os.path.join(run, "metrics.jsonl")):
    d = json.loads(line)
    (ro if d.get("kind") == "rollout" else ev if d.get("kind") == "eval" else []).append(d)
if len(ro) != 2:
    bad.append(f"{len(ro)} rollouts")
if len(ev) < 2:
    bad.append(f"{len(ev)} evaluations")
fr = [d.get("finrl/sw_fault_rate", -1) for d in ro]
if not all(0.05 <= x <= 0.11 for x in fr):
    bad.append(f"training failure rate {fr}")
efr = [d.get("eval/sw_dev/fault_rate", -1) for d in ev]
if any(x != 0 for x in efr):
    bad.append(f"evaluation failure rate {efr}")
if any(d.get("finrl/sw_n_demo", 0) != 0 for d in ro):
    bad.append("demonstrations present")
n = nf = n_train = two = 0
for line in open(os.path.join(run, "trace", "trace.jsonl")):
    d = json.loads(line)
    S, T = d["summary"], d["turns"]
    if S.get("reward_mode") != "v3":
        bad.append("reward_mode " + str(S.get("reward_mode"))); break  # noqa: E702
    if abs(sum(t["reward"] for t in T) - S["return"]) > 1e-9:
        bad.append("step rewards do not add up in " + d["label"]); break  # noqa: E702
    train = d["label"].startswith("sw-train")
    n_train += train
    prev = False
    for t in T:
        f = bool(t.get("fault"))
        if f:
            if not train:
                bad.append("failure in an evaluation episode"); break  # noqa: E702
            nf += 1
            if t["reward"] != 0 and t is not T[-1]:
                bad.append("failed step with reward in " + d["label"])
            if t["score_after"] != t["score_before"] or t.get("tool") != "act" or t.get("invalid"):
                bad.append("failed step changed the state in " + d["label"])
            two += prev
        if t.get("tool") == "act":
            n += train
            prev = f
    if S.get("n_fault", 0) != sum(1 for t in T if t.get("fault")):
        bad.append("n_fault mismatch in " + d["label"])
if two:
    bad.append(f"{two} failures right after a failure")
if not (0.05 <= nf / max(1, n) <= 0.11):
    bad.append(f"trace failure rate {nf}/{n}")
msg = (f"training episodes={n_train}, act steps={n}, spurious failures={nf} ({100.0 * nf / max(1, n):.1f}%), none twice in a "
       f"row, failed steps keep score and reward 0; evaluation failure rate {efr}; all reward_mode=v3, step rewards add up; "
       f"sampled score {ro[0].get('finrl/sw_score', 0):.1f} / {ro[-1].get('finrl/sw_score', 0):.1f}" if ro else "no rollouts")
print(("FAIL " + "; ".join(bad[:4]) + " | " if bad else "OK ") + msg)
