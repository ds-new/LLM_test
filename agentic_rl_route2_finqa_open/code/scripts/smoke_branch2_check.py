#!/usr/bin/env python3
"""smoke_branch2_check.py RUN_DIR [N_SAMPLES [LOG [REWARD_MODE]]] -- checks of the 2-step smoke with SW_BRANCH=2 and
SW_CREDIT=branch (prefix trained, two-level credit).  Prints one line starting with OK or FAIL."""
import collections, json, os, sys  # noqa: E401

run, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
log = sys.argv[3] if len(sys.argv) > 3 else ""
mode = sys.argv[4] if len(sys.argv) > 4 else "v3"
K = n // 2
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
by_idx = collections.defaultdict(list)
tot = n_branch_role = shared = 0
why = collections.Counter()
for line in open(os.path.join(run, "trace", "trace.jsonl")):
    d = json.loads(line)
    S, T, b = d["summary"], d["turns"], d.get("branch")
    if S.get("reward_mode") != mode:
        bad.append("reward_mode " + str(S.get("reward_mode"))); break  # noqa: E702
    if abs(sum(t["reward"] for t in T) - S["return"]) > 1e-9:
        bad.append("step rewards do not add up in " + d["label"]); break  # noqa: E702
    if not d["label"].startswith("sw-train"):
        if b:
            bad.append("branch record in an evaluation episode")
        continue
    if not b or "role" not in b:
        bad.append("training episode without a branch role"); break  # noqa: E702
    tot += 1
    j = d["sample_index"] % n
    want = "trunk" if j == 0 else "scratch" if j < K else "branch"
    if b["role"] != want or b["trunk"] != (j == 0):
        bad.append(f"sample {j} of a group has role {b['role']}")
    if b["role"] == "scratch" and (b["t"] or b.get("fallback")):
        bad.append("a from-the-start sample carries a branch step")
    if b["role"] == "branch":
        n_branch_role += 1
        shared += b["t"] > 0
        why[b.get("fallback") or "shared"] += 1
    G[(d["rollout_id"], d["sample_index"] // n)][j] = (d, b)
    by_idx[d["sample_index"]].append(d)
n_groups = n_shared_groups = 0
for key, mem in G.items():
    n_groups += 1
    if 0 not in mem or mem[0][1]["t"] == 0:
        if any(b["t"] > 0 for _, b in mem.values()):
            bad.append(f"group {key}: members share a prefix the trunk did not publish")
        continue
    d0, b0 = mem[0]
    t = b0["t"]
    if len({d["label"] for d, _ in mem.values()}) != 1:
        bad.append(f"group {key}: more than one task")
    followers = 0
    for j, (d, b) in mem.items():
        if j == 0 or b["t"] == 0:
            continue
        followers += 1
        if b["t"] != t or b.get("prefix_len") != b0.get("prefix_len"):
            bad.append(f"group {key}: branch step / prefix length differ from the trunk")
        if len(d["turns"]) < t or [x.get("cmd") for x in d["turns"][:t]] != [x.get("cmd") for x in d0["turns"][:t]]:
            bad.append(f"group {key}: prefix commands differ from the trunk")
        if [x["span"] for x in d["turns"][:t]] != [x["span"] for x in d0["turns"][:t]]:
            bad.append(f"group {key}: prefix spans differ from the trunk")
        if [x["score_after"] for x in d["turns"][:t]] != [x["score_after"] for x in d0["turns"][:t]]:
            bad.append(f"group {key}: prefix scores differ from the trunk")
    n_shared_groups += followers > 0
# the credit records
adv = []
p_adv = os.path.join(run, "trace", "branch_adv.jsonl")
if os.path.exists(p_adv):
    adv = [json.loads(x) for x in open(p_adv)]
else:
    bad.append("no trace/branch_adv.jsonl")
two = matched = unmatched = 0
pre_abs, suf_abs = [], []
for r in adv:
    M = r["members"]
    R = [m["R"] for m in M]
    for m in M:
        c = [d for d in by_idx.get(m["index"], []) if d["label"] == r["label"]]
        if len(c) == 1:
            matched += 1
            if abs(c[0]["summary"]["return"] - m["R"]) > 1e-9:
                bad.append(f"return of sample {m['index']} differs between the trace and the credit record")
        else:
            unmatched += 1
    if r["n_shared"] == 0:
        v = sum(R) / len(R)
        if any(abs(m["A"] - (m["R"] - v)) > 1e-9 for m in M) or abs(r["V0"] - v) > 1e-9:
            bad.append(f"ordinary group {r['group']}: A != R - group mean")
        continue
    two += 1
    tr = [m for m in M if m["role"] == "trunk"]
    fol = [m for m in M if m["role"] == "branch" and "prefix_len" in m]
    start = [m for m in M if m not in fol]
    if len(tr) != 1 or len(fol) != r["n_shared"] or len(start) != r["n_start"]:
        bad.append(f"group {r['group']}: membership does not match the counts"); continue  # noqa: E702
    tr = tr[0]
    v0 = sum(m["R"] for m in start) / len(start)
    vt = sum(m["R"] for m in [tr] + fol) / (1 + len(fol))
    if abs(v0 - r["V0"]) > 1e-9 or abs(vt - r["Vt"]) > 1e-9:
        bad.append(f"group {r['group']}: V0 / Vt are not the means of their members")
    if abs(tr["A_prefix"] - (vt - v0)) > 1e-9 or abs(tr["A"] - (tr["R"] - vt)) > 1e-9:
        bad.append(f"group {r['group']}: trunk credit")
    if tr["prefix_train_tokens"] <= 0 or not 0 < tr["prefix_len"] < tr["L"]:
        bad.append(f"group {r['group']}: the trunk's prefix is not trained")
    for m in fol:
        if abs(m["A"] - (m["R"] - vt)) > 1e-9 or m["prefix_train_tokens"] != 0 or m["prefix_len"] != tr["prefix_len"]:
            bad.append(f"group {r['group']}: branch credit / prefix mask")
    for m in start:
        if m is not tr and abs(m["A"] - (m["R"] - v0)) > 1e-9:
            bad.append(f"group {r['group']}: from-the-start credit")
    pre_abs.append(abs(vt - v0))
    suf_abs += [abs(m["R"] - vt) for m in [tr] + fol]
if adv and len(adv) != n_groups:
    bad.append(f"{len(adv)} credit records for {n_groups} groups")
if adv and two != n_shared_groups:
    bad.append(f"{two} two-level credit records but {n_shared_groups} groups with followers in the trace")
if adv and matched < 0.9 * (matched + unmatched):
    bad.append(f"only {matched} of {matched + unmatched} credit members found in the trace")
rate = shared / max(1, n_branch_role)
if rate < 0.40:
    bad.append(f"only {100 * rate:.0f}% of the branch samples share a prefix")
if why["diverged"] > 0.25 * max(1, n_branch_role):
    bad.append(f"{why['diverged']} diverged replays")
if why["timeout"]:
    bad.append(f"{why['timeout']} timeouts")
n_tl = -1
if log:
    txt = open(log, errors="replace").read()
    n_tl = txt.count("teacher_log_probs'")
    if n_tl < 1:
        bad.append("the training log shows no per-token advantages (teacher_log_probs)")
    if "do not add up" in txt:
        bad.append("'do not add up' in the log")
mean = lambda v: sum(v) / len(v) if v else float("nan")  # noqa: E731
msg = (f"training episodes={tot}, groups={n_groups} (two-level credit in {two}), branch samples sharing a prefix "
       f"{shared}/{n_branch_role} ({100 * rate:.0f}%), others: {dict((k, v) for k, v in why.items() if k != 'shared')}; "
       f"roles trunk / {K - 1} from the start / {n - K} branches; prefix commands, spans, scores equal to the trunk; "
       f"trunk prefix trained, branch prefix masked; V0, Vt, credits recomputed ({matched} returns matched with the trace); "
       f"mean |Vt-V0| {mean(pre_abs):.3f}, mean |R-Vt| {mean(suf_abs):.3f}; per-token advantages in the log: {n_tl}; "
       f"evaluation without branching; reward_mode={mode}, step rewards add up")
print(("FAIL " + "; ".join(bad[:4]) + " | " if bad else "OK ") + msg)
