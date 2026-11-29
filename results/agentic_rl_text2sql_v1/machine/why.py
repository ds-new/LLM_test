#!/usr/bin/env python3
"""arl_analysis: attribution analysis for "why process rewards did worse" (WHY_PROCESS_REWARD.md), CPU only,
read-only on ckpt/sqlrl_<G>_s1234/trace/trace.jsonl. Writes out/why_*.csv.

Advantage re-computation (same rule as sqlrl rewards.reward_post_process, adv_norm=mean, all three groups):
  group g = trajectories of one prompt in one rollout step (same rollout_id step, same group_index);
  mu_g = mean of trajectory returns R_i (= trace 'score'); A_{i,t} = G_{i,t} - mu_g with G_{i,t} = trace 'returns'[t].
Loss weight (slime, calculate_per_token_loss off): each trajectory's token sum is divided by the trajectory's total
loss-token count (rollout_mask_sums, batch_builder.py:316-321 -> cp_utils.py:83), then / global batch (loss.py:1569).
The trace has no per-turn token counts, so per-token weight is approximated as A_{i,t} / K_i (K_i = number of turns,
i.e. equal generated tokens per turn). Stated as an approximation everywhere it is used.

Outputs (B5 = bins of 5 rollouts, k = rollout_id = completed updates when sampled):
  why_groups.csv     per G, rollout: prompt-group composition (all correct / all wrong / mixed), share of sum A^2
                     coming from all-correct groups (segment-level and trajectory-normalised).
  why_turnadv.csv    per G, B5, category: n, mean advantage, frac negative, mean A/K.  categories: turn1..turn6,
                     after_phi1 (turns whose previous query already had Phi=1), submit_turn, submit_after_phi1,
                     exec_after_phi1.
  why_decision.csv   per G, B5: at states with Phi_{t-1}=1 (correct result already seen, t>=2): counts of
                     submit / execute / other next actions; mean A and mean A/K for each; delta(exec - submit).
  why_bcorr.csv      per G, B5: within-group corr(score, n_exec), corr(score, n_turns); R^2 of score~n_turns inside
                     all-correct groups; mean score of correct trajectories by n_turns.
  why_errors.csv     per G, B5: correct / submitted-wrong / unsubmitted with 6 turns / unsubmitted other (text) /
                     truncated / has invalid_call; 6-turn trajectories: fraction that submit at the 6th turn.
  why_turnacc.csv    per G, bin of 10 rollouts, n_turns: n, accuracy, submit rate.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import defaultdict

ARL = os.environ.get("ARL_ROOT", "/root/autodl-tmp/arl")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ARL, "analysis/out")
GROUPS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A", "B", "C"]


def load(G):
    p = os.path.join(ARL, "ckpt", f"sqlrl_{G}_s1234", "trace", "trace.jsonl")
    runs, last = defaultdict(list), None
    if not os.path.exists(p):
        return {}
    for line in open(p, errors="replace"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        rid = int(r["rollout_id"])
        if rid != last and rid in runs:
            runs[rid] = []
        last = rid
        runs[rid].append(r)
    return runs


def r4(x):
    return "" if x is None else (round(x, 4) if isinstance(x, float) else x)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def main():
    W = {k: [] for k in ("groups", "turnadv", "decision", "bcorr", "errors", "turnacc")}
    for G in GROUPS:
        runs = load(G)
        if not runs:
            continue
        b5 = defaultdict(lambda: defaultdict(list))   # (bin) -> cat -> list of (A, A/K)
        dec = defaultdict(lambda: defaultdict(list))  # bin -> action -> [(A, A/K)]
        bc = defaultdict(lambda: {"de": [], "dt": [], "ds": [], "ac_t": [], "ac_s": [], "sc_by_k": defaultdict(list)})
        er = defaultdict(lambda: defaultdict(int))
        ta = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
        for rid in sorted(runs):
            trajs = runs[rid]
            by_g = defaultdict(list)
            for t in trajs:
                by_g[t.get("group_index")].append(t)
            n_all1 = n_all0 = n_mix = 0
            a2_seg = a2_seg_all1 = a2_tn = a2_tn_all1 = 0.0
            bn = rid // 5
            for g, ts in by_g.items():
                cs = [int(t.get("correct") or 0) for t in ts]
                all1, all0 = all(cs), not any(cs)
                n_all1 += all1
                n_all0 += all0
                n_mix += not (all1 or all0)
                mu = sum(float(t.get("score") or 0) for t in ts) / len(ts)
                # B-type correlations (within group, demeaned)
                ex = [sum(1 for a in (t.get("actions") or []) if a == "execute") for t in ts]
                kk = [int(t.get("n_turns") or len(t.get("actions") or [])) for t in ts]
                ss = [float(t.get("score") or 0) for t in ts]
                me, mk = sum(ex) / len(ex), sum(kk) / len(kk)
                for e, k, s in zip(ex, kk, ss):
                    bc[bn]["de"].append(e - me)
                    bc[bn]["dt"].append(k - mk)
                    bc[bn]["ds"].append(s - mu)
                    if all1:
                        bc[bn]["ac_t"].append(k - mk)
                        bc[bn]["ac_s"].append(s - mu)
                for t, c, k, s in zip(ts, cs, kk, ss):
                    if c:
                        bc[bn]["sc_by_k"][k].append(s)
                for t, c in zip(ts, cs):
                    acts = t.get("actions") or []
                    rets = t.get("returns") or [t.get("score")] * len(acts)
                    phi = t.get("phi") or []
                    K = max(1, len(acts))
                    sub = t.get("submitted_sql") is not None
                    for i, a in enumerate(acts):
                        G_t = float(rets[i]) if i < len(rets) and rets[i] is not None else float(t.get("score") or 0)
                        A = G_t - mu
                        a2_seg += A * A
                        a2_tn += A * A / K
                        if all1:
                            a2_seg_all1 += A * A
                            a2_tn_all1 += A * A / K
                        cat = [f"turn{min(i + 1, 6)}"]
                        prev1 = i >= 1 and i - 1 < len(phi) and phi[i - 1] is not None and float(phi[i - 1]) >= 1.0
                        if prev1:
                            cat.append("after_phi1")
                            dec[bn][a if a in ("submit", "execute") else "other"].append((A, A / K))
                        if a == "submit":
                            cat.append("submit_turn")
                            if prev1:
                                cat.append("submit_after_phi1")
                        if a == "execute" and prev1:
                            cat.append("exec_after_phi1")
                        for cc in cat:
                            b5[bn][cc].append((A, A / K))
                    # errors
                    st = t.get("status")
                    if c:
                        er[bn]["correct"] += 1
                    elif sub:
                        er[bn]["submitted_wrong"] += 1
                    elif st == "truncated":
                        er[bn]["truncated_unsub"] += 1
                    elif K >= 6:
                        er[bn]["unsub_6turns"] += 1
                    else:
                        er[bn]["unsub_other"] += 1
                    er[bn]["n"] += 1
                    er[bn]["has_invalid"] += any(a == "invalid_call" for a in acts)
                    er[bn]["truncated_any"] += st == "truncated"
                    if K >= 6:
                        er[bn]["k6"] += 1
                        er[bn]["k6_submit_last"] += bool(acts) and acts[-1] == "submit"
                        er[bn]["k6_correct"] += c
                    x = ta[rid // 10][min(K, 6)]
                    x[0] += 1
                    x[1] += c
                    x[2] += sub
            n = len(by_g)
            W["groups"].append([G, rid, n, r4(n_all1 / n), r4(n_all0 / n), r4(n_mix / n),
                                r4(a2_seg_all1 / a2_seg) if a2_seg else "", r4(a2_tn_all1 / a2_tn) if a2_tn else "",
                                r4(a2_seg / len(trajs)), r4(a2_tn / len(trajs))])
        for bn in sorted(b5):
            for cat in ["turn1", "turn2", "turn3", "turn4", "turn5", "turn6", "after_phi1", "submit_turn",
                        "submit_after_phi1", "exec_after_phi1"]:
                v = b5[bn].get(cat, [])
                if v:
                    W["turnadv"].append([G, bn * 5, cat, len(v), r4(mean(a for a, _ in v)), r4(mean(float(a < -1e-9) for a, _ in v)),
                                         r4(mean(w for _, w in v))])
            d = dec[bn]
            s, e, o = d.get("submit", []), d.get("execute", []), d.get("other", [])
            ms, me = mean(w for _, w in s), mean(w for _, w in e)
            W["decision"].append([G, bn * 5, len(s), len(e), len(o), r4(mean(a for a, _ in s)), r4(mean(a for a, _ in e)),
                                  r4(ms), r4(me), r4(me - ms) if ms is not None and me is not None else ""])
            q = bc[bn]
            rr = corr(q["ac_t"], q["ac_s"])
            W["bcorr"].append([G, bn * 5, r4(corr(q["de"], q["ds"])), r4(corr(q["dt"], q["ds"])), r4(rr * rr) if rr is not None else "",
                               len(q["ac_t"])] + [r4(mean(q["sc_by_k"].get(k, []))) for k in range(1, 7)])
            x = er[bn]
            nn = x["n"] or 1
            W["errors"].append([G, bn * 5, x["n"]] + [r4(x[k] / nn) for k in ("correct", "submitted_wrong", "unsub_6turns", "unsub_other",
                                                                              "truncated_unsub", "has_invalid", "truncated_any", "k6")] +
                               [r4(x["k6_submit_last"] / x["k6"]) if x["k6"] else "", r4(x["k6_correct"] / x["k6"]) if x["k6"] else ""])
        for b10 in sorted(ta):
            for k in range(1, 7):
                v = ta[b10].get(k)
                if v and v[0]:
                    W["turnacc"].append([G, b10 * 10, k, v[0], r4(v[1] / v[0]), r4(v[2] / v[0])])
    H = {
        "groups": ["group", "k", "n_prompt_groups", "frac_all_correct", "frac_all_wrong", "frac_mixed",
                   "a2_share_all_correct_seg", "a2_share_all_correct_trajnorm", "a2_seg_per_traj", "a2_trajnorm_per_traj"],
        "turnadv": ["group", "k_bin", "category", "n", "mean_adv", "frac_neg", "mean_adv_over_K"],
        "decision": ["group", "k_bin", "n_submit", "n_exec", "n_other", "adv_submit", "adv_exec", "w_submit", "w_exec", "w_exec_minus_submit"],
        "bcorr": ["group", "k_bin", "corr_score_exec", "corr_score_turns", "r2_turns_in_allcorrect", "n_allcorrect_trajs"] +
                 [f"score_correct_k{k}" for k in range(1, 7)],
        "errors": ["group", "k_bin", "n", "correct", "submitted_wrong", "unsub_6turns", "unsub_other", "truncated_unsub",
                   "has_invalid", "truncated_any", "frac_6turns", "k6_submit_at_last", "k6_correct"],
        "turnacc": ["group", "k_bin10", "n_turns", "n", "acc", "submit_rate"],
    }
    for k, rows in W.items():
        with open(os.path.join(OUT, f"why_{k}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(H[k])
            w.writerows(rows)
    print({k: len(v) for k, v in W.items()})


if __name__ == "__main__":
    main()
