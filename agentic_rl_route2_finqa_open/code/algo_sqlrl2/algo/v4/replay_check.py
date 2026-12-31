#!/usr/bin/env python3
"""Replay check of per-step credit assignment on saved v2 training trajectories (no GPU, no model).

  python replay_check.py --trace cost_s1=/root/.../sqlrl2_cost_s1/trace/trace.jsonl [--trace ...] \
      --features /root/autodl-tmp/arl/v2/stats/features/features_train.jsonl --out DIR [--max-steps N]

Input: rewards.trace_record lines (one per trajectory: rollout_id, group_index, ids, score, per_question, summary,
turns[action, tool, ok, tables, cost, question, ...]); features_*.jsonl gives each question id's gold tables
(computed on the machine with metrics.question_features, the same authorizer-based definition as training).
Training step = rollout_id; group = (rollout_id, group_index) = 8 trajectories of one session.

For every configuration (baseline x process-reward scale x GAE lambda) it recomputes every step's advantage with
stepcredit.compute (the code the training hook uses) and reports
  * sums:  max |sum of outcome+cost step rewards - trace score|, max |sum of process rewards| (must be ~0)
  * explained variance of the remaining return by the baseline (out-of-fold for fit)
  * class tables (mean, sd, p10/p50/p90, n, cluster t): STATE classes (phase, turn bin, Phi bin, phase x turn)
    must be ~0 -- a nonzero mean there is a baseline bug (v1 group C); ACTION classes (tool kind, first time
    a required table is seen, duplicate, irrelevant view, correct / wrong submission) should have the intended
    sign. Alarm rule (state classes): |mean| > --alarm-mean and |cluster t| > --alarm-t, n >= --min-n.
    Cluster = training-step group (8 trajectories of one prompt), the unit the advantages are computed in.
Writes <out>/summary.json (small) and <out>/classes_<config>.csv; prints a compact summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stepcredit as SC  # noqa: E402

TURN_BINS = ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, 8, "6-8"), (9, 12, "9-12"), (13, 99, "13+"))


def turn_bin(t):
    for lo, hi, name in TURN_BINS:
        if lo <= t <= hi:
            return name
    return "13+"


def phi_bin(x):
    return "0" if x <= 1e-9 else ("1" if x >= 1 - 1e-9 else "mid")


def default_configs(scale: float):
    P = SC.StepParams
    out = {
        "traj": P(baseline="traj", proc_scale=0.0),
        "v1C_shared_proc": P(baseline="shared", proc_scale=scale),
        "v1C_shared_noproc": P(baseline="shared", proc_scale=0.0),
        "fitshaped_proc_l09": P(baseline="fit", proc_scale=scale, gae_lambda=0.9, v_target="shaped"),
    }
    for base in ("phase", "fit"):
        for lam, tag in ((1.0, "l1"), (0.9, "l09"), (0.7, "l07")):
            out[f"{base}_noproc_{tag}"] = P(baseline=base, proc_scale=0.0, gae_lambda=lam)
            out[f"{base}_proc_{tag}"] = P(baseline=base, proc_scale=scale, gae_lambda=lam)
    return out


class Acc:
    """Streaming per-class statistics with a fixed-bin histogram for quantiles and cluster sums for a t-stat."""
    LO, HI, NB = -1.6, 1.6, 640

    def __init__(self):
        self.n = 0
        self.s = 0.0
        self.ss = 0.0
        self.h = [0] * (self.NB + 2)
        self.cl = {}

    def add(self, a, cluster):
        self.n += 1
        self.s += a
        self.ss += a * a
        b = int((a - self.LO) / (self.HI - self.LO) * self.NB)
        self.h[min(self.NB + 1, max(0, b + 1))] += 1
        c = self.cl.get(cluster)
        if c is None:
            self.cl[cluster] = [a, 1]
        else:
            c[0] += a
            c[1] += 1

    def q(self, f):
        target = f * self.n
        run = 0
        for i, c in enumerate(self.h):
            run += c
            if run >= target:
                return self.LO + (i - 0.5) * (self.HI - self.LO) / self.NB
        return self.HI

    def row(self):
        mean = self.s / self.n
        sd = math.sqrt(max(0.0, self.ss / self.n - mean * mean))
        # cluster-robust t for the mean (CR0 with small-sample factor)
        G = len(self.cl)
        if G > 1:
            v = sum((cs - cn * mean) ** 2 for cs, cn in self.cl.values()) / (self.n ** 2) * G / (G - 1)
            t = mean / math.sqrt(v) if v > 0 else float("inf") * (1 if mean > 0 else -1 if mean < 0 else 0)
        else:
            t = float("nan")
        return {"n": self.n, "mean": mean, "sd": sd, "p10": self.q(0.1), "p50": self.q(0.5), "p90": self.q(0.9),
                "t": t, "clusters": G}


STATE_DIMS = ("phase", "turn", "phi", "phase_turn")
ACTION_DIMS = ("kind", "new_gold", "dup", "irrelevant", "submit", "after_full_kind", "kind_new_gold", "combo")


def class_keys(s, k):
    sub = "submit_correct" if s["submit_correct"] else ("submit_wrong" if s["submit_correct"] is False else "-")
    tb = turn_bin(s["t"])
    after_full = s["phi"] >= 1 - 1e-9 and s["answered"] < k
    return {
        "phase": str(s["answered"]),
        "turn": tb,
        "phi": phi_bin(s["phi"]),
        "phase_turn": f"{s['answered']}|{tb}",
        "kind": str(s["kind"]),
        "new_gold": str(s["new_gold"]),
        "dup": str(s["dup"]),
        "irrelevant": str(s["irrelevant"]),
        "submit": sub,
        "after_full_kind": str(s["kind"]) if after_full else None,
        "kind_new_gold": f"{s['kind']}|{'first' if s['new_gold'] else '-'}",
        "combo": f"{s['kind']}|{'first' if s['new_gold'] else '-'}|{'dup' if s['dup'] else '-'}|"
                 f"{'irr' if s['irrelevant'] else '-'}|ph{s['answered']}|t{tb}",
    }


def load_features(path):
    out = {}
    with open(path) as f:
        for line in f:
            x = json.loads(line)
            out[x["id"]] = x.get("gold_tables") or []
    return out


def read_trace(path, feats, max_steps=None):
    """-> {rollout_id: [Traj]} plus counters."""
    steps, bad = {}, {"missing_features": 0, "no_turns": 0}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            rid = r["rollout_id"]
            if max_steps is not None and rid >= max_steps:
                continue
            gold = set()
            for q in r.get("ids") or []:
                if q not in feats:
                    bad["missing_features"] += 1
                gold.update(str(t).lower() for t in feats.get(q, []))
            summ = r.get("summary") or {}
            turns = r.get("turns") or []
            if not turns:
                bad["no_turns"] += 1
                continue
            tr = SC.Traj(group=(rid, r.get("group_index")), turns=turns, per_question=r.get("per_question") or [],
                         k=int(summ.get("k") or len(r.get("ids") or [1])), budget=int(summ.get("budget") or 16),
                         gold_tables=frozenset(gold), score=float(r.get("score") or 0.0),
                         key=(rid, r.get("group_index"), r.get("sample_index")))
            steps.setdefault(rid, []).append(tr)
    return steps, bad


def run(args):
    feats = load_features(args.features)
    configs = default_configs(args.proc_scale)
    if args.only:
        configs = {k: v for k, v in configs.items() if k in args.only.split(",")}
    acc = {c: {} for c in configs}  # config -> (scope, dim, key) -> Acc
    ev = {c: {} for c in configs}  # config -> run|run@t1|run@t>1 -> [sse, sum g, sum g^2, n]
    pairs = [("fit_proc_l1", "fit_noproc_l1"), ("fit_proc_l09", "fit_noproc_l09"), ("fit_proc_l07", "fit_noproc_l07"),
             ("phase_proc_l1", "phase_noproc_l1"), ("fit_noproc_l09", "fit_noproc_l1"),
             ("fit_noproc_l07", "fit_noproc_l1"), ("phase_noproc_l07", "phase_noproc_l1"),
             ("fitshaped_proc_l09", "fit_noproc_l09"), ("v1C_shared_proc", "v1C_shared_noproc")]
    # [sum |d|, max |d|, n, max |d + c*Phi(s_t)| (= 0 iff the difference is the state shift -c*Phi)]
    pair_diff = {f"{a} - {b}": [0.0, 0.0, 0, 0.0] for a, b in pairs if a in configs and b in configs}
    betas = {}
    sums = {}
    rloo = {}
    io = {}
    t0 = time.time()
    for spec in args.trace:
        name, path = spec.split("=", 1)
        by_step, bad = read_trace(path, feats, args.max_steps)
        io[name] = {"steps": len(by_step), "trajectories": sum(len(v) for v in by_step.values()), **bad}
        smax = [0.0, 0.0, 0]
        for rid in sorted(by_step):
            trajs = by_step[rid]
            step_A = {}
            for cname, p in configs.items():
                res = SC.compute(trajs, p)
                step_A[cname] = res["A"]
                if cname == "fit_proc_l1" and "beta_all" in res["diag"]:
                    for kk, vv in res["diag"]["beta_all"].items():
                        betas.setdefault(name, {}).setdefault(kk, []).append(vv)
                if cname in ("fit_proc_l1", "v1C_shared_proc"):
                    for tr in trajs:
                        a, b = SC.step_sum_check(tr)
                        if abs(a) > 1e-9:
                            smax[2] += 1
                        smax[0] = max(smax[0], abs(a))
                        smax[1] = max(smax[1], abs(b))
                for gs, vs in zip(res["Gfit"], res["V"]):
                    for j, (g, v) in enumerate(zip(gs, vs)):
                        for sc in (name, name + ("@t1" if j == 0 else "@t>1")):
                            e = ev[cname].setdefault(sc, [0.0, 0.0, 0.0, 0])
                            e[0] += (g - v) ** 2
                            e[1] += g
                            e[2] += g * g
                            e[3] += 1
                for tr, As in zip(trajs, res["A"]):
                    cl = (name, tr.group)
                    for s, a in zip(tr.steps, As):
                        keys = class_keys(s, tr.k)
                        for dim, key in keys.items():
                            if key is None:
                                continue
                            for scope in (name, "ALL"):
                                d = acc[cname].setdefault((scope, dim, key), None)
                                if d is None:
                                    d = acc[cname][(scope, dim, key)] = Acc()
                                d.add(a, cl)
            mloo = SC._loo_means(trajs, SC._group_index(trajs))
            e = rloo.setdefault(name, [0.0, 0.0, 0.0, 0])
            for tr, mm in zip(trajs, mloo):
                e[0] += (tr.score - mm) ** 2
                e[1] += tr.score
                e[2] += tr.score ** 2
                e[3] += 1
            for key in pair_diff:
                a, b = key.split(" - ")
                ca = configs[a].c - configs[b].c
                for tr, X, Y in zip(trajs, step_A[a], step_A[b]):
                    for s_, x, y in zip(tr.steps, X, Y):
                        pair_diff[key][0] += abs(x - y)
                        pair_diff[key][1] = max(pair_diff[key][1], abs(x - y))
                        pair_diff[key][2] += 1
                        pair_diff[key][3] = max(pair_diff[key][3], abs(x - y + ca * s_["phi"]))
        sums[name] = {"max_abs_outcome_cost_minus_score": smax[0], "max_abs_process_sum": smax[1],
                      "n_traj_sum_mismatch_gt_1e-9": smax[2]}
        print(f"[{time.time() - t0:.0f}s] {name}: {io[name]}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    summary = {"io": io, "sums": sums, "proc_scale": args.proc_scale, "configs": {}, "beta_fit_proc_l1": {},
               "alarm_rule": {"mean": args.alarm_mean, "t": args.alarm_t, "min_n": args.min_n}}
    summary["ev_rloo_t1_reference"] = {k: (1 - (v[0] / v[3]) / (v[2] / v[3] - (v[1] / v[3]) ** 2))
                                       for k, v in rloo.items()}
    summary["adv_diff_mean_abs_max_abs_maxresid_state_shift"] = {
        k: [v[0] / max(1, v[2]), v[1], v[3]] for k, v in pair_diff.items()}
    for name, bs in betas.items():
        summary["beta_fit_proc_l1"][name] = {k: sum(v) / len(v) for k, v in bs.items()}
    for cname in configs:
        rows = []
        for (scope, dim, key), d in sorted(acc[cname].items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
            r = d.row()
            rows.append({"scope": scope, "dim": dim, "key": key, **r})
        with open(os.path.join(args.out, f"classes_{cname}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
        alarms = [r for r in rows if r["dim"] in STATE_DIMS and r["n"] >= args.min_n
                  and abs(r["mean"]) > args.alarm_mean and abs(r["t"]) > args.alarm_t]
        evs = {}
        for run_name, (sse, s1, s2, n) in ev[cname].items():
            var = s2 / n - (s1 / n) ** 2
            evs[run_name] = 1 - (sse / n) / var if var > 0 else None
        pick = {}
        for r in rows:
            if r["scope"] != "ALL" or r["dim"] in ("combo", "phase_turn"):
                continue
            pick.setdefault(r["dim"], {})[str(r["key"])] = [r["n"], round(r["mean"], 4), round(r["t"], 1)]
        summary["configs"][cname] = {
            "params": vars(configs[cname]), "explained_variance": evs,
            "n_state_alarms_ALL": sum(1 for r in alarms if r["scope"] == "ALL"),
            "n_state_alarms_per_run": sum(1 for r in alarms if r["scope"] != "ALL"),
            "state_alarms_ALL": [[r["dim"], r["key"], r["n"], round(r["mean"], 4), round(r["t"], 1)]
                                 for r in alarms if r["scope"] == "ALL"][:20],
            "classes_ALL": pick,
        }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}", flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="append", required=True, help="name=path/to/trace.jsonl")
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--proc-scale", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--alarm-mean", type=float, default=0.05)
    ap.add_argument("--alarm-t", type=float, default=4.0)
    ap.add_argument("--min-n", type=int, default=50)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
