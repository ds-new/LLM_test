#!/usr/bin/env python3
"""Replay check of per-step credit assignment on saved v2 training trajectories (no GPU, no model).

  python replay_check.py --trace cost_s1=/root/.../sqlrl2_cost_s1/trace/trace.jsonl [--trace ...] \
      --features /root/autodl-tmp/arl/v2/stats/features/features_train.jsonl --out DIR [--only a,b] [--max-steps N]

Input: rewards.trace_record lines; features_*.jsonl gives each question id's gold tables. Each line is turned into an
environment-agnostic stepcredit.Traj by sqlrl_adapter.from_trace_record. Training step = rollout_id; group =
(rollout_id, group_index) = the 8 trajectories of one session. For every configuration it recomputes every step's
advantage with stepcredit.compute (the code the training hook uses) and reports
  * sums: max |sum of outcome+cost step rewards - trace score|, max |sum of process rewards| (P0/P1 must be ~0)
  * explained variance of the baseline's target
  * class tables (mean, sd, p10/p50/p90, n, cluster t; cluster = group): STATE classes (phase, turn bin, mean-phi
    bin, "some unanswered question has all its required info") must be ~0 -- a nonzero mean there is a baseline
    problem (v1 group C). Alarm: |mean| > --alarm-mean and |t| > --alarm-t and n >= --min-n.
  * "submit vs continue" (dim sc): in states where some unanswered question already has all its required info
    (full) / none has (notfull), the next step is a submission (correct / wrong) or a call that brings new required
    info / a duplicate / an irrelevant view / other.
Writes <out>/summary.json and <out>/classes_<config>.csv; prints progress.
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
import sqlrl_adapter as AD  # noqa: E402
import stepcredit as SC  # noqa: E402

TURN_BINS = ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, 8, "6-8"), (9, 12, "9-12"), (13, 999, "13+"))


def turn_bin(t):
    return next(name for lo, hi, name in TURN_BINS if lo <= t <= hi)


def default_configs():
    P = SC.StepParams
    out = {
        "traj": P(baseline="traj"),
        "v1C_shared_P0_c0.1": P(baseline="shared", proc_form="P0", proc_scale=0.1),
        "noproc_l1": P(proc_scale=0.0, gae_lambda=1.0),
        "noproc_l0.9": P(proc_scale=0.0, gae_lambda=0.9),
    }
    for form in ("P0", "P1", "P2"):
        for lam in (1.0, 0.9):
            for c in (0.05, 0.1, 0.2):
                out[f"{form}_l{lam:g}_c{c:g}"] = P(proc_form=form, proc_scale=c, gae_lambda=lam)
    return out


class Acc:
    LO, HI, NB = -1.6, 1.6, 640

    def __init__(self):
        self.n, self.s, self.ss = 0, 0.0, 0.0
        self.h = [0] * (self.NB + 2)
        self.cl = {}

    def add(self, a, cluster):
        self.n += 1
        self.s += a
        self.ss += a * a
        b = int((a - self.LO) / (self.HI - self.LO) * self.NB)
        self.h[min(self.NB + 1, max(0, b + 1))] += 1
        c = self.cl.setdefault(cluster, [0.0, 0])
        c[0] += a
        c[1] += 1

    def q(self, f):
        run, target = 0, f * self.n
        for i, c in enumerate(self.h):
            run += c
            if run >= target:
                return self.LO + (i - 0.5) * (self.HI - self.LO) / self.NB
        return self.HI

    def row(self):
        mean = self.s / self.n
        sd = math.sqrt(max(0.0, self.ss / self.n - mean * mean))
        G = len(self.cl)
        t = float("nan")
        if G > 1:
            v = sum((cs - cn * mean) ** 2 for cs, cn in self.cl.values()) / (self.n ** 2) * G / (G - 1)
            t = mean / math.sqrt(v) if v > 0 else 0.0
        return {"n": self.n, "mean": mean, "sd": sd, "p10": self.q(0.1), "p50": self.q(0.5), "p90": self.q(0.9),
                "t": t, "clusters": G}


STATE_DIMS = ("phase", "turn", "phase_turn", "phi", "full")


def class_keys(st, r):
    tb = turn_bin(r["t"])
    pm = r["phi_mean"]
    if r["submit"]:
        act = "submit_correct" if r["submit_correct"] else "submit_wrong"
    elif r["new_info"]:
        act = "new_info"
    elif st.tags.get("dup"):
        act = "dup"
    elif st.tags.get("irrelevant"):
        act = "irrelevant"
    else:
        act = "other"
    return {
        "phase": str(r["phase"]), "turn": tb, "phase_turn": f"{r['phase']}|{tb}",
        "phi": "0" if pm <= 1e-9 else ("1" if pm >= 1 - 1e-9 else "mid"), "full": str(r["full_any"]),
        "kind": str(st.tags.get("kind")), "new_info": str(r["new_info"]), "dup": str(bool(st.tags.get("dup"))),
        "irrelevant": str(bool(st.tags.get("irrelevant"))),
        "submit": ("submit_correct" if r["submit_correct"] else "submit_wrong") if r["submit"] else "-",
        "sc": ("full|" if r["full_any"] else "notfull|") + act,
    }


def load_features(path):
    out = {}
    with open(path) as f:
        for line in f:
            x = json.loads(line)
            out[x["id"]] = x.get("gold_tables") or []
    return out


def read_trace(path, gold, max_steps=None):
    steps, bad = {}, {"missing_features": 0, "no_turns": 0}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if max_steps is not None and r["rollout_id"] >= max_steps:
                continue
            bad["missing_features"] += sum(1 for q in r.get("ids") or [] if q not in gold)
            if not r.get("turns"):
                bad["no_turns"] += 1
                continue
            steps.setdefault(r["rollout_id"], []).append(AD.from_trace_record(r, gold))
    return steps, bad


def sc_contrasts(ca):
    """Differences of the sc means (ALL scope): submit vs continue (full), new info vs useless call (notfull)."""
    sc = ca.get("sc", {})
    m = {k: v[1] for k, v in sc.items()}

    def mean_of(keys):
        xs = [(sc[k][0], sc[k][1]) for k in keys if k in sc]
        n = sum(x[0] for x in xs)
        return sum(x[0] * x[1] for x in xs) / n if n else None

    sub = mean_of(["full|submit_correct", "full|submit_wrong"])
    out = {}
    for cont in ("dup", "irrelevant", "other", "new_info"):
        if sub is not None and f"full|{cont}" in m:
            out[f"full: submit - {cont}"] = round(sub - m[f"full|{cont}"], 4)
    for bad in ("dup", "irrelevant", "other"):
        if "notfull|new_info" in m and f"notfull|{bad}" in m:
            out[f"notfull: new_info - {bad}"] = round(m["notfull|new_info"] - m[f"notfull|{bad}"], 4)
    return out


def run(args):
    gold = load_features(args.features)
    configs = default_configs()
    if args.only:
        configs = {k: v for k, v in configs.items() if k in args.only.split(",")}
    acc = {c: {} for c in configs}
    ev = {c: [0.0, 0.0, 0.0, 0] for c in configs}
    sums, io, betas = {}, {}, {}
    t0 = time.time()
    for spec in args.trace:
        name, path = spec.split("=", 1)
        by_step, bad = read_trace(path, gold, args.max_steps)
        io[name] = {"steps": len(by_step), "trajectories": sum(len(v) for v in by_step.values()), **bad}
        smax = {}
        for rid in sorted(by_step):
            trajs = by_step[rid]
            for cname, p in configs.items():
                res = SC.compute(trajs, p)
                if "beta_all" in res["diag"] and cname in ("noproc_l1", "P1_l0.9_c0.1"):
                    for kk, vv in res["diag"]["beta_all"].items():
                        betas.setdefault(cname, {}).setdefault(kk, []).append(vv)
                sm = smax.setdefault(cname, [0.0, 0.0])
                for tr in trajs:
                    a, b = SC.sum_check(tr)
                    sm[0] = max(sm[0], abs(a))
                    sm[1] = max(sm[1], abs(b))
                e = ev[cname]
                for gs, vs in zip(res["Gfit"], res["V"]):
                    for g, v in zip(gs, vs):
                        e[0] += (g - v) ** 2
                        e[1] += g
                        e[2] += g * g
                        e[3] += 1
                for tr, As in zip(trajs, res["A"]):
                    cl = (name, tr.group)
                    for st, r, a in zip(tr.steps, tr.rows, As):
                        for dim, key in class_keys(st, r).items():
                            for scope in (name, "ALL"):
                                d = acc[cname].get((scope, dim, key))
                                if d is None:
                                    d = acc[cname][(scope, dim, key)] = Acc()
                                d.add(a, cl)
        sums[name] = {c: {"max_abs_outcome_cost_minus_score": v[0], "max_abs_process_sum": v[1]}
                      for c, v in smax.items()}
        print(f"[{time.time() - t0:.0f}s] {name}: {io[name]}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    summary = {"io": io, "sums": sums, "configs": {},
               "beta": {c: {k: sum(v) / len(v) for k, v in b.items()} for c, b in betas.items()},
               "alarm_rule": {"mean": args.alarm_mean, "t": args.alarm_t, "min_n": args.min_n}}
    for cname, p in configs.items():
        rows = []
        for (scope, dim, key), d in sorted(acc[cname].items(), key=lambda kv: tuple(map(str, kv[0]))):
            rows.append({"scope": scope, "dim": dim, "key": key, **d.row()})
        with open(os.path.join(args.out, f"classes_{cname}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
        alarms = [r for r in rows if r["dim"] in STATE_DIMS and r["n"] >= args.min_n
                  and abs(r["mean"]) > args.alarm_mean and abs(r["t"]) > args.alarm_t]
        pick = {}
        for r in rows:
            if r["scope"] == "ALL" and r["dim"] != "phase_turn":
                pick.setdefault(r["dim"], {})[str(r["key"])] = [r["n"], round(r["mean"], 4), round(r["t"], 1)]
        sse, s1, s2, n = ev[cname]
        var = s2 / n - (s1 / n) ** 2 if n else 0
        summary["configs"][cname] = {
            "params": vars(p), "fit_on_shaped": p.fit_on_shaped(), "note": p.note(),
            "explained_variance": (1 - (sse / n) / var) if var > 0 else None,
            "n_state_alarms_ALL": sum(1 for r in alarms if r["scope"] == "ALL"),
            "n_state_alarms_per_run": sum(1 for r in alarms if r["scope"] != "ALL"),
            "state_alarms_ALL": [[r["dim"], r["key"], r["n"], round(r["mean"], 4), round(r["t"], 1)]
                                 for r in alarms if r["scope"] == "ALL"][:12],
            "classes_ALL": pick, "sc_contrasts": sc_contrasts(pick),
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
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--alarm-mean", type=float, default=0.05)
    ap.add_argument("--alarm-t", type=float, default=4.0)
    ap.add_argument("--min-n", type=int, default=50)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
