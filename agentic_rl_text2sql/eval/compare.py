#!/usr/bin/env python3
"""Statistics for the Text-to-SQL A/B/C comparison (arl_eval). numpy only (no scipy).

Input = final_eval.sh output: <root>/<model>/<set>/trajectories.jsonl (one record per item, see
evalmetrics.make_record; keys used: id, db_id, gold_empty, correct[_strict][_rescored], rescore_gold_error,
submitted, n_turns, n_exec, n_tool_errors, n_invalid_calls, constant_submit, status).

Subcommands
  table   --root R --set dev [--subset all|nonempty] [--metric correct_strict_rescored|...] [--models a,b]
          per model: accuracy, item-bootstrap 95% CI, db-cluster-bootstrap 95% CI, binomial SE
  pair    --root R --set dev --a X --b Y [--subset ...] [--metric ...]
          McNemar exact test + paired item/cluster bootstrap CI of acc(Y)-acc(X) + behaviour deltas
  report  --root R --set dev --pairs X:Y,X:Z,... [--subset ...] [--json out.json] [--md out.md]
  curves  --run-dir ckpt/sqlrl_A_s1234 --group A --out-prefix DIR/A
          -> <prefix>_eval.csv (step, val/dev greedy acc during training) and <prefix>_train.csv
             (per-step sqlrl/* trajectory metrics; n_exec per trajectory from trace/trace.jsonl)
  select  --eval-csv DIR/A_eval.csv --iters 29,59,89,119,149 [--key val]
          frozen rule (EVAL_PLAN.md): highest training-time val greedy acc among saved iterations,
          ties -> earliest
  mde     --n 1034 --disc 0.10 [--alpha 0.05 --power 0.8]   minimal detectable paired difference
Bootstrap: B=10000 (--B), seed 0 (--seed); percentile intervals.
"""

from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

BEHAVIOUR = [  # (name, per-record function); means over items
    ("submit_rate", lambda r: float(r["submitted"])),
    ("avg_turns", lambda r: float(r["n_turns"])),
    ("avg_exec", lambda r: float(r["n_exec"])),
    ("episodes_with_tool_error", lambda r: float(r["n_tool_errors"] > 0)),
    ("episodes_with_format_error", lambda r: float(r["n_invalid_calls"] > 0)),
    ("constant_submit_rate", lambda r: float(r["constant_submit"])),
    ("truncated_rate", lambda r: float(r["status"] == "truncated")),
]


# ----------------------------------------------------------------------------- loading
def load_records(root, model, set_name, subset="all"):
    p = os.path.join(root, model, set_name, "trajectories.jsonl")
    recs = [json.loads(l) for l in open(p) if l.strip()]
    recs = [r for r in recs if not r.get("rescore_gold_error")]  # gold fails even serially (expected none)
    if subset == "nonempty":
        recs = [r for r in recs if not r.get("gold_empty")]
    return recs


def align(ra, rb):
    """Same items in the same order (by id); raises if the item sets differ."""
    ia = {r["id"]: r for r in ra}
    ib = {r["id"]: r for r in rb}
    if set(ia) != set(ib):
        raise ValueError(f"item sets differ: {len(set(ia) ^ set(ib))} ids not shared")
    ids = sorted(ia)
    return [ia[i] for i in ids], [ib[i] for i in ids]


# ----------------------------------------------------------------------------- bootstrap
def _cluster_index(recs):
    dbs = sorted({r["db_id"] for r in recs})
    pos = {d: i for i, d in enumerate(dbs)}
    return np.array([pos[r["db_id"]] for r in recs]), len(dbs)


def boot_mean(x, B=10000, seed=0):
    """Item bootstrap of a mean; returns (lo, hi) 95% percentile CI."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(B, n))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_cluster_mean(x, cl, n_cl, B=10000, seed=0):
    """Cluster (database) bootstrap of a ratio mean: resample databases with replacement,
    statistic = sum(x over chosen dbs) / count(items over chosen dbs)."""
    x = np.asarray(x, dtype=float)
    s = np.bincount(cl, weights=x, minlength=n_cl)
    c = np.bincount(cl, minlength=n_cl).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(B, n_cl))
    m = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value (binomial test on discordant pairs, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2.0 ** n
    return min(1.0, 2 * p)


# ----------------------------------------------------------------------------- statistics
def model_stats(recs, metric="correct", B=10000, seed=0):
    x = np.array([float(r[metric]) for r in recs])
    cl, n_cl = _cluster_index(recs)
    n = len(x)
    p = float(x.mean())
    out = {"n": n, "n_db": n_cl, "acc": p, "se_binom": math.sqrt(p * (1 - p) / n),
           "ci_item": boot_mean(x, B, seed), "ci_cluster": boot_cluster_mean(x, cl, n_cl, B, seed)}
    out["se_cluster_approx"] = (out["ci_cluster"][1] - out["ci_cluster"][0]) / (2 * 1.96)
    for name, f in BEHAVIOUR:
        out[name] = float(np.mean([f(r) for r in recs]))
    sub = [r for r in recs if r["submitted"]]
    out["acc_given_submitted"] = float(np.mean([float(r[metric]) for r in sub])) if sub else None
    return out


def paired_stats(ra, rb, metric="correct", B=10000, seed=0):
    """Effect = model b minus model a, on the same items."""
    ra, rb = align(ra, rb)
    xa = np.array([float(r[metric]) for r in ra])
    xb = np.array([float(r[metric]) for r in rb])
    n = len(xa)
    b01 = int(((xa == 1) & (xb == 0)).sum())  # a right, b wrong
    b10 = int(((xa == 0) & (xb == 1)).sum())  # a wrong, b right
    d = xb - xa
    cl, n_cl = _cluster_index(ra)
    out = {"n": n, "acc_a": float(xa.mean()), "acc_b": float(xb.mean()), "diff": float(d.mean()),
           "a_only_correct": b01, "b_only_correct": b10, "discordant_rate": (b01 + b10) / n,
           "mcnemar_p": mcnemar_exact(b01, b10),
           "ci_item": boot_mean(d, B, seed), "ci_cluster": boot_cluster_mean(d, cl, n_cl, B, seed)}
    beh = {}
    for name, f in BEHAVIOUR:
        dv = np.array([f(y) - f(x) for x, y in zip(ra, rb)])
        beh[name] = {"a": float(np.mean([f(x) for x in ra])), "b": float(np.mean([f(y) for y in rb])),
                     "diff": float(dv.mean()), "ci_item": boot_mean(dv, B, seed),
                     "ci_cluster": boot_cluster_mean(dv, cl, n_cl, B, seed)}
    # acc among submitted: ratio, paired item bootstrap
    sa = np.array([float(r["submitted"]) for r in ra])
    sb = np.array([float(r["submitted"]) for r in rb])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        ga = (xa * sa)[idx].sum(1) / sa[idx].sum(1)
        gb = (xb * sb)[idx].sum(1) / sb[idx].sum(1)
    dd = gb - ga
    dd = dd[np.isfinite(dd)]
    beh["acc_given_submitted"] = {
        "a": float((xa * sa).sum() / sa.sum()) if sa.sum() else None,
        "b": float((xb * sb).sum() / sb.sum()) if sb.sum() else None,
        "diff": (float((xb * sb).sum() / sb.sum() - (xa * sa).sum() / sa.sum()) if sa.sum() and sb.sum() else None),
        "ci_item": (float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))) if len(dd) else None}
    out["behaviour"] = beh
    return out


def mde_paired(n, disc, alpha=0.05, power=0.8):
    """Approximate minimal detectable difference in accuracy for a paired (McNemar) comparison with
    n items and discordant-pair rate disc: SE(diff) ~= sqrt(disc/n) (for small true differences)."""
    z = {0.05: 1.959964, 0.01: 2.575829}.get(alpha, 1.959964)
    zb = {0.8: 0.841621, 0.9: 1.281552}.get(power, 0.841621)
    return (z + zb) * math.sqrt(disc / n)


# ----------------------------------------------------------------------------- training curves
_EVAL_RE = re.compile(r"\beval (\d+): (\{.*\})\s*$")
_ROLL_RE = re.compile(r"sqlrl rollout (\d+): (\{.*\})\s*$")


def parse_train_logs(paths):
    """Returns (eval_by_rollout, sqlrl_by_rollout). Later files (attempts) override earlier ones."""
    ev, tr = {}, {}
    for p in paths:
        for line in open(p, errors="replace"):
            m = _EVAL_RE.search(line)
            if m:
                try:
                    d = ast.literal_eval(m.group(2))
                except Exception:
                    continue
                ev.setdefault(int(m.group(1)), {}).update(d)
                continue
            m = _ROLL_RE.search(line)
            if m:
                try:
                    tr[int(m.group(1))] = ast.literal_eval(m.group(2))
                except Exception:
                    pass
    return ev, tr


def trace_exec_counts(trace_path):
    """Per rollout: mean number of execute actions per trajectory (from SQLRL_TRACE_DIR/trace.jsonl)."""
    agg = defaultdict(lambda: [0, 0])
    if not os.path.exists(trace_path):
        return {}
    last = None
    for l in open(trace_path, errors="replace"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        rid = int(r["rollout_id"])
        if rid != last and rid in agg:  # step re-run after a resume: keep the latest run only
            agg[rid] = [0, 0]
        last = rid
        a = agg[rid]
        a[0] += 1
        a[1] += sum(1 for x in (r.get("actions") or []) if x == "execute")
    return {k: {"n_exec": v[1] / v[0], "trace_trajectories": v[0]} for k, v in agg.items()}


def eval_step(rollout_id, is_pretrain):
    return 0 if is_pretrain else rollout_id + 1


def write_curves(run_dir, group, prefix):
    logs = sorted(glob.glob(os.path.join(run_dir, "train*.log")),
                  key=lambda p: (0 if os.path.basename(p) == "train.log" else 1, p))
    ev, tr = parse_train_logs(logs)
    ex = trace_exec_counts(os.path.join(run_dir, "trace", "trace.jsonl"))
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    # eval: rollout 0 is logged twice only if eval_interval==1; with interval 10 "eval 0" = before training
    keys = sorted({k for d in ev.values() for k in d if k.startswith("eval/")})
    with open(prefix + "_eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "rollout_id", "step", "ckpt_iter"] + keys)
        for rid in sorted(ev):
            pre = rid == 0
            step = eval_step(rid, pre)
            w.writerow([group, rid, step, "" if pre else f"iter_{rid:07d}"] + [ev[rid].get(k, "") for k in keys])
    tkeys = sorted({k for d in tr.values() for k in d})
    with open(prefix + "_train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "rollout_id", "step"] + tkeys + ["n_exec", "trace_trajectories"])
        for rid in sorted(tr):
            e = ex.get(rid, {})
            w.writerow([group, rid, rid + 1] + [tr[rid].get(k, "") for k in tkeys]
                       + [e.get("n_exec", ""), e.get("trace_trajectories", "")])
    return {"logs": logs, "eval_points": len(ev), "train_points": len(tr), "trace_points": len(ex)}


def select_checkpoint(eval_csv, iters, key="val"):
    """Frozen rule: max training-time greedy val acc among the saved iterations; ties -> earliest."""
    col = f"eval/{key}"
    vals = {}
    for row in csv.DictReader(open(eval_csv)):
        if row["ckpt_iter"] and row.get(col, "") != "":
            vals[int(row["rollout_id"])] = float(row[col])
    missing = [i for i in iters if i not in vals]
    if missing:
        raise ValueError(f"no training-time {col} for iterations {missing}")
    best = sorted(iters, key=lambda i: (-vals[i], i))[0]
    return {"selected_iter": best, "selected_dir": f"iter_{best:07d}", "step": best + 1,
            "values": {f"iter_{i:07d}": vals[i] for i in iters}}


# ----------------------------------------------------------------------------- cli
def _fmt_ci(ci):
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    for name in ("table", "pair", "report"):
        q = sp.add_parser(name)
        q.add_argument("--root", required=True)
        q.add_argument("--set", default="dev")
        q.add_argument("--subset", choices=["all", "nonempty"], default="all")
        q.add_argument("--metric", default="correct_strict_rescored",
                       choices=["correct_strict_rescored", "correct_rescored", "correct_strict", "correct"],
                       help="*_rescored = serial 10 s re-judging (load-independent); plain = online, training-identical")
        q.add_argument("--B", type=int, default=10000)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--json", default=None)
        q.add_argument("--md", default=None)
        if name == "table":
            q.add_argument("--models", default=None)
        if name == "pair":
            q.add_argument("--a", required=True)
            q.add_argument("--b", required=True)
        if name == "report":
            q.add_argument("--pairs", required=True, help="X:Y,... (effect = Y - X)")
    q = sp.add_parser("curves")
    q.add_argument("--run-dir", required=True)
    q.add_argument("--group", required=True)
    q.add_argument("--out-prefix", required=True)
    q = sp.add_parser("select")
    q.add_argument("--eval-csv", required=True)
    q.add_argument("--iters", default="29,59,89,119,149")
    q.add_argument("--key", default="val")
    q = sp.add_parser("mde")
    q.add_argument("--n", type=int, required=True)
    q.add_argument("--disc", type=float, required=True)
    q.add_argument("--alpha", type=float, default=0.05)
    q.add_argument("--power", type=float, default=0.8)
    a = p.parse_args(argv)

    if a.cmd == "mde":
        print(json.dumps({"n": a.n, "disc": a.disc, "mde": mde_paired(a.n, a.disc, a.alpha, a.power)}))
        return 0
    if a.cmd == "curves":
        print(json.dumps(write_curves(a.run_dir, a.group, a.out_prefix)))
        return 0
    if a.cmd == "select":
        print(json.dumps(select_checkpoint(a.eval_csv, [int(x) for x in a.iters.split(",")], a.key)))
        return 0

    out = {"set": a.set, "subset": a.subset, "metric": a.metric, "B": a.B, "seed": a.seed}
    lines = []
    if a.cmd in ("table", "report"):
        if a.cmd == "table" and a.models:
            models = a.models.split(",")
        elif a.cmd == "report":
            models = sorted({m for pr in a.pairs.split(",") for m in pr.split(":")})
        else:
            models = sorted(d for d in os.listdir(a.root)
                            if os.path.exists(os.path.join(a.root, d, a.set, "trajectories.jsonl")))
        out["models"] = {}
        lines.append(f"| model | n | acc | 95% CI (item) | 95% CI (db cluster) | submit | turns | exec | const |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for m in models:
            s = model_stats(load_records(a.root, m, a.set, a.subset), a.metric, a.B, a.seed)
            out["models"][m] = s
            lines.append(f"| {m} | {s['n']} | {s['acc']:.4f} | {_fmt_ci(s['ci_item'])} | {_fmt_ci(s['ci_cluster'])} | "
                         f"{s['submit_rate']:.3f} | {s['avg_turns']:.2f} | {s['avg_exec']:.2f} | {s['constant_submit_rate']:.3f} |")
    pairs = []
    if a.cmd == "pair":
        pairs = [(a.a, a.b)]
    elif a.cmd == "report":
        pairs = [tuple(x.split(":")) for x in a.pairs.split(",")]
    if pairs:
        out["pairs"] = {}
        lines.append("")
        lines.append("| b - a | diff | 95% CI (item) | 95% CI (cluster) | a only / b only | McNemar p |")
        lines.append("|---|---|---|---|---|---|")
        for x, y in pairs:
            ps = paired_stats(load_records(a.root, x, a.set, a.subset), load_records(a.root, y, a.set, a.subset),
                              a.metric, a.B, a.seed)
            out["pairs"][f"{y}-{x}"] = ps
            lines.append(f"| {y} - {x} | {ps['diff']:+.4f} | {_fmt_ci(ps['ci_item'])} | {_fmt_ci(ps['ci_cluster'])} | "
                         f"{ps['a_only_correct']} / {ps['b_only_correct']} | {ps['mcnemar_p']:.4g} |")
    text = "\n".join(lines)
    print(text)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    if a.md:
        open(a.md, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
