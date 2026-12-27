"""Compare ablation runs on validation BPB, and apply the G1 rule against two seeds of the base run.

G1 rule (agents/AGENTS.md): a change counts only if its final mean validation BPB differs from the mean of the
two base seeds by more than max(k x |seed1 - seed2|, floor), both measured at the same final step. Per-domain
deltas are reported as supporting evidence; a single domain at a single evaluation is not decisive (on
2026-12-25 the two base seeds differed by 0.0485 BPB on math at step 1000 and by 0.0058 at step 1500).
--last k averages each run's last k evaluations instead of taking the final one, which lowers evaluation noise;
keep it at 1 when runs differ in their decay schedule (a11_d2z), since the last evaluations fall inside the decay.

    python -m lm05b.tools.summarize_runs --runs /root/autodl-tmp/runs --prefix tiny_ \
        --seeds tiny_a0_base_s1,tiny_a0_base_s2 --k 3 --floor 0.003 --csv g1.csv --md g1.md
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os


def load_evals(path: str) -> list[dict]:
    evals = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if "val/mean_bpb" in rec:
                evals.append(rec)
    evals.sort(key=lambda r: r["step"])
    dedup: dict[int, dict] = {}
    for r in evals:  # a resumed run can log the same step twice; keep the last
        dedup[r["step"]] = r
    return [dedup[s] for s in sorted(dedup)]


def summarize(run_dirs: list[str], last: int) -> list[dict]:
    rows = []
    for d in run_dirs:
        p = os.path.join(d, "metrics.jsonl")
        if not os.path.exists(p):
            continue
        ev = load_evals(p)
        if not ev:
            continue
        tail = ev[-last:]
        keys = sorted({k for r in tail for k in r if k.startswith("val/") and k.endswith("bpb")})
        row = {"run": os.path.basename(d.rstrip("/")), "step": tail[-1]["step"], "n": len(tail)}
        for k in keys:
            vals = [r[k] for r in tail if k in r]
            row[k] = sum(vals) / len(vals)
        rows.append(row)
    return sorted(rows, key=lambda r: r.get("val/mean_bpb", float("inf")))


def apply_g1(rows: list[dict], seeds: list[str], k: float, floor: float) -> dict:
    """Adds delta / domain deltas / verdict to every row; returns the reference, seed gap and threshold."""
    base = [r for r in rows if r["run"] in seeds]
    if len(base) != len(seeds) or len(base) < 2:
        raise SystemExit(f"seed runs {seeds} not all found among {[r['run'] for r in rows]}")
    steps = {r["step"] for r in base}
    if len(steps) != 1:
        raise SystemExit(f"seed runs end at different steps {sorted(steps)}; compare finished runs")
    domains = [key for key in base[0] if key.startswith("val/") and key.endswith("/bpb")]
    ref = {key: sum(r[key] for r in base) / len(base) for key in ["val/mean_bpb"] + domains}
    vals = [r["val/mean_bpb"] for r in base]
    gap = max(vals) - min(vals)
    thr = max(k * gap, floor)
    for r in rows:
        r["delta"] = r["val/mean_bpb"] - ref["val/mean_bpb"]
        for key in domains:
            if key in r:
                r["d_" + key.split("/")[1]] = r[key] - ref[key]
        if r["run"] in seeds:
            r["verdict"] = "seed"
        elif r["step"] != base[0]["step"]:
            r["verdict"] = f"unfinished (step {r['step']})"
        elif r["delta"] < -thr:
            r["verdict"] = "better"
        elif r["delta"] > thr:
            r["verdict"] = "worse"
        else:
            r["verdict"] = "no clear difference"
    return {"reference_mean_bpb": ref["val/mean_bpb"], "seed_gap": gap, "threshold": thr, "k": k, "floor": floor,
            "step": base[0]["step"]}


def _fmt(v):
    return f"{v:+.4f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/root/autodl-tmp/runs")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--last", type=int, default=1, help="average this many of the final evaluations (1 = final)")
    ap.add_argument("--baseline", default=None, help="run name to report deltas against (without --seeds)")
    ap.add_argument("--seeds", default=None, help="comma-separated base-run seeds: applies the G1 rule")
    ap.add_argument("--k", type=float, default=3.0, help="threshold = max(k x seed gap, floor)")
    ap.add_argument("--floor", type=float, default=0.003, help="smallest threshold in BPB")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    dirs = sorted(glob.glob(os.path.join(args.runs, args.prefix + "*")))
    rows = summarize(dirs, args.last)
    if not rows:
        raise SystemExit(f"no runs with evaluations under {args.runs}/{args.prefix}*")
    domains = [k for k in rows[0] if k.startswith("val/") and k != "val/mean_bpb"]
    rule = None
    if args.seeds:
        rule = apply_g1(rows, [s.strip() for s in args.seeds.split(",") if s.strip()], args.k, args.floor)
        print(f"# G1: reference {rule['reference_mean_bpb']:.4f} (mean of the seeds at step {rule['step']}), "
              f"seed gap {rule['seed_gap']:.4f}, threshold {rule['threshold']:.4f}")
    base = next((r for r in rows if r["run"] == args.baseline), None) if not args.seeds else None
    head = ["run", "step", "mean_bpb"] + [k.split("/")[1] for k in domains]
    if rule:
        head += ["delta"] + ["d_" + k.split("/")[1] for k in domains] + ["verdict"]
    elif base:
        head += ["delta"]
    table = []
    for r in rows:
        cells = [r["run"], str(r["step"]), f"{r['val/mean_bpb']:.4f}"] + [f"{r.get(k, float('nan')):.4f}" for k in domains]
        if rule:
            cells += [_fmt(r["delta"])] + [_fmt(r.get("d_" + k.split("/")[1], float("nan"))) for k in domains] + [r["verdict"]]
        elif base:
            cells.append(f"{r['val/mean_bpb'] - base['val/mean_bpb']:+.4f}")
        table.append(cells)
    print("\t".join(head))
    for cells in table:
        print("\t".join(cells))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(table)
    if args.md:
        with open(args.md, "w") as f:
            if rule:
                f.write(f"G1 reference {rule['reference_mean_bpb']:.4f} BPB (mean of the seeds at step {rule['step']}), "
                        f"seed gap {rule['seed_gap']:.4f}, threshold {rule['threshold']:.4f}\n\n")
            f.write("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n")
            for cells in table:
                f.write("| " + " | ".join(cells) + " |\n")


if __name__ == "__main__":
    main()
