"""Compare ablation runs on validation BPB averaged over their last k evaluations.

Single final evaluations are noisy at small scale; averaging the last few checkpoints' scores makes ranking
decisions more reliable (Heineman et al. 2025, "Signal and Noise"). BPB is used rather than accuracy for the same
reason. Reads <runs>/<name>/metrics.jsonl as written by lm05b.train.

    python -m lm05b.tools.summarize_runs --runs /root/autodl-tmp/runs --prefix tiny_ --last 3 --baseline tiny_a0_base_s1
"""
from __future__ import annotations

import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/root/autodl-tmp/runs")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--last", type=int, default=3, help="average this many of the final evaluations")
    ap.add_argument("--baseline", default=None, help="run name to report deltas against")
    args = ap.parse_args()
    dirs = sorted(glob.glob(os.path.join(args.runs, args.prefix + "*")))
    rows = summarize(dirs, args.last)
    if not rows:
        raise SystemExit(f"no runs with evaluations under {args.runs}/{args.prefix}*")
    domains = [k for k in rows[0] if k.startswith("val/") and k != "val/mean_bpb"]
    base = next((r for r in rows if r["run"] == args.baseline), None)
    head = ["run", "step", "mean_bpb"] + [k.split("/")[1] for k in domains] + (["delta"] if base else [])
    print("\t".join(head))
    for r in rows:
        cells = [r["run"], str(r["step"]), f"{r['val/mean_bpb']:.4f}"] + [f"{r.get(k, float('nan')):.4f}" for k in domains]
        if base:
            cells.append(f"{r['val/mean_bpb'] - base['val/mean_bpb']:+.4f}")
        print("\t".join(cells))


if __name__ == "__main__":
    main()
