"""Validate a smoke run written by scripts/smoke_test.sh (exit 0 = every check passed).

Checks: the training loss is finite at every logged step and the run reached --steps; validation BPB is finite
at every --every steps; diagnostics were recorded at every --every steps (on 2026-12-25 the diagnostics crashed
every run at its first diagnostic step, which a CPU test could not show); the last checkpoint is complete and
resumable; peak memory stays under --max_mem_gb. Throughput after warm-up is reported, and checked when
--min_tokps is given.

    python -m lm05b.tools.check_smoke --run_dir /root/autodl-tmp/runs/smoke_main_hybrid_x --steps 60 --every 20
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

from ..train_utils import list_checkpoints, resumable


def check(run_dir: str, steps: int, every: int, max_mem_gb: float | None = None,
          min_tokps: float | None = None, warmup_steps: int = 10) -> tuple[bool, dict]:
    problems, info = [], {"run_dir": run_dir}
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        return False, {**info, "problems": ["no metrics.jsonl"]}
    recs = [json.loads(line) for line in open(path) if line.strip()]
    train = [r for r in recs if "train/loss" in r]
    evals = {r["step"]: r for r in recs if "val/mean_bpb" in r}
    diags = {r["step"] for r in recs if any(k.startswith("diag/") for k in r)}
    if not train:
        problems.append("no training records")
    bad = [r["step"] for r in train if not math.isfinite(r["train/loss"])]
    if bad:
        problems.append(f"non-finite training loss at steps {bad[:5]}")
    last = max((r["step"] for r in train), default=0)
    if last < steps:
        problems.append(f"last logged step {last} < {steps}")
    want = list(range(every, steps + 1, every))
    miss_e = [s for s in want if s not in evals]
    miss_d = [s for s in want if s not in diags]
    if miss_e:
        problems.append(f"no validation record at steps {miss_e}")
    bad_e = [s for s, r in evals.items() if not math.isfinite(r["val/mean_bpb"])]
    if bad_e:
        problems.append(f"non-finite validation BPB at steps {bad_e}")
    if miss_d:
        problems.append(f"no diagnostics record at steps {miss_d}")
    ckpts = list_checkpoints(run_dir)
    final = os.path.join(run_dir, "ckpt", f"step_{steps:08d}")
    if final not in ckpts:
        problems.append(f"no complete checkpoint {os.path.basename(final)}")
    elif not resumable(final):
        problems.append(f"{os.path.basename(final)} has no optim.pt")
    mem = [r["perf/max_mem_gb"] for r in train if "perf/max_mem_gb" in r]
    info["max_mem_gb"] = max(mem) if mem else None
    if max_mem_gb is not None and mem and max(mem) >= max_mem_gb:
        problems.append(f"peak memory {max(mem):.1f} GB >= {max_mem_gb:g} GB")
    tps = [r["perf/tokens_per_sec"] for r in train if r["step"] > warmup_steps and "perf/tokens_per_sec" in r]
    info["median_tokens_per_sec"] = statistics.median(tps) if tps else None
    if min_tokps is not None and tps and statistics.median(tps) < min_tokps:
        problems.append(f"median throughput {statistics.median(tps):.0f} tok/s < {min_tokps:.0f}")
    info["final_val_mean_bpb"] = evals[max(evals)]["val/mean_bpb"] if evals else None
    info["last_step"] = last
    info["problems"] = problems
    return not problems, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--every", type=int, required=True)
    ap.add_argument("--max_mem_gb", type=float, default=None)
    ap.add_argument("--min_tokps", type=float, default=None, help="minimum median tokens/s (all GPUs) after warm-up")
    args = ap.parse_args(argv)
    ok, info = check(args.run_dir, args.steps, args.every, args.max_mem_gb, args.min_tokps)
    print("[smoke] " + json.dumps(info))
    print("[smoke] PASSED" if ok else "[smoke] FAILED: " + "; ".join(info["problems"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
