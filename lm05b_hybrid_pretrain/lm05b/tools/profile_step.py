"""Kernel-level time breakdown of one training micro-step (forward + backward) on one GPU, on random tokens.

    python -m lm05b.tools.profile_step --model configs/model/main_hybrid.yaml --micro_bsz 4 [--model_set k=v ...]
Prints the CUDA kernels that take the most time, grouped into GDN / attention / matmul / other, so a slow step can be
traced to its cause before a long run is planned around it.
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

import torch

from ..config import OptimConfig, apply_overrides, load_model_config
from ..model.model import LM
from ..optim.build import CombinedOptimizer
from ..tools.flops import flops_per_token


def bucket(name: str) -> str:
    n = name.lower()
    # attention first: FA2's kernels are named flash_*, which also contains the GDN keyword "fla" (the 2026-12-25
    # profiles counted FA2 under GDN). FlexAttention compiles to Inductor template kernels (triton_tem_*), which
    # are attention unless they are matmul templates (max-autotune).
    if any(k in n for k in ("flex", "attention", "flash", "fmha", "sdpa")) or (n.startswith("triton_tem") and "mm" not in n):
        return "attention"
    if "causal_conv1d" in n:
        return "short conv (fla)"
    if any(k in n for k in ("chunk", "delta", "gated_delta", "fwd_h", "bwd_dh", "wy_", "kda", "solve_tril", "fla", "l2norm")):
        return "gdn (fla)"
    if any(k in n for k in ("gemm", "cutlass", "sm80_xmma", "ampere", "cublas", "matmul", "mm_")):
        return "matmul"
    if "triton" in n:
        return "triton (inductor fused)"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_set", nargs="*", default=[])
    ap.add_argument("--micro_bsz", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=4096)
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--doc_len", type=int, default=1500, help="mean document length (separator every ~N tokens)")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    dev = torch.device("cuda")
    cfg = apply_overrides(load_model_config(args.model), args.model_set)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    torch.manual_seed(0)
    model = LM(cfg).to(dev)
    opt = CombinedOptimizer(model, OptimConfig(), dev)
    if not args.no_compile:
        model.compile_blocks()
    g = torch.Generator().manual_seed(0)

    def batch():
        x = torch.randint(1, cfg.vocab_size, (args.micro_bsz, args.seq_len + 1), generator=g)
        if args.doc_len > 0:
            x[torch.rand(x.shape, generator=g) < 1 / args.doc_len] = max(cfg.sep_token_id, 0)
        return x[:, :-1].to(dev), x[:, 1:].to(dev)

    def micro():
        x, y = batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, y)
        (out["ce_sum"] / out["n_tokens"]).backward()

    for _ in range(4):
        micro()
    opt.step(); opt.zero_grad()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        micro()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 3
    tok = args.micro_bsz * args.seq_len
    fpt = flops_per_token(cfg, args.seq_len)["total"]
    print(f"[profile] {cfg.name}: {dt*1000:.0f} ms per micro-step of {tok} tokens, {tok/dt/1e3:.1f}k tok/s, "
          f"MFU {tok/dt*fpt/312e12:.1%}, peak mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
    t1 = time.time(); opt.step(); opt.zero_grad(); torch.cuda.synchronize()
    print(f"[profile] optimizer step {1000*(time.time()-t1):.0f} ms")

    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        micro()
        torch.cuda.synchronize()
    groups, rows = defaultdict(float), []
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None)
        if t is None:
            t = getattr(e, "cuda_time_total", 0)
        if t <= 0 or e.key.startswith("ProfilerStep"):
            continue
        groups[bucket(e.key)] += t
        rows.append((t, e.count, e.key))
    total = sum(groups.values())
    print(f"[profile] GPU kernel time {total/1e3:.0f} ms in one micro-step")
    for k, v in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {k:26s} {v/1e3:8.1f} ms  {100*v/total:5.1f}%")
    print("[profile] top kernels:")
    for t, n, k in sorted(rows, reverse=True)[:args.top]:
        print(f"  {t/1e3:8.1f} ms  x{n:<5d} {k[:110]}")


if __name__ == "__main__":
    main()
