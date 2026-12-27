"""Throughput / memory benchmark on random tokens (no dataset needed). Run on the target GPU before planning budgets.

    python -m lm05b.tools.bench --model configs/model/main_hybrid.yaml --micro_bsz 8 --seq_len 4096 --steps 20
    python -m torch.distributed.run --standalone --nproc_per_node=8 -m lm05b.tools.bench --model ... (measures DDP scaling)
Random tokens include a separator every ~1500 tokens so document masking and varlen kernels are exercised.
"""
from __future__ import annotations

import argparse
import contextlib
import time

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from ..config import OptimConfig, apply_overrides, load_model_config
from ..model.model import LM
from ..optim.build import CombinedOptimizer
from ..tools.flops import flops_per_token
from ..train_utils import print0, setup_distributed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_set", nargs="*", default=[])
    ap.add_argument("--micro_bsz", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=4096)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--act_ckpt", action="store_true")
    ap.add_argument("--peak_tflops", type=float, default=312.0)
    args = ap.parse_args()
    rank, world, local, device = setup_distributed()
    cfg = apply_overrides(load_model_config(args.model), args.model_set)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    torch.manual_seed(0)
    model = LM(cfg).to(device)
    opt = CombinedOptimizer(model, OptimConfig(), device)
    if not args.no_compile and device.type == "cuda":
        model.compile_blocks()
    model.activation_checkpointing = args.act_ckpt
    dm = DDP(model, device_ids=[local], gradient_as_bucket_view=True) if world > 1 else model
    fpt = flops_per_token(cfg, args.seq_len)["total"]
    g = torch.Generator().manual_seed(rank)

    def batch():
        x = torch.randint(1, cfg.vocab_size, (args.micro_bsz, args.seq_len + 1), generator=g)
        x[torch.rand(x.shape, generator=g) < 1 / 1500] = max(cfg.sep_token_id, 0)
        return x[:, :-1].to(device), x[:, 1:].to(device)

    times = []
    for step in range(args.warmup + args.steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for i in range(args.accum):
            x, y = batch()
            # like train.py: gradients are all-reduced once per optimizer step, not once per micro-batch
            ctx = dm.no_sync() if (world > 1 and i < args.accum - 1) else contextlib.nullcontext()
            with ctx, torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = dm(x, y)
                (out["ce_sum"] / out["n_tokens"]).backward()
        opt.step()
        opt.zero_grad()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if step >= args.warmup:
            times.append(time.time() - t0)
    dt = sum(times) / len(times)
    tok = args.micro_bsz * args.seq_len * args.accum
    tps = tok / dt
    mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print0(f"[bench] {cfg.name}: {dt * 1000:.0f} ms/step, {tps / 1e3:.1f}k tok/s/GPU, "
           f"MFU {tps * fpt / (args.peak_tflops * 1e12):.1%}, peak mem {mem:.1f} GB (world={world})")


if __name__ == "__main__":
    main()
