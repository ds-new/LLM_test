"""Pre-training entry point (single node, 1..8 GPUs, DDP).

    python -m torch.distributed.run --standalone --nproc_per_node=8 -m lm05b.train \
        --model configs/model/main_hybrid.yaml --train configs/train/main_stage1.yaml --data configs/data/stage1_mix.yaml

Resumes automatically from the newest complete checkpoint in <out_dir>/<run_name>/ckpt. To branch a cooldown from a
stable-phase checkpoint, set `init_from` in the train config (see configs/train/main_anneal.yaml).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import apply_overrides, load_data_config, load_model_config, load_train_config, to_dict
from .data.loader import MixtureLoader, token_byte_lengths
from .model.model import LM
from .optim.build import CombinedOptimizer, ZClip, clip_grads, lr_scale, muon_momentum
from .tools.flops import flops_per_token, param_breakdown
from .train_utils import (Logger, all_reduce_sum, barrier, evaluate_bpb, is_main, list_checkpoints, print0,
                          resumable, save_checkpoint, setup_distributed)

_STOP = {"flag": False}


def _on_signal(signum, frame):
    _STOP["flag"] = True
    print(f"[train] received signal {signum}: will checkpoint and exit after this step", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="train-config overrides, e.g. optim.lr=3e-3 max_steps=200")
    ap.add_argument("--model_set", nargs="*", default=[], help="model-config overrides, e.g. layer_pattern=A d_ff=3584")
    args = ap.parse_args(argv)

    mcfg = apply_overrides(load_model_config(args.model), args.model_set)
    tcfg = apply_overrides(load_train_config(args.train), args.set)
    dcfg = load_data_config(args.data)
    rank, world, local, device = setup_distributed()
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ------------------------------------------------------------ batch geometry
    tok_micro = tcfg.micro_batch_size * tcfg.seq_len
    if tcfg.global_batch_tokens % (tok_micro * world):
        raise SystemExit(f"global_batch_tokens {tcfg.global_batch_tokens} not divisible by micro*seq*world {tok_micro * world}")
    accum = tcfg.global_batch_tokens // (tok_micro * world)
    mcfg.max_seq_len = max(mcfg.max_seq_len, tcfg.seq_len)
    run_dir = os.path.join(tcfg.out_dir, tcfg.run_name)

    # ------------------------------------------------------------ model / optimizer / data
    torch.manual_seed(tcfg.seed)
    model = LM(mcfg).to(device)
    optim = CombinedOptimizer(model, tcfg.optim, device)
    zclip = ZClip(tcfg.optim.zclip_alpha, tcfg.optim.zclip_z, tcfg.optim.zclip_warmup, tcfg.optim.grad_clip,
                  tcfg.optim.zclip)
    loader = MixtureLoader([(s.name, s.path, s.weight) for s in dcfg.sources], tcfg.seq_len,
                           tcfg.micro_batch_size, accum, rank, world, tcfg.seed)
    meta0 = loader.sources[0].meta
    if meta0["sep_token_id"] != mcfg.sep_token_id or meta0["vocab_size"] > mcfg.vocab_size:
        raise SystemExit(f"data/tokenizer mismatch: data sep={meta0['sep_token_id']} vocab={meta0['vocab_size']}"
                         f" vs model sep={mcfg.sep_token_id} vocab={mcfg.vocab_size}")

    # ------------------------------------------------------------ resume or branch
    start_step, tokens_seen, data_skip_done = 0, 0, False
    all_ckpts = list_checkpoints(run_dir)
    ckpts = [p for p in all_ckpts if resumable(p)]  # weights-only checkpoints (ckpt_keep_optim) are skipped
    if all_ckpts and not ckpts:
        raise SystemExit(f"[train] {run_dir} has checkpoints but none with optim.pt; resuming needs a full one")
    src = ckpts[-1] if ckpts else tcfg.init_from
    branching = not ckpts and tcfg.init_from is not None
    if src:
        with open(os.path.join(src, "meta.json")) as f:
            meta = json.load(f)
        model.load_state_dict(torch.load(os.path.join(src, "model.pt"), map_location=device, weights_only=True))
        if not (branching and tcfg.reset_optimizer):
            optim.load_state_dict(torch.load(os.path.join(src, "optim.pt"), map_location=device, weights_only=False))
            zclip.load_state_dict(meta["zclip"])
        loader.load_state_dict(meta["loader"])
        start_step, tokens_seen = int(meta["step"]), int(meta.get("tokens_seen", 0))
        data_skip_done = bool(meta.get("data_skip_done", False)) and not branching
        if tcfg.data_skip_steps > 0 and not data_skip_done:  # applied once, even across auto-retries
            for _ in range(tcfg.data_skip_steps):
                loader.next()
            data_skip_done = True
            print0(f"[train] skipped {tcfg.data_skip_steps} steps of data after the checkpoint (rollback recipe)")
        print0(f"[train] {'branched from' if branching else 'resumed from'} {src} at step {start_step}")
    stage_start = int(json.load(open(os.path.join(ckpts[-1], "meta.json"))).get("stage_start", start_step)) \
        if ckpts else start_step
    stage_steps = tcfg.max_steps if tcfg.max_steps else math.ceil(tcfg.train_tokens / tcfg.global_batch_tokens)
    total_steps = stage_start + stage_steps
    sched = tcfg.schedule
    if sched.decay_steps < 0:
        sched.decay_steps, sched.decay_start = stage_steps, stage_start
    elif sched.decay_steps == 0 and sched.decay_fraction > 0:
        sched.decay_steps = max(1, round(sched.decay_fraction * stage_steps))
    if sched.decay_steps > 0 and sched.decay_start is None:
        sched.decay_start = total_steps - sched.decay_steps

    if tcfg.compile and device.type == "cuda":
        model.compile_blocks()
    model.activation_checkpointing = tcfg.activation_checkpointing
    dmodel = DDP(model, device_ids=[local], gradient_as_bucket_view=True) if world > 1 else model
    params = [p for p in model.parameters() if p.requires_grad]

    pb = param_breakdown(mcfg)
    fpt = flops_per_token(mcfg, tcfg.seq_len)["total"]
    cfg_dump = {"model": to_dict(mcfg), "train": to_dict(tcfg), "data": to_dict(dcfg), "world": world,
                "grad_accum": accum, "params": pb, "flops_per_token": fpt}
    logger = Logger(run_dir, tcfg.wandb_project, tcfg.run_name, cfg_dump, tcfg.wandb_mode, tcfg.wandb_entity)
    if is_main():
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(cfg_dump, f, indent=2)
    print0(f"[train] params total={pb['total'] / 1e6:.1f}M non-emb={pb['non_embedding'] / 1e6:.1f}M | "
           f"muon={optim.n_muon / 1e6:.1f}M adamw={optim.n_adam / 1e6:.1f}M | world={world} accum={accum} "
           f"steps {start_step}->{total_steps} | {fpt / 1e9:.2f} GFLOPs/token")
    token_bytes = token_byte_lengths(dcfg.tokenizer, mcfg.vocab_size)
    val_domains = [(v.name, v.path) for v in dcfg.val]
    amp = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and tcfg.dtype == "bfloat16")

    # ------------------------------------------------------------ loop
    skipped_in_row, t_last, steps_since_log = 0, time.time(), 0
    run_stats = torch.zeros(3, device=device)  # ce_sum, lse_sum, tokens since last log
    step = start_step
    while step < total_steps:
        scale = lr_scale(step, total_steps, sched)
        optim.set_lr(scale)
        mom = muon_momentum(step, tcfg.optim)
        optim.set_muon_momentum(mom)
        batch = loader.next()
        n_valid = torch.tensor(float(sum(int((y >= 0).sum()) for y in batch.targets)), device=device)
        all_reduce_sum(n_valid)
        mult = world / n_valid.clamp_min(1.0)
        for i in range(accum):
            x = batch.inputs[i].to(device, non_blocking=True)
            y = batch.targets[i].to(device, non_blocking=True)
            ctx = dmodel.no_sync() if (world > 1 and i < accum - 1) else contextlib.nullcontext()
            with ctx:
                with amp:
                    out = dmodel(x, y, z_loss=tcfg.z_loss)
                    loss = (out["ce_sum"] + tcfg.z_loss * out["z_sum"]) * mult
                loss.backward()
            run_stats[0] += out["ce_sum"].detach()
            run_stats[1] += out["lse_sum"].detach()
            run_stats[2] += out["n_tokens"].detach()
        gnorm, thr = clip_grads(params, zclip)
        log_now = (step + 1) % tcfg.log_interval == 0 or step == start_step
        if math.isfinite(gnorm):
            optim.muon.collect_stats = log_now
            optim.step()
            skipped_in_row = 0
        else:
            skipped_in_row += 1
            print0(f"[train] step {step}: non-finite grad norm, update skipped ({skipped_in_row} in a row)")
            if skipped_in_row >= 20:
                raise RuntimeError("20 consecutive non-finite steps: unrecoverable")
        optim.zero_grad()
        step += 1
        steps_since_log += 1
        tokens_seen += tcfg.global_batch_tokens

        if log_now:
            all_reduce_sum(run_stats)
            dt = time.time() - t_last
            tps = tcfg.global_batch_tokens * steps_since_log / max(dt, 1e-9)
            m = {"train/loss": (run_stats[0] / run_stats[2]).item(), "train/logz": (run_stats[1] / run_stats[2]).item(),
                 "train/grad_norm": gnorm, "train/clip_threshold": thr, "lr/scale": scale,
                 "lr/base": tcfg.optim.lr * scale, "optim/muon_momentum": mom, "tokens_seen": tokens_seen,
                 "perf/tokens_per_sec": tps, "perf/mfu": tps / world * fpt / (tcfg.peak_tflops * 1e12)}
            for label, s in optim.muon.stats.items():
                m[f"update_ratio/{label}"] = math.sqrt(float(s[0]) / max(float(s[1]), 1e-12))
            if device.type == "cuda":
                m["perf/max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            logger.log(m, step)
            print0(f"step {step}/{total_steps} loss {m['train/loss']:.4f} gnorm {gnorm:.3f} lr {scale:.3f} "
                   f"{tps / 1e3:.1f}k tok/s mfu {m['perf/mfu']:.1%}")
            run_stats.zero_()
            t_last, steps_since_log = time.time(), 0

        if val_domains and (step % tcfg.eval_interval == 0 or step == total_steps):
            ev = evaluate_bpb(model, val_domains, tcfg.seq_len, tcfg.eval_tokens_per_domain,
                              tcfg.micro_batch_size, token_bytes, device, rank, world)
            logger.log(ev, step)
            print0("[eval] " + " ".join(f"{k.split('/')[1]}={v:.4f}" for k, v in ev.items() if k.endswith("bpb")))
            t_last, steps_since_log = time.time(), 0
        if tcfg.diag_interval and step % tcfg.diag_interval == 0 and is_main():
            with amp:  # same precision as training: the FlashAttention-2 kernels take only bf16 / fp16
                d = model.run_diagnostics(batch.inputs[0][:1, :1024].to(device))
            logger.log(d, step)
            t_last, steps_since_log = time.time(), 0
        stop = _STOP["flag"]
        if world > 1:
            flag = torch.tensor([1.0 if stop else 0.0], device=device)
            all_reduce_sum(flag)
            stop = flag.item() > 0
        if step % tcfg.ckpt_interval == 0 or step == total_steps or stop:
            save_checkpoint(run_dir, step, model, optim, loader, zclip,
                            {"tokens_seen": tokens_seen, "stage_start": stage_start, "total_steps": total_steps,
                             "data_skip_done": data_skip_done},
                            tcfg.keep_last_ckpts, tcfg.keep_every_ckpt, tcfg.ckpt_keep_optim)
            barrier()
            t_last, steps_since_log = time.time(), 0
        if stop:
            break

    loader.close()
    logger.finish()
    if dist.is_initialized():
        dist.destroy_process_group()
    print0("[train] finished" if step >= total_steps else "[train] stopped early (checkpoint saved)")
    return 0 if step >= total_steps else 3


if __name__ == "__main__":
    sys.exit(main())
