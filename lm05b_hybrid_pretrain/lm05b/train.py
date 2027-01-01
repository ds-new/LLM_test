"""Pre-training entry point (single node, 1..8 GPUs, DDP).

    python -m torch.distributed.run --standalone --nproc_per_node=8 -m lm05b.train \
        --model configs/model/main_hybrid.yaml --train configs/train/main_stage1.yaml --data configs/data/stage1_mix.yaml

Resumes automatically from the newest complete checkpoint in <out_dir>/<run_name>/ckpt. To branch a cooldown from a
stable-phase checkpoint, set `init_from` in the train config (see configs/train/main_anneal.yaml). A resume or branch
that would change the model config or the z-loss the source checkpoint was trained with stops at start-up unless
`allow_config_change=true` (see config_changes).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import signal
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import apply_overrides, load_data_config, load_model_config, load_train_config, to_dict
from .data.loader import MixtureLoader, TokenSource, token_byte_lengths
from .model.model import LM
from .optim.build import CombinedOptimizer, ZClip, clip_grads, lr_scale, muon_momentum
from .tools.flops import flops_per_token, param_breakdown
from .train_utils import (Logger, all_reduce_sum, barrier, evaluate_bpb, is_main, list_checkpoints, print0,
                          resumable, save_checkpoint, setup_distributed)

_STOP = {"flag": False}

# Model fields that change how the model is computed or initialised, not what a trained checkpoint computes.
_EXEC_ONLY = {"name", "max_seq_len", "attn_backend", "gdn_backend", "ce_chunk_tokens", "fused_ce", "init_std",
              "out_proj_init"}
_GDN_PARAM = re.compile(r"blocks\.(\d+)\.(?:.*\.)?(A_log|dt_bias)$")


def _write_status(outcome: str) -> None:
    """Tell scripts/run_train.sh how this attempt ended (finished / stopped / config_refused). torchrun reports every
    worker failure as exit status 1 (worker exit 3 or 4 included, torch 2.8), so the launcher cannot read it from the
    exit status. Rank 0 writes the file named by $LM05B_STATUS_FILE, which run_train.sh sets per attempt."""
    path = os.environ.get("LM05B_STATUS_FILE")
    if path and is_main():
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(outcome + "\n")
        os.replace(tmp, path)


def _same(a, b) -> bool:
    nums = (int, float)
    if isinstance(a, nums) and isinstance(b, nums) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=0.0)
    return a == b


def config_changes(meta: dict, src: str, mcfg, tcfg) -> list[str]:
    """What a resume or branch from `src` would change relative to what that checkpoint was trained with: model-config
    fields (except _EXEC_ONLY) and the z-loss weight. A field missing from an older checkpoint counts as its default.
    The GDN decay cap and floor and the z-loss leave the weights' shapes alone, so the strict state_dict load cannot
    notice them (red-team review 2026-12-27: the anneal's launch command would have dropped the decay patch)."""
    changes = []
    defaults = to_dict(type(mcfg)())
    old, new = meta.get("model_config") or {}, to_dict(mcfg)
    for k in sorted((set(old) | set(new)) - _EXEC_ONLY):
        a, b = old.get(k, defaults.get(k)), new.get(k, defaults.get(k))
        if k == "layer_pattern" and isinstance(a, str) and isinstance(b, str):
            a, b = a.strip().upper(), b.strip().upper()  # read case-insensitively by ModelConfig.layer_kinds
        if not _same(a, b):
            changes.append(f"model.{k}: {a!r} -> {b!r}")
    src_z, where = z_loss_source(meta, src)
    if src_z is None:
        changes.append(f"train.z_loss: unknown for the source (no train_config in its meta.json and no config.json "
                       f"in its run directory) -> {tcfg.z_loss!r}")
    elif not _same(src_z, float(tcfg.z_loss)):
        changes.append(f"train.z_loss: {src_z!r} -> {tcfg.z_loss!r} (source: {where})")
    return changes


def z_loss_source(meta: dict, src: str):
    """The z-loss weight the source checkpoint was trained with, and where that value came from: the checkpoint's own
    meta (saved since v3), else its run's config.json. config.json holds the run's LATEST launch, so for a checkpoint
    saved by an earlier launch it can be wrong (step_00007671 and earlier were trained with 0.0, while config.json says
    1e-4 since the 12-27 08:05 restart). Returns (None, None) when neither exists."""
    if meta.get("train_config") is not None:
        return float(meta["train_config"].get("z_loss", 0.0)), "checkpoint meta"
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(src))), "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            return float((json.load(f).get("train") or {}).get("z_loss", 0.0)), cfg_path + " (latest launch)"
    return None, None


@torch.no_grad()
def gdn_decay_stats(model, cap: float = 0.0) -> dict:
    """Raw GDN decay parameters, before any cap: exp(A_log) and softplus(dt_bias) (mean over channels with channel
    decay) for every head of the first GDN layer, and the largest exp(A_log) of every GDN layer. gdn_a_max and
    gdn_g_floor bound what the forward uses, so a runaway they mask still shows here (red-team review 2026-12-27).
    With a cap, a head above it gets no gradient on A_log and stays put (layer 0 head 0 at ~634 > 620), so
    gdn/A_max_below_cap and gdn/n_heads_at_cap are the ones to watch for a new runaway."""
    a_log, dt = {}, {}
    for name, p in model.named_parameters():
        m = _GDN_PARAM.search(name)
        if m:
            (a_log if m.group(2) == "A_log" else dt)[int(m.group(1))] = p.detach().float()
    if not a_log:
        return {}
    layers = sorted(a_log)
    first = layers[0]
    a0 = a_log[first].exp().flatten()
    sp0 = F.softplus(dt[first]).reshape(a0.numel(), -1).mean(1)
    vals = torch.cat([a0, sp0, torch.stack([a_log[i].exp().max() for i in layers])]).tolist()
    n = a0.numel()
    out = {f"gdn_l{first}/A_h{h}": vals[h] for h in range(n)}
    out.update({f"gdn_l{first}/dt_softplus_h{h}": vals[n + h] for h in range(n)})
    out.update({f"gdn_A_max/l{i}": vals[2 * n + j] for j, i in enumerate(layers)})
    if cap > 0:
        all_a = torch.cat([a_log[i].exp().flatten() for i in layers])
        below = all_a[all_a < cap]
        out["gdn/n_heads_at_cap"] = float((all_a >= cap).sum().item())
        out["gdn/A_max_below_cap"] = float(below.max().item()) if below.numel() else float("nan")
    return out


def _gdn_summary(gs: dict, cap: float = 0.0) -> str:
    a = [v for k, v in gs.items() if "/A_h" in k]
    sp = [v for k, v in gs.items() if "/dt_softplus_h" in k]
    lmax = [v for k, v in gs.items() if k.startswith("gdn_A_max/")]
    h = max(range(len(sp)), key=sp.__getitem__)
    text = (f"first GDN layer A per head: {' '.join(f'{x:.1f}' for x in a)} | max softplus(dt_bias) {sp[h]:.3f} "
            f"(head {h}) | largest A in the other GDN layers {max(lmax[1:], default=float('nan')):.1f}")
    if cap > 0:
        text += (f" | heads at or above the cap {cap:g}: {gs['gdn/n_heads_at_cap']:.0f}, largest A below it "
                 f"{gs['gdn/A_max_below_cap']:.1f}")
    return text


@torch.no_grad()
def decay_qk_gains(params, amount: float) -> None:
    """v3.1: decoupled weight decay w <- (1 - amount) * w on the zero-centred attention QK-norm gains (gain = 1 + w),
    i.e. toward gain 1, applied after the optimizer step; amount = lr_t * optim.qk_gain_wd (the norm group's LR). Off
    unless optim.qk_gain_wd > 0: decision item 8 (12-28) allows it only from the anneal start and only if an attention
    layer meets the adoption line. A manual decay keeps the optimizer's param groups (and so its checkpoints) as they are."""
    for p in params:
        p.mul_(1.0 - amount)


def layer0_probe(val_domains, seq_len: int):
    """v3.1: fixed probe for the layer-0 gate statistics: the first min(1024, seq_len) tokens of the first validation
    window of every domain (the windows the agents' check scripts read), so the shares compare from one diag to the next."""
    rows = []
    for _, path in val_domains:
        w = TokenSource("probe", path, seq_len, split="val").window(0)
        rows.append(torch.as_tensor(w[:min(1024, seq_len)], dtype=torch.long))
    return torch.stack(rows) if rows else None


def layer0_gate_stats(model, probe: torch.Tensor) -> dict:
    """v3.1: per head of GDN layer 0, the share of probe positions whose log-decay g sits at the -gdn_g_floor floor
    (l0gate/L00_G/floor_share_h<k>) and with g < -5 (l0gate/L00_G/below5_share_h<k>), from an eager diagnostics pass."""
    d = model.run_diagnostics(probe)
    return {k.replace("diag/", "l0gate/", 1): v for k, v in d.items() if "_share_h" in k}


def _on_signal(signum, frame):
    _STOP["flag"] = True
    print(f"[train] received signal {signum}: will checkpoint and exit after this step", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--data", required=True)
    # action="extend": a repeated --set adds to the earlier ones (with the default "store" the last --set silently
    # replaced the others, e.g. `--set z_loss=1e-4 --set allow_config_change=true` lost the z-loss; red team 12-27)
    ap.add_argument("--set", nargs="*", action="extend", default=[],
                    help="train-config overrides, e.g. optim.lr=3e-3 max_steps=200")
    ap.add_argument("--model_set", nargs="*", action="extend", default=[],
                    help="model-config overrides, e.g. layer_pattern=A d_ff=3584")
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
        changes = config_changes(meta, src, mcfg, tcfg)
        if changes:
            msg = f"[train] this launch changes what {src} was trained with:\n  " + "\n  ".join(changes)
            if not tcfg.allow_config_change:
                _write_status("config_refused")  # run_train.sh: no retry, no power-off
                raise SystemExit(msg + "\n[train] if that is intended (and approved), relaunch with "
                                       "--set allow_config_change=true")
            print0(msg + "\n[train] allow_config_change=true: continuing")
        else:
            src_z, where = z_loss_source(meta, src)
            print0(f"[train] config check: same model config and z_loss {src_z:g} (source: {where}) as {src}")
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
    # v3.1 logging: fixed probe for the layer-0 gate shares, per-source training loss, optional QK-norm gain decay
    probe = None
    if tcfg.diag_interval and val_domains and is_main():
        try:
            probe = layer0_probe(val_domains, tcfg.seq_len)
        except Exception as e:
            print0(f"[diag] no layer-0 gate probe ({e!r})")
    src_names = [s.name for s in loader.sources]
    src_on = bool(tcfg.source_loss_interval)
    qk_gains = [p for n, p in model.named_parameters() if n.endswith((".q_norm.weight", ".k_norm.weight"))]
    qk_wd = float(tcfg.optim.qk_gain_wd)
    if qk_wd > 0:
        print0(f"[train] QK-norm gain weight decay {qk_wd:g} on {len(qk_gains)} tensors (decoupled, toward gain 1)")

    # ------------------------------------------------------------ loop
    skipped_in_row, t_last, steps_since_log = 0, time.time(), 0
    gdn_stats_on = bool(tcfg.gdn_stats_interval)
    run_stats = torch.zeros(3, device=device)  # ce_sum, lse_sum, tokens since last log
    step = start_step
    while step < total_steps:
        scale = lr_scale(step, total_steps, sched)
        optim.set_lr(scale)
        mom = muon_momentum(step, tcfg.optim)
        optim.set_muon_momentum(mom)
        batch = loader.next()
        src_now = src_on and step % tcfg.source_loss_interval == 0 and len(batch.sources) == accum
        if src_now:  # rows [source] = (NLL sum, tokens); the last row flags an error on any rank
            src_acc = torch.zeros(len(src_names) + 1, 2, device=device)
        n_valid = torch.tensor(float(sum(int((y >= 0).sum()) for y in batch.targets)), device=device)
        all_reduce_sum(n_valid)
        mult = world / n_valid.clamp_min(1.0)
        for i in range(accum):
            x = batch.inputs[i].to(device, non_blocking=True)
            y = batch.targets[i].to(device, non_blocking=True)
            if src_now:  # logging only, same weights as this step's loss: a no-grad pass on the undistributed model
                try:
                    with amp:
                        nll = model.token_nll(x, y)
                    si = batch.sources[i].to(device)
                    src_acc[:-1].index_add_(0, si, torch.stack([nll.float().sum(1), (y >= 0).sum(1).float()], 1))
                except Exception as e:
                    if src_acc[-1, 0].item() == 0:
                        print(f"[train] rank {rank}: per-source loss failed at step {step} ({e!r})", flush=True)
                    src_acc[-1, 0] = 1.0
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
            if qk_wd > 0:
                decay_qk_gains(qk_gains, tcfg.optim.lr * tcfg.optim.lr_mult_scalar * scale * qk_wd)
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
        if src_now:  # every rank takes part in the reduction, so turning it off stays in step across ranks
            all_reduce_sum(src_acc)
            if src_acc[-1, 0].item() > 0:
                src_on = False
                print0(f"[train] per-source training loss turned off for this launch (error at step {step - 1})")
            else:
                ms = {}
                for j, name in enumerate(src_names):
                    n_tok = src_acc[j, 1].item()
                    if n_tok > 0:
                        ms[f"train_src/{name}/loss"] = src_acc[j, 0].item() / n_tok
                    ms[f"train_src/{name}/tokens"] = n_tok
                logger.log(ms, step)

        if val_domains and (step % tcfg.eval_interval == 0 or step == total_steps):
            ev = evaluate_bpb(model, val_domains, tcfg.seq_len, tcfg.eval_tokens_per_domain,
                              tcfg.micro_batch_size, token_bytes, device, rank, world)
            logger.log(ev, step)
            print0("[eval] " + " ".join(f"{k.split('/')[1]}={v:.4f}" for k, v in ev.items() if k.endswith("bpb")))
            t_last, steps_since_log = time.time(), 0
        if tcfg.diag_interval and step % tcfg.diag_interval == 0 and is_main():
            with amp:  # same precision as training: the FlashAttention-2 kernels take only bf16 / fp16
                d = model.run_diagnostics(batch.inputs[0][:1, :1024].to(device))
                if probe is not None:
                    try:
                        ls = layer0_gate_stats(model, probe.to(device))
                        d.update(ls)
                        pick = lambda kind: " ".join(f"h{h} {ls.get(f'l0gate/L00_G/{kind}_share_h{h}', float('nan')):.3f}"
                                                     for h in (0, 4, 5, 11, 14))
                        print0(f"[l0gate] step {step} at floor: {pick('floor')} | g < -5: {pick('below5')}")
                    except Exception as e:
                        probe = None
                        print0(f"[diag] layer-0 gate probe failed at step {step} ({e!r}); turned off for this launch")
            logger.log(d, step)
            t_last, steps_since_log = time.time(), 0
        if gdn_stats_on and step % tcfg.gdn_stats_interval == 0 and is_main():
            try:  # logging only: an error here must not cost the run (red team 12-27)
                gs = gdn_decay_stats(model, mcfg.gdn_a_max)
                if gs:
                    logger.log(gs, step)
                    if step % (10 * tcfg.gdn_stats_interval) == 0:
                        print0(f"[gdn] step {step} " + _gdn_summary(gs, mcfg.gdn_a_max))
            except Exception as e:
                gdn_stats_on = False
                print0(f"[gdn] decay statistics failed at step {step} ({e!r}); turned off for this launch")
        stop = _STOP["flag"]
        if world > 1:
            flag = torch.tensor([1.0 if stop else 0.0], device=device)
            all_reduce_sum(flag)
            stop = flag.item() > 0
        if step % tcfg.ckpt_interval == 0 or step == total_steps or stop:
            save_checkpoint(run_dir, step, model, optim, loader, zclip,
                            {"tokens_seen": tokens_seen, "stage_start": stage_start, "total_steps": total_steps,
                             "data_skip_done": data_skip_done, "train_config": to_dict(tcfg)},
                            tcfg.keep_last_ckpts, tcfg.keep_every_ckpt, tcfg.ckpt_keep_optim)
            barrier()
            t_last, steps_since_log = time.time(), 0
        if stop:
            break

    _write_status("finished" if step >= total_steps else "stopped")  # while is_main() still knows the rank
    loader.close()
    logger.finish()
    if dist.is_initialized():
        dist.destroy_process_group()
    print0("[train] finished" if step >= total_steps else "[train] stopped early (checkpoint saved)")
    return 0 if step >= total_steps else 3


if __name__ == "__main__":
    sys.exit(main())
