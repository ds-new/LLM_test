"""Optimizer assembly (NorMuon + AdamW), WSD schedule, momentum warmup and ZClip adaptive clipping."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Optional

import torch

from ..config import OptimConfig, ScheduleConfig
from ..model.model import LM, param_specs
from .normuon import NorMuon


class CombinedOptimizer:
    """NorMuon for hidden matrices, AdamW for everything else. Every group has `base_lr`; `set_lr(scale)`
    applies the schedule to all groups at once."""

    def __init__(self, model: LM, ocfg: OptimConfig, device: torch.device):
        self.ocfg = ocfg
        specs = param_specs(model, ocfg.muon_split)
        named = dict(model.named_parameters())
        muon_groups: dict[str, dict] = {}
        adam_groups: dict[tuple, dict] = {}
        for name, p in named.items():
            if not p.requires_grad:
                continue
            s = specs[name]
            if s.opt == "muon" and ocfg.matrix_optimizer == "adamw":
                key = ("matrix", ocfg.weight_decay)
                g = adam_groups.setdefault(key, {"params": [], "label": "matrix_adamw", "weight_decay": ocfg.weight_decay,
                                                 "lr": ocfg.lr, "base_lr": ocfg.lr})
                g["params"].append(p)
                continue
            if s.opt == "muon":
                g = muon_groups.setdefault(s.group, {"params": [], "blocks": [], "label": s.group,
                                                     "lr": ocfg.lr, "base_lr": ocfg.lr})
                g["params"].append(p)
                g["blocks"].append(s.blocks)
            else:
                if s.group in ("embed", "head"):
                    mult = ocfg.lr_mult_embed
                elif s.group in ("norm", "scalar", "gdn_scalar"):
                    mult = ocfg.lr_mult_scalar
                else:
                    mult = 1.0
                wd = ocfg.adam_wd if s.wd else 0.0
                key = (s.group, wd)
                g = adam_groups.setdefault(key, {"params": [], "label": s.group, "weight_decay": wd,
                                                 "lr": ocfg.lr * mult, "base_lr": ocfg.lr * mult})
                g["params"].append(p)
        if not muon_groups:  # NorMuon needs at least one group; give it an empty one
            muon_groups["none"] = {"params": [], "blocks": [], "label": "none", "lr": ocfg.lr, "base_lr": ocfg.lr}
        self.muon = NorMuon(list(muon_groups.values()), lr=ocfg.lr, momentum=ocfg.muon_momentum,
                            nesterov=ocfg.muon_nesterov, ns_steps=ocfg.muon_ns_steps, rms=ocfg.muon_rms,
                            normuon=ocfg.normuon, beta2=ocfg.normuon_beta2, weight_decay=ocfg.weight_decay,
                            cautious_wd=ocfg.cautious_wd)
        fused = device.type == "cuda"
        self.adamw = torch.optim.AdamW(list(adam_groups.values()), lr=ocfg.lr,
                                       betas=(ocfg.adam_beta1, ocfg.adam_beta2), eps=ocfg.adam_eps,
                                       weight_decay=0.0, fused=fused)
        self.optimizers = [self.muon, self.adamw]
        self.n_muon = sum(p.numel() for g in self.muon.param_groups for p in g["params"])
        self.n_adam = sum(p.numel() for g in self.adamw.param_groups for p in g["params"])
        # hyperparameters from the *current* config win over those stored in a checkpoint
        self._hparams = [[{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups]
                         for opt in self.optimizers]

    def set_lr(self, scale: float):
        for opt in self.optimizers:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * scale

    def set_muon_momentum(self, beta: float):
        for g in self.muon.param_groups:
            g["momentum"] = beta

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, sd):
        self.muon.load_state_dict(sd["muon"])
        self.adamw.load_state_dict(sd["adamw"])
        for opt, hps in zip(self.optimizers, self._hparams):
            for g, hp in zip(opt.param_groups, hps):
                g.update(hp)

    def group_param_norms(self) -> dict[str, float]:
        out = defaultdict(float)
        for opt in self.optimizers:
            for g in opt.param_groups:
                for p in g["params"]:
                    out[g["label"]] += float(p.detach().float().square().sum())
        return {k: math.sqrt(v) for k, v in out.items()}


def lr_scale(step: int, total_steps: int, sc: ScheduleConfig) -> float:
    """Warmup-Stable-Decay. With decay_steps=0 the stage stays at peak (a branch point for cooldowns)."""
    if step < sc.warmup_steps:
        return (step + 1) / max(1, sc.warmup_steps)
    if sc.decay_steps <= 0:
        return 1.0
    start = sc.decay_start if sc.decay_start is not None else total_steps - sc.decay_steps
    if step < start:
        return 1.0
    prog = min(1.0, (step - start + 1) / sc.decay_steps)
    if sc.decay_type == "1-sqrt":
        f = 1.0 - math.sqrt(prog)
    elif sc.decay_type == "linear":
        f = 1.0 - prog
    elif sc.decay_type == "cosine":
        f = 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        raise ValueError(f"unknown decay_type {sc.decay_type}")
    return sc.min_lr_ratio + (1.0 - sc.min_lr_ratio) * f


def muon_momentum(step: int, ocfg: OptimConfig) -> float:
    if ocfg.muon_momentum_warmup_steps <= 0 or step >= ocfg.muon_momentum_warmup_steps:
        return ocfg.muon_momentum
    frac = step / ocfg.muon_momentum_warmup_steps
    return ocfg.muon_momentum_warmup_start + frac * (ocfg.muon_momentum - ocfg.muon_momentum_warmup_start)


class ZClip:
    """Z-score adaptive gradient clipping (Kumar et al. 2025) on top of a hard global-norm cap.
    The EMA statistics are updated with the *clipped* norm so one spike cannot blind the detector."""

    def __init__(self, alpha: float = 0.97, z: float = 2.5, warmup: int = 50, hard_cap: float = 1.0, enabled: bool = True):
        self.alpha, self.z, self.warmup, self.cap, self.enabled = alpha, z, warmup, hard_cap, enabled
        self.mean: Optional[float] = None
        self.var: float = 0.0
        self.n = 0

    def threshold(self) -> float:
        if not self.enabled or self.mean is None or self.n < self.warmup:
            return self.cap
        return min(self.cap, self.mean + self.z * math.sqrt(max(self.var, 0.0)))

    def update(self, norm_after_clip: float):
        if not math.isfinite(norm_after_clip):
            return
        self.n += 1
        if self.mean is None:
            self.mean, self.var = norm_after_clip, 0.0
            return
        d = norm_after_clip - self.mean
        self.mean += (1 - self.alpha) * d
        self.var = self.alpha * (self.var + (1 - self.alpha) * d * d)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "n": self.n}

    def load_state_dict(self, sd):
        self.mean, self.var, self.n = sd["mean"], sd["var"], sd["n"]


@torch.no_grad()
def clip_grads(params: list[torch.Tensor], zclip: ZClip) -> tuple[float, float]:
    """Global-norm clip to zclip's threshold. Returns (pre-clip norm, threshold)."""
    grads = [p.grad for p in params if p.grad is not None]
    norms = torch._foreach_norm(grads, 2.0)
    total = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]), 2.0)
    total_f = float(total)  # one sync per step
    thr = zclip.threshold()
    if not math.isfinite(total_f):
        return total_f, thr
    if total_f > thr:
        torch._foreach_mul_(grads, thr / (total_f + 1e-6))
        zclip.update(thr)
    else:
        zclip.update(total_f)
    return total_f, thr
