"""Gated DeltaNet linear attention (Yang et al., ICLR 2025), laid out exactly like HF Qwen3_5GatedDeltaNet.

State update per head (state S in [K, V] layout, decay a_t = exp(g_t), write strength beta_t):
    S_t = a_t * S_{t-1} + beta_t * k_t (v_t - a_t * S_{t-1}^T k_t)^T,      o_t = scale * S_t^T q_t
with q, k L2-normalised, g_t = -exp(A_log) * softplus(a_proj(x) + dt_bias), beta_t = sigmoid(b_proj(x)).

Ablation switches (both leave the Qwen3.5 layout, so configs using them are not HF-exportable):
  * gdn_decay=channel  Kimi Delta Attention: a_t is a vector over the K key channels (Diag(a_t) S_{t-1}), from a
                       low-rank projection d -> V -> HV*K, dt_bias per channel (Kimi Team 2025)
  * gdn_neg_eigval     beta_t = 2 * sigmoid(.) in (0, 2): the transition I - beta k k^T can have negative
                       eigenvalues, which state tracking needs (Grazzi et al. 2024; Olmo Hybrid)
  * gdn_gates=channel  Gated DeltaNet-2 (on top of gdn_decay=channel): beta splits into an erase gate b_t over the K
                       key channels and a write gate w_t over the V value channels, each sigmoid(linear(x)),
                           S_t = (I - k_t (b_t * k_t)^T) Diag(a_t) S_{t-1} + k_t (w_t * v_t)^T
                       (Hatamizadeh et al. 2026); without gdn_neg_eigval, b = w = beta gives KDA back. With it, only
                       b is in (0, 2) and w stays in (0, 1) (fla's documented ranges), so that reduction no longer holds.

Backends
  * fla   : flash-linear-attention `chunk_gated_delta_rule` / `chunk_kda` / `chunk_gdn2` Triton kernels (GPU, varlen
            via cu_seqlens)
  * torch : exact recurrent reference (CPU tests and debugging; O(T) Python loop)
Document boundaries reset the recurrent state and mask the short causal convolution.
"""
from __future__ import annotations

import functools
import inspect
import math
import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .layers import RMSNormGated, get_doc_context


_FLA_IMPORT_ERROR: Optional[str] = None


@functools.lru_cache(maxsize=None)
def _fla_kernel():
    global _FLA_IMPORT_ERROR
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except Exception as e:  # keep the reason: a silent fallback to the O(T) reference is never usable on a GPU
        _FLA_IMPORT_ERROR = repr(e)
        return None
    return chunk_gated_delta_rule, _fla_extra(chunk_gated_delta_rule)


def _fla_extra(fn) -> dict:
    """Keyword arguments for this fla version. The q/k L2 norm goes inside the kernel when fla supports it: done in
    PyTorch it is a chain of fp32 elementwise kernels (and fp32 activations kept for backward) in every GDN layer."""
    params = inspect.signature(fn).parameters
    extra = {"head_first": False} if "head_first" in params else {}
    if "use_qk_l2norm_in_kernel" in params:
        extra["use_qk_l2norm_in_kernel"] = True
    return extra


# fla 0.6.2: chunk_gated_delta_rule_bwd_kernel_wy_dqkg with BK=64, BV=128, 2 warps and 2 stages makes an illegal memory
# access when the layer has 12 value heads (the proxy), while 8 and 16 heads (tiny, main) run every config. On a new
# shape the autotuner benchmarks every config, so one bad config kills the run (the proxy bench crashed twice). For head
# counts other than the validated ones that config is dropped; lm05b_agents/probe_wy_dqkg.py tests a shape config by
# config. The validated head counts keep the full list, so their cached autotune results stay the same.
WY_DQKG_VALIDATED_HV = (8, 16)
WY_DQKG_BAD_CONFIGS = (({"BK": 64, "BV": 128}, 2, 2),)   # (kwargs, num_warps, num_stages)


def _autotuner(fn):
    k = fn
    for _ in range(6):
        if k is None:
            return None
        if hasattr(k, "configs") and hasattr(k, "keys"):
            return k
        k = getattr(k, "fn", None)
    return None


def drop_bad_wy_dqkg_configs(at, bad=WY_DQKG_BAD_CONFIGS) -> int:
    """Remove the listed configs from an autotuner in place; returns how many were removed."""
    def is_bad(c):
        return any(all(c.kwargs.get(a) == b for a, b in kw.items()) and c.num_warps == nw and c.num_stages == ns
                   for kw, nw, ns in bad)
    before = len(at.configs)
    keep = [c for c in at.configs if not is_bad(c)]
    if keep and len(keep) < before:
        at.configs = keep
    return before - len(at.configs)


@functools.lru_cache(maxsize=None)
def avoid_fla_wy_dqkg_fault(hv: int) -> int:
    if hv in WY_DQKG_VALIDATED_HV:
        return 0
    try:
        from fla.ops.gated_delta_rule import chunk_bwd_wy
    except Exception:
        return 0
    at = _autotuner(getattr(chunk_bwd_wy, "chunk_gated_delta_rule_bwd_kernel_wy_dqkg", None))
    n = drop_bad_wy_dqkg_configs(at) if at is not None else 0
    if n:
        print(f"[gdn] {hv} value heads: dropped {n} fla wy_dqkg autotune config(s) that fault on this shape", flush=True)
    return n


@functools.lru_cache(maxsize=None)
def _fla_kda_kernel():
    try:
        from fla.ops.kda import chunk_kda
    except Exception:
        return None
    return chunk_kda, _fla_extra(chunk_kda)


@functools.lru_cache(maxsize=None)
def _fla_gdn2_kernel():
    try:
        from fla.ops.gdn2 import chunk_gdn2
    except Exception:
        return None
    return chunk_gdn2, _fla_extra(chunk_gdn2)


def resolve_gdn_backend(name: str, device: torch.device) -> str:
    """auto: the fla chunk kernel on CUDA, the exact recurrent reference on CPU. On CUDA a missing fla is an error
    (LM05B_ALLOW_TORCH_GDN=1 allows the reference): the reference loops over time and needs O(T) activation
    memory, so a silent fallback turns a training run into an out-of-memory crash or a 100x slowdown."""
    if name != "auto":
        return name
    if device.type != "cuda":
        return "torch"
    if _fla_kernel() is not None:
        return "fla"
    if os.environ.get("LM05B_ALLOW_TORCH_GDN") == "1":
        return "torch"
    raise RuntimeError(
        f"flash-linear-attention is not importable from {sys.executable} ({_FLA_IMPORT_ERROR}). Launch with the "
        "venv's python (python -m torch.distributed.run, not a system torchrun), or set LM05B_ALLOW_TORCH_GDN=1.")


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(-1, keepdim=True) + eps)).to(x.dtype)


def gdn_recurrent_reference(q, k, v, g, beta, scale: float, seg_start: Optional[torch.Tensor],
                            w: Optional[torch.Tensor] = None):
    """Exact gated delta rule. q,k: [B,T,H,K] (already L2-normalised); v: [B,T,HV,V]; beta: [B,T,HV];
    g: [B,T,HV] (one decay per head) or [B,T,HV,K] (one per key channel, Kimi Delta Attention).
    With w (Gated DeltaNet-2): beta is the erase gate b [B,T,HV,K] and w the write gate [B,T,HV,V]; the state reads at
    the erase-gated key and writes the write-gated value: S += k (w * v - S^T (b * k))^T after the decay."""
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if HV != H:
        q = q.repeat_interleave(HV // H, dim=2)
        k = k.repeat_interleave(HV // H, dim=2)
    qf = q.float() * scale
    kf, vf, gf, bf = k.float(), v.float(), g.float(), beta.float()
    wf = None if w is None else w.float()
    S = torch.zeros(B, HV, K, V, dtype=torch.float32, device=q.device)
    outs = []
    for t in range(T):
        if seg_start is not None:
            keep = (~seg_start[:, t]).float().view(B, 1, 1, 1)
            S = S * keep
        S = S * (gf[:, t].exp().unsqueeze(-1) if gf.dim() == 4 else gf[:, t].exp().view(B, HV, 1, 1))
        kt = kf[:, t]
        if wf is None:
            pred = torch.einsum("bhkv,bhk->bhv", S, kt)
            delta = (vf[:, t] - pred) * bf[:, t].unsqueeze(-1)
        else:  # Gated DeltaNet-2
            pred = torch.einsum("bhkv,bhk->bhv", S, kt * bf[:, t])
            delta = vf[:, t] * wf[:, t] - pred
        S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append(torch.einsum("bhkv,bhk->bhv", S, qf[:, t]))
    return torch.stack(outs, dim=1).to(v.dtype)


@torch.compiler.disable
def gdn_core(q, k, v, g, beta, scale: float, backend: Optional[str] = None,
             w: Optional[torch.Tensor] = None) -> torch.Tensor:
    """w is the write gate of Gated DeltaNet-2 (beta is then its erase gate); None for Gated DeltaNet and KDA."""
    docs = get_doc_context()
    backend = backend or docs.gdn_backend
    if backend == "fla":
        if w is not None:  # channel-wise erase and write gates: Gated DeltaNet-2 kernel
            got = _fla_gdn2_kernel()
            if got is None:
                raise RuntimeError("gdn_gates=channel needs fla.ops.gdn2 (added to flash-linear-attention in 2026-05)")
        elif g.dim() == 4:  # per-channel decay: Kimi Delta Attention kernel
            got = _fla_kda_kernel()
            if got is None:
                raise RuntimeError("gdn_decay=channel needs fla.ops.kda (pip install -U flash-linear-attention)")
        else:
            got = _fla_kernel()
            if got is None:
                raise RuntimeError("gdn_backend=fla but flash-linear-attention is not installed (pip install flash-linear-attention)")
            avoid_fla_wy_dqkg_fault(int(v.shape[2]))
        fn, extra = got
        if not extra.get("use_qk_l2norm_in_kernel"):
            q, k = l2norm(q), l2norm(k)
        B, T = q.shape[:2]
        # Gated DeltaNet-2's gates go by keyword: K == V in our configs, so a signature with b and w swapped would not
        # fail on shape; by keyword a changed signature is an immediate error. beta of GDN / KDA stays positional.
        pos = (beta,) if w is None else ()
        gkw = {} if w is None else {"b": beta, "w": w}
        if docs.single_segment:
            o, _ = fn(q, k, v, g, *pos, scale=scale, initial_state=None, output_final_state=False, **gkw, **extra)
            return o
        flat = lambda t: t.reshape(1, B * T, *t.shape[2:])
        o, _ = fn(flat(q), flat(k), flat(v), flat(g), *(flat(t) for t in pos), scale=scale, initial_state=None,
                  output_final_state=False, cu_seqlens=docs.cu_seqlens_long,
                  **{name: flat(t) for name, t in gkw.items()}, **extra)
        return o.reshape(B, T, *o.shape[2:])
    seg = None if docs.single_segment else docs.seg_start
    return gdn_recurrent_reference(l2norm(q), l2norm(k), v, g, beta, scale, seg, w)


@functools.lru_cache(maxsize=None)
def _fla_conv():
    """fla's Triton causal_conv1d (varlen, SiLU fused), or None."""
    for mod in ("fla.modules.causal_conv1d", "fla.modules.convolution"):
        try:
            fn = getattr(__import__(mod, fromlist=["causal_conv1d"]), "causal_conv1d")
        except Exception:
            continue
        return fn, ({"backend": "triton"} if "backend" in inspect.signature(fn).parameters else {})
    return None


@torch.compiler.disable
def short_conv_silu(x: torch.Tensor, weight: torch.Tensor, pos_in_seg: torch.Tensor) -> torch.Tensor:
    """SiLU(depthwise causal conv) that never reads across a document start. x: [B,T,C]; weight: [C,1,K].
    On GPUs with fla this is one Triton kernel per direction (cu_seqlens resets the window at every document);
    the PyTorch version below builds K shifted copies and was ~12% of a training step on the A800."""
    docs = get_doc_context()
    got = _fla_conv() if (x.is_cuda and docs.gdn_backend == "fla") else None
    if got is None:
        return F.silu(masked_causal_conv(x, weight, pos_in_seg))
    fn, extra = got
    w = weight[:, 0, :].to(x.dtype)
    B, T, C = x.shape
    if docs.single_segment:
        y, _ = fn(x.contiguous(), w, activation="silu", **extra)
        return y
    y, _ = fn(x.reshape(1, B * T, C).contiguous(), w, activation="silu", cu_seqlens=docs.cu_seqlens_long, **extra)
    return y.reshape(B, T, C)


def masked_causal_conv(x: torch.Tensor, weight: torch.Tensor, pos_in_seg: torch.Tensor) -> torch.Tensor:
    """Depthwise causal conv (kernel K) that never reads across a document boundary.
    x: [B,T,C]; weight: [C,1,K] (nn.Conv1d depthwise layout); pos_in_seg: [B,T]."""
    Kk = weight.shape[-1]
    w = weight[:, 0, :].to(x.dtype)  # [C, K]; w[:, K-1] multiplies x[t], w[:, K-1-i] multiplies x[t-i]
    out = x * w[:, Kk - 1]
    T = x.shape[1]
    for i in range(1, Kk):
        shifted = F.pad(x, (0, 0, i, 0))[:, :T]
        valid = (pos_in_seg >= i).unsqueeze(-1).to(x.dtype)
        out = out + shifted * valid * w[:, Kk - 1 - i]
    return out


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        d = cfg.d_model
        self.H, self.HV = cfg.gdn_n_heads, cfg.gdn_n_v_heads
        self.K, self.V = cfg.gdn_head_k_dim, cfg.gdn_head_v_dim
        self.key_dim, self.value_dim = self.H * self.K, self.HV * self.V
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.in_proj_qkv = nn.Linear(d, self.conv_dim, bias=False)   # rows [q | k | v]
        self.in_proj_z = nn.Linear(d, self.value_dim, bias=False)    # output gate
        self.channel_gates = getattr(cfg, "gdn_gates", "scalar") == "channel"
        if self.channel_gates:  # Gated DeltaNet-2: erase gate over the key channels, write gate over the value channels
            self.in_proj_erase = nn.Linear(d, self.HV * self.K, bias=False)
            self.in_proj_write = nn.Linear(d, self.value_dim, bias=False)
        else:
            self.in_proj_b = nn.Linear(d, self.HV, bias=False)       # beta logits
        self.channel_decay = cfg.gdn_decay == "channel"
        self.beta_scale = 2.0 if cfg.gdn_neg_eigval else 1.0
        self.a_max = float(getattr(cfg, "gdn_a_max", 0.0))
        self.g_floor = float(getattr(cfg, "gdn_g_floor", 0.0))
        if self.channel_decay:  # Kimi Delta Attention: low-rank decay projection, one decay per key channel
            self.in_proj_f_down = nn.Linear(d, self.V, bias=False)
            self.in_proj_f_up = nn.Linear(self.V, self.HV * self.K, bias=False)
        else:
            self.in_proj_a = nn.Linear(d, self.HV, bias=False)       # decay input
        self.conv_weight = nn.Parameter(torch.empty(self.conv_dim, 1, cfg.gdn_conv_size))
        self.A_log = nn.Parameter(torch.empty(self.HV))
        self.dt_bias = nn.Parameter(torch.empty(self.HV * self.K if self.channel_decay else self.HV))
        self.norm = RMSNormGated(self.V, cfg.norm_eps)
        self.out_proj = nn.Linear(self.value_dim, d, bias=False)
        self.scale = self.K ** -0.5
        self._diag: Optional[dict] = None
        self.reset_gdn_parameters()

    @torch.no_grad()
    def reset_gdn_parameters(self):
        # Mamba-2 / fla initialisation: A ~ U(1, 16), dt ~ logU(1e-3, 1e-1), dt_bias = softplus^-1(dt)
        self.A_log.copy_(torch.empty(self.HV).uniform_(1.0, 16.0).log())
        n = self.dt_bias.numel()
        dt = torch.exp(torch.rand(n) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp_min(1e-4)
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        bound = 1.0 / math.sqrt(self.conv_weight.shape[-1])
        self.conv_weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor, pos_in_seg: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.in_proj_qkv(x)
        qkv = short_conv_silu(qkv, self.conv_weight, pos_in_seg)
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, T, self.H, self.K)
        k = k.reshape(B, T, self.H, self.K)
        v = v.reshape(B, T, self.HV, self.V)
        z = self.in_proj_z(x).reshape(B, T, self.HV, self.V)
        if self.channel_gates:  # Gated DeltaNet-2: beta is the erase gate b over the key channels, w the write gate
            beta = torch.sigmoid(self.in_proj_erase(x)).reshape(B, T, self.HV, self.K)
            wgate = torch.sigmoid(self.in_proj_write(x)).reshape(B, T, self.HV, self.V)
        else:
            beta, wgate = torch.sigmoid(self.in_proj_b(x)), None
        if self.beta_scale != 1.0:  # negative eigenvalues: beta (with channel gates, the erase gate) in (0, 2)
            beta = beta * self.beta_scale
        a = self.A_log.float().exp()
        if self.a_max > 0:  # cap the decay rate: a runaway head stops growing and its A_log gets no gradient
            a = a.clamp(max=self.a_max)
        if self.channel_decay:
            f = self.in_proj_f_up(self.in_proj_f_down(x)).float().reshape(B, T, self.HV, self.K)
            g = -a.view(self.HV, 1) * F.softplus(f + self.dt_bias.float().view(self.HV, self.K))
        else:
            g = -a * F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())
        if self.g_floor > 0:  # floor the per-token log-decay: exp(-20) ~ 2e-9 is already a full reset, so the output
            g = g.clamp(min=-self.g_floor)  # is unchanged, while saturated tokens send no gradient into A_log / dt_bias / a_proj
        # the default path calls gdn_core exactly as before the Gated DeltaNet-2 option (tests patch it by that form)
        o = gdn_core(q, k, v, g, beta, self.scale) if wgate is None else gdn_core(q, k, v, g, beta, self.scale, w=wgate)
        if self._diag is not None:
            self._diag["decay_mean"] = g.exp().mean().item()
            self._diag["beta_mean"] = beta.float().mean().item()   # with channel gates: the erase gate's mean
            if wgate is not None:
                self._diag["write_mean"] = wgate.float().mean().item()
            if self.layer_idx == 0 and g.dim() == 3:  # v3.1: per head of layer 0, the share of positions at the floor and
                b5 = (g < -5.0).float().mean(dim=(0, 1)).tolist()  # with g < -5 (diagnostics pass only, eager)
                fl = ((g <= -self.g_floor + 1e-4).float().mean(dim=(0, 1)).tolist() if self.g_floor > 0 else [0.0] * len(b5))
                for h, (x1, x2) in enumerate(zip(fl, b5)):
                    self._diag[f"floor_share_h{h}"] = x1
                    self._diag[f"below5_share_h{h}"] = x2
        o = self.norm(o.reshape(-1, self.V), z.reshape(-1, self.V)).reshape(B, T, self.value_dim)
        return self.out_proj(o)
