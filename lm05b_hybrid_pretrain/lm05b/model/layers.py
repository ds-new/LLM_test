"""Building blocks: norms, RoPE, document context, attention backends, gated attention, MLP.

Layouts follow HF `Qwen3_5ForCausalLM` so that checkpoints export 1:1 (see lm05b/tools/export_hf.py):
  * zero-centered RMSNorm  y = norm(x) * (1 + w), w initialised at 0
  * q_proj packs [q_h | gate_h] per head (elementwise output gate, Qiu et al. 2025)
  * per-head RMS QK-norm before partial RoPE (rotate-half layout on the first `rot` dims)
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


# ============================================================================ norms
class ZeroCenteredRMSNorm(nn.Module):
    """Gemma / Qwen3-Next style RMSNorm with (1 + w) gain; all math in fp32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * (1.0 + self.weight.float())).type_as(x)


class RMSNormGated(nn.Module):
    """RMSNorm (standard gain, init 1) followed by a SiLU output gate. Matches HF Qwen3_5RMSNormGated."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * xf.to(in_dtype)
        out = out * F.silu(gate.float())
        return out.to(in_dtype)


# ============================================================================ RoPE
class PartialRotary(nn.Module):
    """cos/sin cache for rotate-half RoPE applied to the first `rot_dim` channels of each head."""

    def __init__(self, head_dim: int, fraction: float, theta: float, max_seq_len: int):
        super().__init__()
        self.rot_dim = int(head_dim * fraction)
        inv_freq = 1.0 / (theta ** (torch.arange(0, self.rot_dim, 2, dtype=torch.float64) / self.rot_dim))
        self.register_buffer("inv_freq", inv_freq.float(), persistent=False)
        self._build(max_seq_len)

    def _build(self, n: int):
        t = torch.arange(n, dtype=torch.float64)
        freqs = torch.outer(t, self.inv_freq.double())
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos().float(), persistent=False)
        self.register_buffer("sin", emb.sin().float(), persistent=False)

    def get(self, T: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        if T > self.cos.shape[0]:
            self._build(T)
        return self.cos[:T].to(device), self.sin[:T].to(device)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, T, H, D]; cos/sin: [T, rot]. Rotation done in fp32."""
    rot = cos.shape[-1]
    xr, xp = x[..., :rot], x[..., rot:]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    xrf = xr.float()
    xr = (xrf * c + _rotate_half(xrf) * s).to(x.dtype)
    return torch.cat([xr, xp], dim=-1)


# ============================================================================ document context
@dataclass
class DocContext:
    """Per-forward document segmentation. Each <sep> token starts a new document (GPT-2 convention),
    and every row's position 0 starts a segment. Built once per forward, outside compiled regions."""

    B: int
    T: int
    seg_start: torch.Tensor          # [B, T] bool
    pos_in_seg: torch.Tensor         # [B, T] long, distance to the segment start
    doc_ids: torch.Tensor            # [B, T] int32, segment index within the row
    cu_seqlens: torch.Tensor         # [nseg+1] int32 over the flattened batch
    max_seqlen: int
    single_segment: bool             # True when every row is one segment (no masking needed)
    attn_backend: str = "sdpa"       # resolved once per forward, outside compiled regions
    gdn_backend: str = "torch"
    _cache: dict = field(default_factory=dict)

    @property
    def cu_seqlens_long(self) -> torch.Tensor:
        if "cu_long" not in self._cache:
            self._cache["cu_long"] = self.cu_seqlens.long()
        return self._cache["cu_long"]


def build_doc_context(input_ids: torch.Tensor, sep_token_id: int) -> DocContext:
    B, T = input_ids.shape
    dev = input_ids.device
    if sep_token_id is None or sep_token_id < 0:
        seg_start = torch.zeros(B, T, dtype=torch.bool, device=dev)
    else:
        seg_start = input_ids == sep_token_id
    seg_start = seg_start.clone()
    seg_start[:, 0] = True
    idx = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
    last_start = torch.cummax(torch.where(seg_start, idx, torch.zeros_like(idx)), dim=1).values
    pos_in_seg = idx - last_start
    doc_ids = (torch.cumsum(seg_start.int(), dim=1) - 1).int()
    flat_starts = torch.nonzero(seg_start.reshape(-1), as_tuple=False).squeeze(1)
    cu = torch.cat([flat_starts, torch.tensor([B * T], device=dev)]).to(torch.int32)
    nseg = cu.numel() - 1
    lens = cu[1:] - cu[:-1]
    max_seqlen = int(lens.max().item())  # one host sync per forward
    return DocContext(B=B, T=T, seg_start=seg_start, pos_in_seg=pos_in_seg, doc_ids=doc_ids,
                      cu_seqlens=cu, max_seqlen=max_seqlen, single_segment=(nseg == B))


class _DocHolder:
    ctx: Optional[DocContext] = None


_DOCS = _DocHolder()


def set_doc_context(ctx: Optional[DocContext]) -> None:
    _DOCS.ctx = ctx


def get_doc_context() -> DocContext:
    if _DOCS.ctx is None:
        raise RuntimeError("DocContext not set; call LM.forward (which builds it) instead of blocks directly")
    return _DOCS.ctx


# ============================================================================ attention backends
class _AtenFlashVarlen(torch.autograd.Function):
    """Causal varlen FlashAttention-2 through the kernels PyTorch itself ships (aten::_flash_attention_forward /
    _backward, the ones nested-tensor SDPA uses). Head dims up to 256 and GQA, forward and backward, on sm80+.
    Used when the flash_attn package is missing or broken (AutoDL images often carry one without its CUDA library)."""

    @staticmethod
    def forward(ctx, q, k, v, cu, max_len: int, scale: float):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out, lse, rng, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu, cu, max_len, max_len, 0.0, True, False, scale=scale)
        ctx.save_for_backward(q, k, v, out, lse, cu, rng, unused)
        ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu, rng, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            dout.contiguous(), q, k, v, out, lse, cu, cu, ctx.max_len, ctx.max_len, 0.0, True, rng, unused,
            scale=ctx.scale)
        return dq, dk, dv, None, None, None


def _aten_flash_varlen_func(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0, softmax_scale=None, causal=True):
    """flash_attn_varlen_func's signature over _AtenFlashVarlen (self-attention only: cu_q == cu_k)."""
    assert causal and dropout_p == 0.0
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    return _AtenFlashVarlen.apply(q, k, v, cu_q, int(max_q), float(scale))


@functools.lru_cache(maxsize=None)
def _flash_varlen():
    """FlashAttention-2 varlen: the flash_attn package if its CUDA library loads, else PyTorch's built-in FA2."""
    try:
        from flash_attn import flash_attn_varlen_func  # FlashAttention-2 (Ampere OK)
        return flash_attn_varlen_func
    except Exception:
        pass
    if torch.cuda.is_available() and hasattr(torch.ops.aten, "_flash_attention_forward") \
            and torch.cuda.get_device_capability()[0] >= 8:
        return _aten_flash_varlen_func
    return None


@functools.lru_cache(maxsize=None)
def _flex():
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        return torch.compile(flex_attention, dynamic=False), create_block_mask
    except Exception:
        return None


def resolve_attn_backend(name: str, device: torch.device) -> str:
    if name != "auto":
        return name
    if device.type != "cuda":
        return "sdpa"
    if _flash_varlen() is not None:
        return "flash"
    if _flex() is not None:
        return "flex"
    return "sdpa"


@torch.compiler.disable
def attention_core(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                   backend: Optional[str] = None) -> torch.Tensor:
    """Causal, document-masked attention. q: [B,T,H,D]; k,v: [B,T,Hkv,D] -> [B,T,H,D]."""
    docs = get_doc_context()
    backend = backend or docs.attn_backend
    B, T, H, D = q.shape
    Hkv = k.shape[2]
    if backend == "flash":
        fn = _flash_varlen()
        if fn is None:
            raise RuntimeError("attn_backend=flash but flash_attn is not installed")
        in_dtype = q.dtype
        if in_dtype not in (torch.float16, torch.bfloat16):
            # FA2 takes only fp16 / bf16. An fp32 forward outside autocast (diagnostics, lm-eval, generation) runs
            # attention in bf16 and returns fp32, instead of failing (it crashed every run at its first diagnostics).
            q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
        out = fn(q.reshape(B * T, H, D), k.reshape(B * T, Hkv, D), v.reshape(B * T, Hkv, D),
                 docs.cu_seqlens, docs.cu_seqlens, docs.max_seqlen, docs.max_seqlen,
                 dropout_p=0.0, softmax_scale=scale, causal=True)
        return out.reshape(B, T, H, D).to(in_dtype)
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if backend == "flex":
        got = _flex()
        if got is None:
            raise RuntimeError("attn_backend=flex needs torch>=2.5")
        flex, create_block_mask = got
        if docs.single_segment:
            key = ("flex_causal", B, T)
            if key not in docs._cache:
                def causal(b, h, qi, ki):
                    return qi >= ki
                docs._cache[key] = create_block_mask(causal, None, None, T, T, device=q.device)
        else:
            key = ("flex_doc", B, T)
            if key not in docs._cache:
                doc_ids = docs.doc_ids

                def doc_causal(b, h, qi, ki):
                    return (doc_ids[b, qi] == doc_ids[b, ki]) & (qi >= ki)
                docs._cache[key] = create_block_mask(doc_causal, B, None, T, T, device=q.device)
        out = flex(qt, kt, vt, block_mask=docs._cache[key], scale=scale, enable_gqa=(H != Hkv))
        return out.transpose(1, 2)
    # sdpa (CPU tests / fallback): dense boolean mask
    if H != Hkv:
        kt = kt.repeat_interleave(H // Hkv, dim=1)
        vt = vt.repeat_interleave(H // Hkv, dim=1)
    if docs.single_segment:
        out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=scale)
    else:
        key = ("dense_mask", B, T)
        if key not in docs._cache:
            same = docs.doc_ids[:, :, None] == docs.doc_ids[:, None, :]
            causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
            docs._cache[key] = (same & causal).unsqueeze(1)
        out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=docs._cache[key], scale=scale)
    return out.transpose(1, 2)


# ============================================================================ gated attention
class GatedAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int, first_attn_layer: bool):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.H, self.Hkv, self.D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        d = cfg.d_model
        self.gate_mode = cfg.attn_gate
        q_out = self.H * self.D * (2 if self.gate_mode == "elementwise" else 1)
        self.q_proj = nn.Linear(d, q_out, bias=False)
        if self.gate_mode == "headwise":
            self.g_proj = nn.Linear(d, self.H, bias=False)
        self.k_proj = nn.Linear(d, self.Hkv * self.D, bias=False)
        self.v_proj = nn.Linear(d, self.Hkv * self.D, bias=False)
        self.o_proj = nn.Linear(self.H * self.D, d, bias=False)
        if cfg.qk_norm:
            self.q_norm = ZeroCenteredRMSNorm(self.D, cfg.norm_eps)
            self.k_norm = ZeroCenteredRMSNorm(self.D, cfg.norm_eps)
        self.rope = PartialRotary(self.D, cfg.rope_fraction, cfg.rope_theta, cfg.max_seq_len)
        self.scale = self.D ** -0.5
        self.use_vr = cfg.value_residual and not first_attn_layer
        if self.use_vr:
            self.vr_logit = nn.Parameter(torch.zeros(self.Hkv))  # sigmoid(0)=0.5: equal mix at init
        if cfg.xsa:
            self.xsa_gate = nn.Parameter(torch.zeros(self.H))     # zero-init: identical to plain attention
        self._diag: Optional[dict] = None

    def forward(self, x: torch.Tensor, v_first: Optional[torch.Tensor]):
        B, T, _ = x.shape
        H, Hkv, D = self.H, self.Hkv, self.D
        qg = self.q_proj(x)
        gate = None
        if self.gate_mode == "elementwise":
            q, gate = qg.view(B, T, H, 2 * D).chunk(2, dim=-1)
        else:
            q = qg.view(B, T, H, D)
            if self.gate_mode == "headwise":
                gate = self.g_proj(x).view(B, T, H, 1)
        k = self.k_proj(x).view(B, T, Hkv, D)
        v = self.v_proj(x).view(B, T, Hkv, D)
        if self.cfg.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        cos, sin = self.rope.get(T, x.device)
        q = apply_partial_rope(q, cos, sin)
        k = apply_partial_rope(k, cos, sin)
        if self.cfg.value_residual:
            if v_first is None:
                v_first = v
            elif self.use_vr:
                v = torch.lerp(v, v_first, torch.sigmoid(self.vr_logit).to(v.dtype).view(1, 1, Hkv, 1))
        y = attention_core(q, k, v, self.scale)
        if self.cfg.xsa:
            ve = v.repeat_interleave(H // Hkv, dim=2) if H != Hkv else v
            yf, vf = y.float(), ve.float()
            coef = (yf * vf).sum(-1, keepdim=True) / (vf * vf).sum(-1, keepdim=True).clamp_min(1e-6)
            y = (yf - self.xsa_gate.float().view(1, 1, H, 1) * coef * vf).to(y.dtype)
        if gate is not None:
            g = torch.sigmoid(gate)
            if self._diag is not None:
                self._diag["gate_mean"] = g.float().mean().item()
            y = y * g
        if self._diag is not None:
            self._diag.update(attention_diagnostics(q, k, self.scale))
        return self.o_proj(y.reshape(B, T, H * D)), v_first


@torch.no_grad()
def attention_diagnostics(q: torch.Tensor, k: torch.Tensor, scale: float, max_tokens: int = 512) -> dict:
    """Max pre-softmax logit and first-token attention share on a short causal slice (diagnostic mode only)."""
    T = min(q.shape[1], max_tokens)
    qs = q[:1, :T].float().transpose(1, 2)
    ks = k[:1, :T].float().transpose(1, 2)
    if ks.shape[1] != qs.shape[1]:
        ks = ks.repeat_interleave(qs.shape[1] // ks.shape[1], dim=1)
    logits = (qs @ ks.transpose(-1, -2)) * scale
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    logits = logits.masked_fill(~mask, float("-inf"))
    probs = logits.softmax(-1)
    return {
        "max_logit": logits.masked_fill(~mask, float("-inf")).amax().item(),
        "sink_share": probs[..., 1:, 0].mean().item(),  # attention mass on position 0
    }


# ============================================================================ MLP
class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.kind = cfg.mlp_type
        d, ff = cfg.d_model, cfg.d_ff
        if self.kind == "swiglu":
            self.gate_up = nn.Linear(d, 2 * ff, bias=False)  # rows [gate; up]
        else:
            self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "swiglu":
            g, u = self.gate_up(x).chunk(2, dim=-1)
            return self.down(F.silu(g) * u)
        return self.down(F.relu(self.up(x)).square())


# ============================================================================ mixture of experts (off by default)
class _Expert(nn.Module):
    """One SwiGLU feed-forward expert, laid out as the dense MLP (gate_up rows [gate; up], then down)."""

    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate_up = nn.Linear(d, 2 * ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class _MoEAux:
    """The load-balancing terms of the current forward pass, one scalar per MoE layer (each a per-token mean that
    carries its gradient). LM.hidden empties it; LM.forward takes it and adds it to the training gradient only."""
    terms: list = []


def moe_aux_reset() -> None:
    _MoEAux.terms = []


def moe_aux_take() -> list:
    terms, _MoEAux.terms = _MoEAux.terms, []
    return terms


class MoE(nn.Module):
    """Router over cfg.moe_experts SwiGLU experts (top-k, dropless) plus an optional always-on shared expert.

    Each token's weights are the router's softmax over all experts, renormalized over its top k; the router runs in
    fp32 even under bf16 autocast (ST-MoE's selective precision: top-k and the z-loss see unrounded logits). Tokens are
    sorted by expert and each expert runs once on its slice (outside torch.compile: the slice sizes depend on the
    data); the k outputs are gathered back in token order and summed with their weights, with no atomic scatter in the
    forward (the backward of the two index_selects is an index_add). An expert with no tokens runs on an empty slice,
    so every parameter gets a (zero) gradient. In training with grad enabled, the layer records
    aux_coef * E * sum_i f_i P_i + z_coef * mean(logsumexp(logits)^2) for the trainer's gradient and accumulates
    per-expert assignment counts and the balance loss for the diagnostics pass.
    Not handled, because the 2027-01-02 runs do not use them (red team rt_check_moe_0102 m11): with activation
    checkpointing the recompute runs _routed again with grad on, doubling the counts (the shares stay right) and leaving
    a stray term in the holder until the next reset (no gradient effect); under DDP, broadcast_buffers would overwrite
    the accumulators on other ranks each step (use broadcast_buffers=False), and f_i is per rank; the class-level
    holder assumes one model's forward at a time (a teacher or EMA model would mix terms)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.E, self.k = cfg.moe_experts, cfg.moe_top_k
        self.aux_coef, self.z_coef = float(cfg.moe_aux_coef), float(cfg.moe_z_coef)
        self.router = nn.Linear(d, self.E, bias=False)
        self.experts = nn.ModuleList(_Expert(d, cfg.moe_d_ff) for _ in range(self.E))
        self.shared = _Expert(d, cfg.moe_shared_d_ff) if cfg.moe_shared_d_ff > 0 else None
        # training-time statistics since the last diagnostics pass (not saved: persistent=False)
        self.register_buffer("load_acc", torch.zeros(self.E), persistent=False)   # assignments per expert
        self.register_buffer("aux_acc", torch.zeros(3), persistent=False)         # sum balance loss, sum z, count
        self._diag: Optional[dict] = None

    def down_projections(self) -> list:
        downs = [e.down for e in self.experts]
        if self.shared is not None:
            downs.append(self.shared.down)
        return downs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self._routed(x)
        if self.shared is not None:
            y = y + self.shared(x)
        return y

    def route(self, xf: torch.Tensor):
        """Router logits (fp32) [N, E], probabilities [N, E], top-k expert ids [N, k] and their weights [N, k]."""
        with torch.autocast(xf.device.type, enabled=False):   # the router in fp32 (red team m5)
            logits = F.linear(xf.float(), self.router.weight.float())
        probs = torch.softmax(logits, dim=-1)
        topv, topi = probs.topk(self.k, dim=-1)
        return logits, probs, topi, topv / topv.sum(-1, keepdim=True)

    @torch.compiler.disable
    def _routed(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        xf = x.reshape(-1, shp[-1])
        N = xf.shape[0]
        logits, probs, topi, wts = self.route(xf)
        flat_e = topi.reshape(-1)                         # [N*k], token-major: slot j belongs to token j // k
        order = torch.argsort(flat_e, stable=True)        # slots sorted by expert
        counts = torch.bincount(flat_e, minlength=self.E)
        xs = xf.index_select(0, order // self.k)
        outs = [expert(part) for expert, part in zip(self.experts, torch.split(xs, counts.tolist()))]
        ys = torch.cat(outs, 0)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        y = (ys.index_select(0, inv).view(N, self.k, -1) * wts.unsqueeze(-1).to(ys.dtype)).sum(1)
        if self.training and torch.is_grad_enabled():
            f = counts.float() / (N * self.k)             # share of assignments per expert (no gradient)
            bal = self.E * (f * probs.mean(0)).sum()      # 1 when balanced
            z = torch.logsumexp(logits, dim=-1).pow(2).mean()
            _MoEAux.terms.append(self.aux_coef * bal + self.z_coef * z)
            with torch.no_grad():
                self.load_acc += counts.float()
                self.aux_acc += torch.stack([bal.detach(), z.detach(), torch.ones((), device=z.device)])
        if self._diag is not None:                        # diagnostics pass (eager, no grad)
            self._diag.update(self.diag_stats(probs, counts))
        return y.view(shp)

    @torch.no_grad()
    def diag_stats(self, probs: torch.Tensor, counts: torch.Tensor) -> dict:
        """Probe-batch routing (entropy, shares) and the training-time load and balance loss since the last pass,
        which it then resets."""
        p = probs.clamp_min(1e-12)
        share = counts.float() / counts.sum().clamp_min(1)
        out = {"moe_router_entropy": float(-(p * p.log()).sum(-1).mean()),
               "moe_probe_share_max": float(share.max()), "moe_probe_share_min": float(share.min())}
        tot = float(self.load_acc.sum())
        if tot > 0:
            ts = self.load_acc / tot
            out.update({"moe_train_share_max": float(ts.max()), "moe_train_share_min": float(ts.min()),
                        "moe_train_share_cv": float(ts.std(unbiased=False) / ts.mean()),
                        "moe_train_balance_loss": float(self.aux_acc[0] / self.aux_acc[2]),
                        "moe_train_router_z": float(self.aux_acc[1] / self.aux_acc[2])})
        self.load_acc.zero_()
        self.aux_acc.zero_()
        return out
