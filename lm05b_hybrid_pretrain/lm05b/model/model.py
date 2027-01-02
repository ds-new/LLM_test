"""The LM: embeddings -> [Block x n_layers] -> zero-centered final norm -> tied LM head.

Block (pre-norm, Qwen3.5 layout; optional Peri-LN output norms):
    x = x + [post_norm](Mixer(input_norm(x)))       Mixer = GatedDeltaNet (G) or GatedAttention (A)
    x = x + [post_norm](MLP(pre_mlp_norm(x)))       MLP = SwiGLU / relu2, or a mixture of experts (cfg.moe_experts > 0)

With a loop (cfg.loop_count > 1, off by default) the blocks run in cfg.block_order(): blocks loop_start..loop_end-1
repeat loop_count times with shared weights, and each pass after the first starts with x <- x + loop_gate[k-1] * e
(e = the hidden state entering the loop; the gates start at zero).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig
from .gdn import GatedDeltaNet, resolve_gdn_backend
from .layers import (MLP, GatedAttention, MoE, RMSNormGated, ZeroCenteredRMSNorm, _Expert, build_doc_context,
                     moe_aux_reset, moe_aux_take, resolve_attn_backend, set_doc_context)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int, kind: str, first_attn: bool):
        super().__init__()
        self.kind = kind
        d, eps = cfg.d_model, cfg.norm_eps
        self.input_norm = ZeroCenteredRMSNorm(d, eps)
        self.mixer = GatedAttention(cfg, layer_idx, first_attn) if kind == "A" else GatedDeltaNet(cfg, layer_idx)
        self.post_mixer_norm = ZeroCenteredRMSNorm(d, eps) if cfg.peri_ln else None
        self.pre_mlp_norm = ZeroCenteredRMSNorm(d, eps)
        self.mlp = MoE(cfg) if cfg.moe_experts > 0 else MLP(cfg)
        self.post_mlp_norm = ZeroCenteredRMSNorm(d, eps) if cfg.peri_ln else None

    def forward(self, x: torch.Tensor, v_first: Optional[torch.Tensor], pos_in_seg: torch.Tensor):
        h = self.input_norm(x)
        if self.kind == "A":
            h, v_first = self.mixer(h, v_first)
        else:
            h = self.mixer(h, pos_in_seg)
        if self.post_mixer_norm is not None:
            h = self.post_mixer_norm(h)
        x = x + h
        h = self.mlp(self.pre_mlp_norm(x))
        if self.post_mlp_norm is not None:
            h = self.post_mlp_norm(h)
        return x + h, v_first


def _ce_rows(logits: torch.Tensor, t: torch.Tensor, z_coef: float):
    """Elementwise half of the fused cross-entropy for one chunk: the loss sums and d(ce + z_coef*z)/dlogits.
    Compiled on CUDA into a few fused kernels; done eagerly in fp32 this is ~10 passes over [chunk, vocab]."""
    x = logits.float()
    m = x.amax(-1, keepdim=True)
    e = torch.exp(x - m)
    s = e.sum(-1, keepdim=True)
    lse = (m + torch.log(s)).squeeze(-1)
    vf = (t >= 0).float()
    tc = t.clamp_min(0)
    tgt = x.gather(1, tc.unsqueeze(1)).squeeze(1)
    coef = (1.0 + 2.0 * z_coef * lse) * vf
    onehot = (torch.arange(x.shape[1], device=x.device).unsqueeze(0) == tc.unsqueeze(1)).float()
    d = (e / s) * coef.unsqueeze(1) - onehot * vf.unsqueeze(1)
    return ((lse - tgt) * vf).sum(), (lse * lse * vf).sum(), (lse * vf).sum(), d.to(logits.dtype)


_CE_ROWS_COMPILED = None


def _ce_rows_fn(device: torch.device):
    global _CE_ROWS_COMPILED
    if device.type != "cuda":
        return _ce_rows
    if _CE_ROWS_COMPILED is None:
        _CE_ROWS_COMPILED = torch.compile(_ce_rows, dynamic=False)
    return _CE_ROWS_COMPILED


class _FusedLinearCE(torch.autograd.Function):
    """Chunked linear + cross-entropy whose forward also computes the gradients of h and w (Liger-style), so the
    backward neither recomputes the logits nor keeps them. Returns obj = ce + z_coef*z (differentiable) and the
    plain sums ce, z, lse (not differentiable)."""

    @staticmethod
    def forward(ctx, h, w, t, z_coef: float, chunk: int):
        low = torch.bfloat16 if h.is_cuda else h.dtype
        hb, wb = h.to(low), w.to(low)
        gh = torch.empty_like(hb)
        gw = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
        acc = torch.zeros(3, dtype=torch.float32, device=h.device)
        fn = _ce_rows_fn(h.device)
        for s in range(0, hb.shape[0], chunk):
            hs = hb[s:s + chunk]
            c, z, l, d = fn(hs @ wb.t(), t[s:s + chunk], z_coef)
            acc += torch.stack([c, z, l])
            gh[s:s + chunk] = d @ wb
            gw += (d.t() @ hs).float()
        ctx.save_for_backward(gh, gw)
        ctx.dtypes = (h.dtype, w.dtype)
        ce, z, lse = acc.unbind(0)
        ctx.mark_non_differentiable(ce, z, lse)
        return ce + z_coef * z, ce, z, lse

    @staticmethod
    def backward(ctx, g_obj, _g_ce, _g_z, _g_lse):
        gh, gw = ctx.saved_tensors
        hd, wd = ctx.dtypes
        return (gh * g_obj).to(hd), (gw * g_obj).to(wd), None, None, None


def _chunk_ce(h: torch.Tensor, w: torch.Tensor, t: torch.Tensor, want_z: bool):
    logits = F.linear(h, w).float()
    lse = torch.logsumexp(logits, dim=-1)
    valid = (t >= 0).float()
    tgt = logits.gather(1, t.clamp_min(0).unsqueeze(1)).squeeze(1)
    ce = ((lse - tgt) * valid).sum()
    z = ((lse * lse) * valid).sum() if want_z else torch.zeros((), device=h.device)
    return ce, z, (lse.detach() * valid).sum()


class LM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        kinds = cfg.layer_kinds()
        first_attn = kinds.index("A") if "A" in kinds else -1
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i, k, i == first_attn) for i, k in enumerate(kinds))
        self.final_norm = ZeroCenteredRMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # execution plan: (block index, tag); tag 0 marks the first block of the loop's first pass (e is taken there),
        # tag k >= 1 the first block of pass k (the gated re-injection), None everything else (all None without a loop)
        order = cfg.block_order()
        plan = [(i, None) for i in order]
        if cfg.loop_on():
            width = cfg.loop_end - cfg.loop_start
            for k in range(cfg.loop_count):
                plan[cfg.loop_start + k * width] = (cfg.loop_start, k)
        self._plan = plan
        self.loop_gate = (nn.Parameter(torch.zeros(cfg.loop_count - 1, cfg.d_model))
                          if cfg.loop_on() and cfg.loop_inject else None)
        self.activation_checkpointing = False
        self._resid_rms: Optional[list] = None
        self.init_weights()

    # ------------------------------------------------------------------ init
    @torch.no_grad()
    def init_weights(self):
        cfg = self.cfg
        std = cfg.init_std
        # residual branches per token: 2 per executed block (the loop's passes count; equal to n_layers without one)
        n_exec = len(cfg.block_order())
        out_std = {"scaled": std / math.sqrt(2 * n_exec), "zero": 0.0, "normal": std}[cfg.out_proj_init]
        nn.init.normal_(self.embed.weight, 0.0, std)
        for blk in self.blocks:
            for mod in blk.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.normal_(mod.weight, 0.0, std)
                elif isinstance(mod, ZeroCenteredRMSNorm):
                    mod.weight.zero_()
                elif isinstance(mod, RMSNormGated):
                    mod.weight.fill_(1.0)
            m = blk.mixer
            outp = m.o_proj if isinstance(m, GatedAttention) else m.out_proj
            downs = blk.mlp.down_projections() if isinstance(blk.mlp, MoE) else [blk.mlp.down]
            for lin in (outp, *downs):
                if out_std == 0.0:
                    lin.weight.zero_()
                else:
                    nn.init.normal_(lin.weight, 0.0, out_std)
            if isinstance(m, GatedDeltaNet):
                m.reset_gdn_parameters()
            for name in ("vr_logit", "xsa_gate"):
                if hasattr(m, name):
                    getattr(m, name).zero_()
        self.final_norm.weight.zero_()
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, 0.0, std)
        if self.loop_gate is not None:
            self.loop_gate.zero_()

    # ------------------------------------------------------------------ forward
    def head_weight(self) -> torch.Tensor:
        return self.embed.weight if self.lm_head is None else self.lm_head.weight

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        moe_aux_reset()   # MoE layers record this pass's load-balancing terms (nothing for a dense model)
        docs = build_doc_context(input_ids, self.cfg.sep_token_id)
        docs.attn_backend = resolve_attn_backend(self.cfg.attn_backend, input_ids.device)
        docs.gdn_backend = resolve_gdn_backend(self.cfg.gdn_backend, input_ids.device)
        if not getattr(self, "_backends_logged", False):
            self._backends_logged = True
            if int(os.environ.get("RANK", "0")) == 0:
                print(f"[model] attention backend {docs.attn_backend}, GDN backend {docs.gdn_backend}", flush=True)
        set_doc_context(docs)
        x = self.embed(input_ids)
        v_first = None
        e = None
        for i, tag in self._plan:
            if tag == 0:
                e = x
            elif tag is not None and self.loop_gate is not None:
                x = x + self.loop_gate[tag - 1].to(x.dtype) * e
            blk = self.blocks[i]
            if self.activation_checkpointing and self.training:
                x, v_first = checkpoint(blk, x, v_first, docs.pos_in_seg, use_reentrant=False)
            else:
                x, v_first = blk(x, v_first, docs.pos_in_seg)
            if self._resid_rms is not None:
                self._resid_rms.append(x.float().pow(2).mean().sqrt().item())
        return self.final_norm(x)

    def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor] = None, z_loss: float = 0.0):
        """With targets: returns dict(ce_sum, z_sum, lse_sum, n_tokens). Without: float logits [B,T,V]."""
        h = self.hidden(input_ids)
        w = self.head_weight()
        if targets is None:
            return F.linear(h, w).float()
        hf = h.reshape(-1, h.shape[-1])
        tf = targets.reshape(-1)
        n = hf.shape[0]
        step = self.cfg.ce_chunk_tokens
        if self.cfg.fused_ce and torch.is_grad_enabled() and (hf.requires_grad or w.requires_grad):
            # ce_sum carries the gradient of ce + z_loss*z (so the trainer's ce_sum + z_loss*z_sum has the right
            # gradient); z_sum and lse_sum carry none
            obj, ce, z, lse = _FusedLinearCE.apply(hf, w, tf, float(z_loss), step)
            if z_loss <= 0:
                z = torch.zeros_like(z)   # like the unfused path: z_sum is only reported when the z-loss is on
            return self._with_moe_aux({"ce_sum": obj - float(z_loss) * z, "z_sum": z, "lse_sum": lse,
                                       "n_tokens": (tf >= 0).sum()})
        ce = z = lse = None
        want_z = z_loss > 0
        for s in range(0, n, step):
            args = (hf[s:s + step], w, tf[s:s + step], want_z)
            if self.training and torch.is_grad_enabled():
                c, zz, l = checkpoint(_chunk_ce, *args, use_reentrant=False)
            else:
                c, zz, l = _chunk_ce(*args)
            ce = c if ce is None else ce + c
            z = zz if z is None else z + zz
            lse = l if lse is None else lse + l
        return self._with_moe_aux({"ce_sum": ce, "z_sum": z, "lse_sum": lse, "n_tokens": (tf >= 0).sum()})

    def _with_moe_aux(self, out: dict) -> dict:
        """Mixture of experts: the layers' load-balancing terms (per-token means) times the micro batch's tokens enter
        the gradient of ce_sum but not its value (as the fused path does with the z-loss), so the trainer's loss and
        its logged train/loss stay the cross-entropy; moe_aux_sum reports their value. A dense model has no terms and
        out is returned unchanged."""
        terms = moe_aux_take()
        if terms:
            aux_sum = torch.stack(terms).sum() * out["n_tokens"].to(torch.float32)
            out["ce_sum"] = out["ce_sum"] + (aux_sum - aux_sum.detach())
            out["moe_aux_sum"] = aux_sum.detach()
        return out

    @torch.no_grad()
    def token_nll(self, input_ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Per-token NLL (float32, 0 where target < 0), chunked over the vocab projection."""
        h = self.hidden(input_ids)
        w = self.head_weight()
        hf, tf = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
        out = torch.zeros(tf.shape[0], dtype=torch.float32, device=h.device)
        step = self.cfg.ce_chunk_tokens
        for s in range(0, hf.shape[0], step):
            logits = F.linear(hf[s:s + step], w).float()
            t = tf[s:s + step]
            nll = F.cross_entropy(logits, t.clamp_min(0), reduction="none")
            out[s:s + step] = nll * (t >= 0)
        return out.view_as(targets)

    # ------------------------------------------------------------------ utilities
    def compile_blocks(self, **kw):
        for blk in self.blocks:
            blk.compile(**kw)

    def num_params(self, exclude_embeddings: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if exclude_embeddings:
            n -= self.embed.weight.numel()
        return n

    def set_diagnostics(self, on: bool):
        for blk in self.blocks:
            blk.mixer._diag = {} if on else None
            if isinstance(blk.mlp, MoE):
                blk.mlp._diag = {} if on else None
        self._resid_rms = [] if on else None

    def collect_diagnostics(self) -> dict:
        out = {}
        for i, blk in enumerate(self.blocks):
            for k, v in (blk.mixer._diag or {}).items():
                out[f"diag/L{i:02d}_{blk.kind}/{k}"] = v
            if isinstance(blk.mlp, MoE):   # keys moe_*: routing on the probe batch, load since the last pass
                for k, v in (blk.mlp._diag or {}).items():
                    out[f"diag/L{i:02d}_{blk.kind}/{k}"] = v
        for i, v in enumerate(self._resid_rms or []):
            out[f"diag/resid_rms/L{i:02d}"] = v
        return out

    @torch.no_grad()
    def run_diagnostics(self, input_ids: torch.Tensor) -> dict:
        """Eager forward on a small batch, collecting gate / logit / sink / decay / residual statistics."""
        saved = [getattr(b, "_compiled_call_impl", None) for b in self.blocks]
        for b in self.blocks:
            b._compiled_call_impl = None  # run blocks eagerly so .item() calls do not touch compiled graphs
        was = self.training
        self.eval()
        try:
            self.set_diagnostics(True)
            logits = self.forward(input_ids)
            lse = torch.logsumexp(logits, dim=-1)
            out = self.collect_diagnostics()
            out["diag/logz_mean"] = lse.mean().item()
            out["diag/logit_absmax"] = logits.abs().max().item()
            emb = self.embed.weight.float()
            out["diag/embed_row_norm_mean"] = emb.norm(dim=1).mean().item()
        finally:
            self.set_diagnostics(False)
            for b, s in zip(self.blocks, saved):
                b._compiled_call_impl = s
            self.train(was)
        return out


# ============================================================================ optimizer metadata
@dataclass
class ParamSpec:
    opt: str                 # "muon" | "adamw"
    group: str               # label for logging / LR multipliers
    wd: bool
    blocks: Optional[tuple] = None   # ("rows"|"cols", [sizes]) partition for Muon; None = whole matrix


def param_specs(model: LM, muon_split: str = "head") -> dict[str, ParamSpec]:
    """Decide, for every parameter, which optimizer owns it and how Muon partitions it."""
    cfg = model.cfg
    per_head = muon_split == "head"
    specs: dict[str, ParamSpec] = {}

    def muon(name, group, blocks=None):
        specs[name] = ParamSpec("muon", group, True, blocks if per_head else None)

    for mname, mod in model.named_modules():
        pre = mname + "." if mname else ""
        if isinstance(mod, GatedAttention):
            H, Hkv, D = mod.H, mod.Hkv, mod.D
            qrows = [D] * (2 * H) if mod.gate_mode == "elementwise" else [D] * H
            muon(pre + "q_proj.weight", "attn_q", ("rows", qrows))
            muon(pre + "k_proj.weight", "attn_kv", ("rows", [D] * Hkv))
            muon(pre + "v_proj.weight", "attn_kv", ("rows", [D] * Hkv))
            muon(pre + "o_proj.weight", "attn_o", ("cols", [D] * H))
            if mod.gate_mode == "headwise":
                specs[pre + "g_proj.weight"] = ParamSpec("adamw", "gate", True)
            for s in ("vr_logit", "xsa_gate"):
                if hasattr(mod, s):
                    specs[pre + s] = ParamSpec("adamw", "scalar", False)
        elif isinstance(mod, GatedDeltaNet):
            rows = [mod.K] * mod.H * 2 + [mod.V] * mod.HV
            muon(pre + "in_proj_qkv.weight", "gdn_qkv", ("rows", rows))
            muon(pre + "in_proj_z.weight", "gdn_z", ("rows", [mod.V] * mod.HV))
            muon(pre + "out_proj.weight", "gdn_o", ("cols", [mod.V] * mod.HV))
            gates = ("in_proj_f_down", "in_proj_f_up") if mod.channel_decay else ("in_proj_a",)
            betas = ("in_proj_erase", "in_proj_write") if mod.channel_gates else ("in_proj_b",)
            for gname in gates + betas:
                specs[pre + gname + ".weight"] = ParamSpec("adamw", "gdn_gate", True)
            specs[pre + "conv_weight"] = ParamSpec("adamw", "gdn_conv", False)
            specs[pre + "A_log"] = ParamSpec("adamw", "gdn_scalar", False)
            specs[pre + "dt_bias"] = ParamSpec("adamw", "gdn_scalar", False)
        elif isinstance(mod, MLP):
            if mod.kind == "swiglu":
                ff = mod.gate_up.weight.shape[0] // 2
                muon(pre + "gate_up.weight", "mlp_in", ("rows", [ff, ff]))
            else:
                muon(pre + "up.weight", "mlp_in")
            muon(pre + "down.weight", "mlp_out")
        elif isinstance(mod, _Expert):   # routed and shared experts of a mixture of experts: the MLP's Muon groups
            ff = mod.gate_up.weight.shape[0] // 2
            muon(pre + "gate_up.weight", "mlp_in", ("rows", [ff, ff]))
            muon(pre + "down.weight", "mlp_out")
        elif isinstance(mod, MoE):
            specs[pre + "router.weight"] = ParamSpec("adamw", "moe_router", True)
        elif isinstance(mod, (ZeroCenteredRMSNorm, RMSNormGated)):
            specs[pre + "weight"] = ParamSpec("adamw", "norm", False)
    specs["embed.weight"] = ParamSpec("adamw", "embed", False)
    if model.lm_head is not None:
        specs["lm_head.weight"] = ParamSpec("adamw", "head", False)
    if model.loop_gate is not None:
        specs["loop_gate"] = ParamSpec("adamw", "scalar", False)

    names = {n for n, _ in model.named_parameters()}
    missing = names - set(specs)
    extra = set(specs) - names
    if missing or extra:
        raise RuntimeError(f"param_specs mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    return specs
