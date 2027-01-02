"""Parameter counts, training FLOPs per token, and wall-clock estimates.

    python -m lm05b.tools.flops configs/model/main_hybrid.yaml --tokens 50e9 --gpus 8 --mfu 0.40
"""
from __future__ import annotations

import argparse
import dataclasses

from ..config import ModelConfig, load_model_config


def executed_config(cfg: ModelConfig) -> ModelConfig:
    """Without a loop, cfg itself. With one, an unlooped config whose layers are the executed ones (the loop's passes
    written out), for counting FLOPs; its parameter count is not the model's (shared blocks count once there)."""
    if not cfg.loop_on():
        return cfg
    kinds = cfg.effective_kinds()
    return dataclasses.replace(cfg, n_layers=len(kinds), layer_pattern="".join(kinds), loop_start=0, loop_end=0,
                               loop_count=1)


def param_breakdown(cfg: ModelConfig) -> dict[str, int]:
    d, V = cfg.d_model, cfg.vocab_size
    kinds = cfg.layer_kinds()
    attn = gdn = 0
    q_out = cfg.n_heads * cfg.head_dim * (2 if cfg.attn_gate == "elementwise" else 1)
    attn_layer = d * q_out + 2 * d * cfg.n_kv_heads * cfg.head_dim + cfg.n_heads * cfg.head_dim * d
    attn_layer += (d * cfg.n_heads if cfg.attn_gate == "headwise" else 0) + (2 * cfg.head_dim if cfg.qk_norm else 0)
    kd, vd = cfg.gdn_n_heads * cfg.gdn_head_k_dim, cfg.gdn_n_v_heads * cfg.gdn_head_v_dim
    conv = 2 * kd + vd
    hv, hk, hvd = cfg.gdn_n_v_heads, cfg.gdn_head_k_dim, cfg.gdn_head_v_dim
    if cfg.gdn_decay == "channel":  # low-rank decay projection d -> head_v_dim -> HV*K, dt_bias per channel
        decay_proj, decay_bias = d * hvd + hvd * hv * hk, hv * hk
    else:
        decay_proj, decay_bias = d * hv, hv
    # beta projection d -> HV, or with gdn_gates=channel (Gated DeltaNet-2) the erase gate d -> HV*K and the write
    # gate d -> HV*V
    beta_proj = d * hv * hk + d * vd if cfg.gdn_gates == "channel" else d * hv
    gdn_layer = d * conv + d * vd + beta_proj + decay_proj + conv * cfg.gdn_conv_size + hv + decay_bias \
        + hvd + vd * d
    if cfg.moe_experts > 0:  # router + routed experts + shared expert; a token runs the router, k experts and the shared one
        E, k, eff, sff = cfg.moe_experts, cfg.moe_top_k, cfg.moe_d_ff, cfg.moe_shared_d_ff
        mlp_layer = d * E + 3 * d * (E * eff + sff)
        mlp_active_layer = d * E + 3 * d * (k * eff + sff)
    else:
        mlp_layer = (3 if cfg.mlp_type == "swiglu" else 2) * d * cfg.d_ff
        mlp_active_layer = mlp_layer
    norms_layer = d * (4 if cfg.peri_ln else 2)
    for k in kinds:
        if k == "A":
            attn += attn_layer
        else:
            gdn += gdn_layer
    mlp = mlp_layer * len(kinds)
    norms = norms_layer * len(kinds) + d
    emb = V * d
    head = 0 if cfg.tie_embeddings else V * d
    total = attn + gdn + mlp + norms + emb + head
    out = {"attention": attn, "gated_deltanet": gdn, "mlp": mlp, "norms": norms, "embedding": emb,
           "lm_head_untied": head, "total": total, "non_embedding": total - emb - head}
    if cfg.moe_experts > 0:  # the MLP parameters one token uses (FLOPs count these); only with a mixture of experts
        out["mlp_active"] = mlp_active_layer * len(kinds)
    if cfg.loop_on() and cfg.loop_inject:  # the re-injection gates (one d-vector per pass after the first)
        out["loop_gate"] = d * (cfg.loop_count - 1)
        out["total"] += out["loop_gate"]
        out["non_embedding"] += out["loop_gate"]
    return out


def flops_per_token(cfg: ModelConfig, seq_len: int) -> dict[str, float]:
    """Training FLOPs per token (forward + backward = 3x forward), counting the LM head matmul and, with a mixture of
    experts, only the MLP parameters a token runs (router, top-k experts, shared expert).
    Attention scores use the causal full-window convention (6*T*d_attn per layer); document masking only lowers it.
    A looped block counts once per pass (executed_config)."""
    cfg = executed_config(cfg)
    pb = param_breakdown(cfg)
    matmul = pb["attention"] + pb["gated_deltanet"] + pb.get("mlp_active", pb["mlp"]) + cfg.vocab_size * cfg.d_model
    kinds = cfg.layer_kinds()
    n_attn = kinds.count("A")
    n_gdn = kinds.count("G")
    attn_scores = 6.0 * n_attn * seq_len * cfg.n_heads * cfg.head_dim
    C = 64  # fla chunk size
    K, Vd, HV = cfg.gdn_head_k_dim, cfg.gdn_head_v_dim, cfg.gdn_n_v_heads
    gdn_core = 3.0 * n_gdn * HV * (4 * K * Vd + 2 * C * (2 * K + Vd))
    total = 6.0 * matmul + attn_scores + gdn_core
    return {"matmul": 6.0 * matmul, "attention_scores": attn_scores, "gdn_recurrence": gdn_core, "total": total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seq_len", type=int, default=4096)
    ap.add_argument("--tokens", type=float, default=50e9)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--mfu", type=float, default=0.40)
    ap.add_argument("--peak_tflops", type=float, default=312.0)
    args = ap.parse_args()
    cfg = load_model_config(args.config)
    pb = param_breakdown(cfg)
    fl = flops_per_token(cfg, args.seq_len)
    print(f"model {cfg.name}: layers={cfg.n_layers} pattern={cfg.layer_pattern} d={cfg.d_model}")
    for k, v in pb.items():
        print(f"  {k:>16}: {v / 1e6:9.2f} M")
    print(f"  train GFLOPs/token: {fl['total'] / 1e9:.3f} (matmul {fl['matmul'] / 1e9:.3f}, attn {fl['attention_scores'] / 1e9:.3f},"
          f" gdn {fl['gdn_recurrence'] / 1e9:.3f})")
    tps = args.peak_tflops * 1e12 * args.mfu / fl["total"]
    days = args.tokens / (tps * args.gpus) / 86400
    print(f"  at {args.mfu:.0%} MFU: {tps / 1e3:.1f}k tok/s/GPU; {args.tokens / 1e9:.0f}B tokens on {args.gpus} GPU(s): {days:.2f} days")
    print(f"  tokens/param (total): {args.tokens / pb['total']:.0f}")


if __name__ == "__main__":
    main()
