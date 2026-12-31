"""Export an lm05b checkpoint to Hugging Face `Qwen3_5ForCausalLM` (model_type `qwen3_5_text`).

The exported folder loads with `AutoModelForCausalLM.from_pretrained(out_dir)` (transformers >= 4.57) and can be
served by engines that support the Qwen3.5 text architecture. Only configs where `ModelConfig.hf_compatible()` is
true can be exported (no Peri-LN / value residual / XSA / ReLU^2).

    python -m lm05b.tools.export_hf --ckpt runs/main/ckpt/step_00047684 --tokenizer tokenizer --out hf_export
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

from ..config import ModelConfig


def _mrope_section(n_freq: int) -> list[int]:
    if n_freq == 32:
        return [11, 11, 10]
    b = n_freq // 3
    return [n_freq - 2 * b, b, b]


def build_hf_config(cfg: ModelConfig, eos_token_id: int | None = None, pad_token_id: int | None = None):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    ok, problems = cfg.hf_compatible()
    if not ok:
        raise ValueError("Config is not HF Qwen3.5 compatible: " + "; ".join(problems))
    rot = int(cfg.head_dim * cfg.rope_fraction)
    layer_types = ["full_attention" if k == "A" else "linear_attention" for k in cfg.layer_kinds()]
    sep = cfg.sep_token_id if cfg.sep_token_id >= 0 else None
    return Qwen3_5TextConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.d_ff,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        hidden_act="silu",
        max_position_embeddings=max(cfg.max_seq_len, 4096),
        rms_norm_eps=cfg.norm_eps,
        tie_word_embeddings=cfg.tie_embeddings,
        rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta,
                         "partial_rotary_factor": cfg.rope_fraction,
                         "mrope_interleaved": True, "mrope_section": _mrope_section(rot // 2)},
        attention_bias=False,
        linear_conv_kernel_dim=cfg.gdn_conv_size,
        linear_key_head_dim=cfg.gdn_head_k_dim,
        linear_value_head_dim=cfg.gdn_head_v_dim,
        linear_num_key_heads=cfg.gdn_n_heads,
        linear_num_value_heads=cfg.gdn_n_v_heads,
        layer_types=layer_types,
        eos_token_id=eos_token_id if eos_token_id is not None else sep,
        pad_token_id=pad_token_id if pad_token_id is not None else sep,
        bos_token_id=None,
    )


def convert_state_dict(sd: dict[str, torch.Tensor], cfg: ModelConfig) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {"model.embed_tokens.weight": sd["embed.weight"],
                                    "model.norm.weight": sd["final_norm.weight"]}
    if cfg.tie_embeddings:
        out["lm_head.weight"] = sd["embed.weight"]
    else:
        out["lm_head.weight"] = sd["lm_head.weight"]
    for i, kind in enumerate(cfg.layer_kinds()):
        src, dst = f"blocks.{i}.", f"model.layers.{i}."
        out[dst + "input_layernorm.weight"] = sd[src + "input_norm.weight"]
        out[dst + "post_attention_layernorm.weight"] = sd[src + "pre_mlp_norm.weight"]
        gu = sd[src + "mlp.gate_up.weight"]
        ff = gu.shape[0] // 2
        out[dst + "mlp.gate_proj.weight"] = gu[:ff]
        out[dst + "mlp.up_proj.weight"] = gu[ff:]
        out[dst + "mlp.down_proj.weight"] = sd[src + "mlp.down.weight"]
        if kind == "A":
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                out[dst + f"self_attn.{n}.weight"] = sd[src + f"mixer.{n}.weight"]
            out[dst + "self_attn.q_norm.weight"] = sd[src + "mixer.q_norm.weight"]
            out[dst + "self_attn.k_norm.weight"] = sd[src + "mixer.k_norm.weight"]
        else:
            m = src + "mixer."
            la = dst + "linear_attn."
            for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                out[la + f"{n}.weight"] = sd[m + f"{n}.weight"]
            out[la + "conv1d.weight"] = sd[m + "conv_weight"]
            a_log = sd[m + "A_log"]
            if cfg.gdn_a_max > 0:  # same cap as the training forward (lm05b.model.gdn)
                a_log = a_log.clamp(max=math.log(cfg.gdn_a_max))
            out[la + "A_log"] = a_log
            out[la + "dt_bias"] = sd[m + "dt_bias"]
            out[la + "norm.weight"] = sd[m + "norm.weight"]
    return {k: v.detach().clone().contiguous() for k, v in out.items()}


def import_hf_state_dict(hf_sd: dict[str, torch.Tensor], cfg: ModelConfig) -> dict[str, torch.Tensor]:
    """Inverse mapping (e.g. to continue-pretrain an official Qwen3.5 text checkpoint with this trainer)."""
    sd = {"embed.weight": hf_sd["model.embed_tokens.weight"], "final_norm.weight": hf_sd["model.norm.weight"]}
    if not cfg.tie_embeddings:
        sd["lm_head.weight"] = hf_sd["lm_head.weight"]
    for i, kind in enumerate(cfg.layer_kinds()):
        src, dst = f"model.layers.{i}.", f"blocks.{i}."
        sd[dst + "input_norm.weight"] = hf_sd[src + "input_layernorm.weight"]
        sd[dst + "pre_mlp_norm.weight"] = hf_sd[src + "post_attention_layernorm.weight"]
        sd[dst + "mlp.gate_up.weight"] = torch.cat([hf_sd[src + "mlp.gate_proj.weight"], hf_sd[src + "mlp.up_proj.weight"]])
        sd[dst + "mlp.down.weight"] = hf_sd[src + "mlp.down_proj.weight"]
        if kind == "A":
            for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
                sd[dst + f"mixer.{n}.weight"] = hf_sd[src + f"self_attn.{n}.weight"]
        else:
            la = src + "linear_attn."
            for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "norm"):
                sd[dst + f"mixer.{n}.weight"] = hf_sd[la + f"{n}.weight"]
            sd[dst + "mixer.conv_weight"] = hf_sd[la + "conv1d.weight"]
            sd[dst + "mixer.A_log"] = hf_sd[la + "A_log"]
            sd[dst + "mixer.dt_bias"] = hf_sd[la + "dt_bias"]
    return sd


def to_hf_model(model, cfg: ModelConfig, dtype=torch.float32):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    hf_cfg = build_hf_config(cfg)
    hf_cfg._attn_implementation = "eager"
    hf = Qwen3_5ForCausalLM(hf_cfg).to(dtype)
    missing, unexpected = hf.load_state_dict(convert_state_dict(model.state_dict(), cfg), strict=False)
    missing = [k for k in missing if not (cfg.tie_embeddings and k == "lm_head.weight")]
    if missing or unexpected:
        raise RuntimeError(f"HF load mismatch: missing={missing} unexpected={unexpected}")
    if cfg.tie_embeddings:
        hf.tie_weights()
    return hf.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint directory (contains model.pt and meta.json)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--verify", action="store_true", help="compare logits with the native model on random tokens")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from ..model.model import LM
    from ..train_utils import load_model_from_checkpoint

    model, cfg = load_model_from_checkpoint(args.ckpt, map_location="cpu")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    hf = to_hf_model(model, cfg, dtype=torch.float32)
    if args.verify:
        torch.manual_seed(0)
        ids = torch.randint(1, cfg.vocab_size, (1, 256))
        ids[0, 0] = max(cfg.sep_token_id, 0)
        cfg_backup = (cfg.attn_backend, cfg.gdn_backend)
        with torch.no_grad():
            ours = model.float().eval()(ids)
            theirs = hf(input_ids=ids).logits.float()
        diff = (ours - theirs).abs().max().item()
        print(f"max |logit diff| ours vs HF = {diff:.3e}")
        if diff > 1e-3:
            raise SystemExit("verification failed")
    hf = hf.to(getattr(torch, args.dtype))
    os.makedirs(args.out, exist_ok=True)
    hf.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "lm05b_export.json"), "w") as f:
        json.dump({"source_checkpoint": os.path.abspath(args.ckpt)}, f, indent=2)
    print(f"exported to {args.out}")


if __name__ == "__main__":
    main()
