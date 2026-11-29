#!/usr/bin/env python3
"""torch_dist (Megatron, as saved by slime) -> HF safetensors, CPU only.

Thin wrapper around slime's own tools/convert_torch_dist_to_hf.py (same loader, same planner, same
`convert_to_hf` name/qkv mapping, same `save_tensors`, same `copy_assets`). The only difference: our
checkpoints were written by megatron-core 0.20, which stores `run_config.yaml` + `metadata.json` instead
of the `common.pt` (with `args`) that the stock tool reads (`torch.load(common.pt)["args"]`), so the stock
tool fails on them. The model-shape args the converter needs (num_layers, hidden_size, heads, query
groups, kv_channels, vocab_size, ...) are taken from the HF config of --origin-hf-dir and cross-checked
against run_config.yaml when it has the same keys.

  CUDA_VISIBLE_DEVICES= python dist2hf.py --input-dir .../dist/iter_0000029 \
      --output-dir /root/autodl-tmp/arl/evalkit/tmp/A_it29_hf --origin-hf-dir .../Qwen3-4B-Instruct-2507
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import types


def load_tool(slime_dir):
    path = os.path.join(slime_dir, "tools", "convert_torch_dist_to_hf.py")
    spec = importlib.util.spec_from_file_location("slime_convert_torch_dist_to_hf", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def args_from_hf(origin_hf_dir):
    c = json.load(open(os.path.join(origin_hf_dir, "config.json")))
    return types.SimpleNamespace(
        num_layers=c["num_hidden_layers"], hidden_size=c["hidden_size"], num_attention_heads=c["num_attention_heads"],
        num_query_groups=c.get("num_key_value_heads", c["num_attention_heads"]),
        kv_channels=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
        vocab_size=c["vocab_size"], ffn_hidden_size=c.get("intermediate_size"),
        q_lora_rank=None, num_experts=None, tie_word_embeddings=c.get("tie_word_embeddings", False),
    ), c


def cross_check(ns, run_config_path):
    """Compare with the scalar keys of run_config.yaml (any nesting); returns list of mismatches."""
    if not os.path.exists(run_config_path):
        return ["run_config.yaml missing (not checked)"]
    keys = {"num_layers", "hidden_size", "num_attention_heads", "num_query_groups", "kv_channels", "vocab_size",
            "padded_vocab_size", "ffn_hidden_size", "untie_embeddings_and_output_weights",
            "share_embeddings_and_output_weights"}
    found = {}
    for line in open(run_config_path):
        m = re.match(r"^\s*([a-z_]+):\s*(\S+)\s*$", line)
        if m and m.group(1) in keys and m.group(1) not in found:
            found[m.group(1)] = m.group(2)
    bad = []
    for k in ("num_layers", "hidden_size", "num_attention_heads", "num_query_groups", "kv_channels", "vocab_size",
              "ffn_hidden_size"):
        if k in found and found[k] not in ("null",) and str(getattr(ns, k)) != found[k]:
            bad.append(f"{k}: hf={getattr(ns, k)} run_config={found[k]}")
    if "padded_vocab_size" in found and found["padded_vocab_size"] != str(ns.vocab_size):
        print(f"note: padded_vocab_size={found['padded_vocab_size']} vocab_size={ns.vocab_size} (padding removed)")
    print("run_config.yaml keys seen:", found)
    return bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--origin-hf-dir", required=True)
    p.add_argument("--slime-dir", default=os.environ.get("SLIME_DIR", "/root/arl_env/src/slime"))
    p.add_argument("--chunk-size", type=int, default=5 * 1024**3)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if os.path.exists(a.output_dir) and not a.force:
        raise SystemExit(f"output exists: {a.output_dir} (use --force)")

    tool = load_tool(a.slime_dir)
    import torch
    import torch.distributed.checkpoint as dist_cp

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    ns, hfc = args_from_hf(a.origin_hf_dir)
    common = os.path.join(a.input_dir, "common.pt")
    if os.path.exists(common):  # old-style checkpoint: use exactly what the stock tool uses
        ns = torch.load(common, weights_only=False)["args"]
        print("using args from common.pt")
    else:
        bad = cross_check(ns, os.path.join(a.input_dir, "run_config.yaml"))
        if bad and not bad[0].startswith("run_config.yaml missing"):
            raise SystemExit("HF config disagrees with run_config.yaml: " + "; ".join(bad))
    model_name = hfc.get("architectures", ["qwen3"])[0].lower()  # e.g. qwen3forcausallm -> qwen3 branch

    t = time.time()
    state_dict = {}
    dist_cp.state_dict_loader._load_state_dict(
        state_dict, storage_reader=tool.WrappedStorageReader(a.input_dir),
        planner=tool.EmptyStateDictLoadPlanner(), no_dist=True)
    non_tensor = [k for k, v in state_dict.items() if not torch.is_tensor(v)]
    for k in non_tensor:
        state_dict.pop(k)
    print(f"loaded {len(state_dict)} tensors in {time.time() - t:.1f}s; dropped non-tensor keys: {non_tensor[:10]}")
    tool.save_tensors(ns, model_name, state_dict, a.output_dir, a.chunk_size, ns.vocab_size, None)
    tool.copy_assets(a.origin_hf_dir, a.output_dir)
    print(f"done in {time.time() - t:.1f}s -> {a.output_dir}")


if __name__ == "__main__":
    main()
