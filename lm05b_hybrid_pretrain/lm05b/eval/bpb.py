"""Stand-alone per-domain BPB evaluation of a checkpoint (tokenizer-invariant, special tokens excluded).

    python -m lm05b.eval.bpb --ckpt runs/x/ckpt/step_00010000 --data configs/data/stage1_mix.yaml --tokens 8388608
    python -m torch.distributed.run --standalone --nproc_per_node=8 -m lm05b.eval.bpb ...   (shards windows across GPUs)
"""
from __future__ import annotations

import argparse
import json

import torch

from ..config import load_data_config
from ..data.loader import token_byte_lengths
from ..train_utils import evaluate_bpb, load_model_from_checkpoint, print0, setup_distributed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokens", type=int, default=8_388_608, help="evaluated tokens per domain")
    ap.add_argument("--seq_len", type=int, default=4096)
    ap.add_argument("--micro_bsz", type=int, default=8)
    ap.add_argument("--out", default=None, help="optional json output path")
    args = ap.parse_args()
    rank, world, _, device = setup_distributed()
    model, cfg = load_model_from_checkpoint(args.ckpt)
    model.to(device)
    dcfg = load_data_config(args.data)
    tb = token_byte_lengths(dcfg.tokenizer, cfg.vocab_size)
    res = evaluate_bpb(model, [(v.name, v.path) for v in dcfg.val], args.seq_len, args.tokens, args.micro_bsz,
                       tb, device, rank, world)
    print0(json.dumps(res, indent=2))
    if args.out and rank == 0:
        with open(args.out, "w") as f:
            json.dump({"ckpt": args.ckpt, **res}, f, indent=2)


if __name__ == "__main__":
    main()
