"""Checkpoint averaging (WSM / cooldown souping): uniform mean of the last K checkpoints of a run.

    python -m lm05b.tools.avg_ckpt --run /root/autodl-tmp/runs/main_hybrid_anneal --last 6 --out /root/autodl-tmp/runs/avg6
Always compare the averaged weights against the last single checkpoint with lm05b.eval.bpb before adopting them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import torch

from ..train_utils import list_checkpoints


def average(paths: list[str]) -> dict[str, torch.Tensor]:
    acc = None
    for p in paths:
        sd = torch.load(os.path.join(p, "model.pt"), map_location="cpu", weights_only=True)
        if acc is None:
            acc = {k: v.double().clone() for k, v in sd.items()}
        else:
            if sd.keys() != acc.keys():
                raise ValueError(f"parameter layout differs in {p}")
            for k, v in sd.items():
                acc[k] += v.double()
    return {k: (v / len(paths)).float() for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run directory; averages its last --last checkpoints")
    ap.add_argument("--last", type=int, default=4)
    ap.add_argument("--ckpts", nargs="*", default=[], help="explicit checkpoint directories instead of --run")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    paths = args.ckpts or list_checkpoints(args.run)[-args.last:]
    if len(paths) < 2:
        raise SystemExit("need at least two checkpoints")
    sd = average(paths)
    os.makedirs(args.out, exist_ok=True)
    torch.save(sd, os.path.join(args.out, "model.pt"))
    with open(os.path.join(paths[-1], "meta.json")) as f:
        meta = json.load(f)
    meta["averaged_from"] = [os.path.abspath(p) for p in paths]
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    open(os.path.join(args.out, "DONE"), "w").close()
    print(f"averaged {len(paths)} checkpoints -> {args.out}")


if __name__ == "__main__":
    main()
