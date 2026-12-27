"""Mark a checkpoint KEEP so checkpoint retention never prunes it or strips its optim.pt.

The last stage-1 checkpoint is the branch point of the anneal and the place to continue the stable phase from
later (more tokens without retraining): scripts/launch_stage1.sh marks it when the stage finishes.

    python -m lm05b.tools.keep_ckpt --train configs/train/a800x2_stage1.yaml      # newest checkpoint of that run
    python -m lm05b.tools.keep_ckpt --ckpt /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022889
"""
from __future__ import annotations

import argparse
import os
import time

from ..config import load_train_config
from ..train_utils import is_kept, list_checkpoints, resumable


def mark(path: str, note: str = "") -> str:
    if not os.path.exists(os.path.join(path, "DONE")):
        raise SystemExit(f"{path} is not a complete checkpoint (no DONE marker)")
    with open(os.path.join(path, "KEEP"), "w") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {note}".strip() + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="checkpoint directory to mark")
    g.add_argument("--train", help="train config: mark the newest checkpoint of <out_dir>/<run_name>")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)
    if args.ckpt:
        path = args.ckpt
    else:
        t = load_train_config(args.train)
        ckpts = list_checkpoints(os.path.join(t.out_dir, t.run_name))
        if not ckpts:
            raise SystemExit(f"no checkpoints under {os.path.join(t.out_dir, t.run_name)}")
        path = ckpts[-1]
    mark(path, args.note)
    print(f"[keep] {path} marked KEEP (resumable: {resumable(path)}, kept: {is_kept(path)})")


if __name__ == "__main__":
    main()
