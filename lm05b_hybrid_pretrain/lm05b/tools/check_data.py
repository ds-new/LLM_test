"""Data gate before a training stage: how many times each source of a mix would be read for the stage's budget.

A source that is still being downloaded looks complete to the loader, which simply repeats it more often: on
2026-12-25 the web-code source had 0.31B of its 1.8B tokens, so a stage-1 start would have read it 11.4 times.
This check fails when a source has no meta.json or would be read more than --max_epochs times.

    python -m lm05b.tools.check_data --data configs/data/stage1_mix.yaml --train configs/train/a800x2_stage1.yaml
    python -m lm05b.tools.check_data --data configs/data/anneal_mix.yaml --tokens 6e9 --max_epochs 2.5
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from ..config import load_data_config, load_train_config


def source_tokens(path: str) -> int | None:
    meta_file = path if path.endswith(".json") else os.path.join(path, "meta.json")
    if not os.path.exists(meta_file):
        return None
    with open(meta_file) as f:
        meta = json.load(f)
    if "train_tokens" in meta:
        return int(meta["train_tokens"])
    return int(sum(int(e["n_tokens"]) for e in meta.get("train", [])))


def epochs_table(data_cfg, tokens: float) -> list[dict]:
    total_w = sum(s.weight for s in data_cfg.sources) or 1.0
    rows = []
    for s in data_cfg.sources:
        have = source_tokens(s.path)
        draw = tokens * s.weight / total_w
        rows.append({"source": s.name, "path": s.path, "weight": s.weight / total_w, "tokens_on_disk": have,
                     "tokens_drawn": draw, "epochs": (draw / have) if have else float("inf")})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--train", help="train config: its train_tokens is the budget")
    g.add_argument("--tokens", type=float, help="token budget of the stage")
    ap.add_argument("--max_epochs", type=float, default=2.5)
    ap.add_argument("--json", default=None, help="optional path for the table as JSON")
    args = ap.parse_args(argv)
    tokens = args.tokens if args.tokens else float(load_train_config(args.train).train_tokens)
    rows = epochs_table(load_data_config(args.data), tokens)
    bad = [r for r in rows if r["tokens_on_disk"] is None or r["epochs"] > args.max_epochs]
    print(f"[data] budget {tokens / 1e9:.2f}B tokens, limit {args.max_epochs:g} epochs per source")
    for r in rows:
        have = "missing" if r["tokens_on_disk"] is None else f"{r['tokens_on_disk'] / 1e9:.3f}B"
        flag = "  <-- FAIL" if r in bad else ""
        print(f"[data] {r['source']:<14} weight {r['weight']:.3f}  on disk {have:>9}  drawn {r['tokens_drawn'] / 1e9:.3f}B"
              f"  epochs {r['epochs']:.2f}{flag}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"tokens": tokens, "max_epochs": args.max_epochs, "rows": rows, "ok": not bad}, f, indent=2)
    if bad:
        print(f"[data] gate FAILED: {', '.join(r['source'] for r in bad)}")
        return 1
    print("[data] gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
