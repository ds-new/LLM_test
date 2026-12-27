"""Quick qualitative sampling from a checkpoint (no KV cache; for spot checks only).

    python -m lm05b.eval.generate --ckpt runs/x/ckpt/step_00010000 --tokenizer tokenizer --prompt "光合作用是"
"""
from __future__ import annotations

import argparse

import torch

from ..train_utils import load_model_from_checkpoint


@torch.no_grad()
def sample(model, ids: list[int], max_new: int, temperature: float, top_p: float, stop_id: int, device) -> list[int]:
    out = []
    for _ in range(max_new):
        x = torch.tensor([ids + out], device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)[0, -1].float()
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            sp, si = probs.sort(descending=True)
            keep = sp.cumsum(0) - sp < top_p
            sp = sp * keep
            nxt = int(si[torch.multinomial(sp / sp.sum(), 1)])
        if nxt == stop_id:
            break
        out.append(nxt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", action="append", required=True)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_checkpoint(args.ckpt)
    model.to(dev).eval()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    sep = cfg.sep_token_id
    for p in args.prompt:
        ids = [sep] + tok(p, add_special_tokens=False)["input_ids"]
        gen = sample(model, ids, args.max_new, args.temperature, args.top_p, sep, dev)
        print("=" * 80)
        print(p + tok.decode(gen))


if __name__ == "__main__":
    main()
