"""Bits per byte on the raw text of the validation documents, the same procedure for lm05b and for any HF model.

The trainer's BPB (train_utils.evaluate_bpb) scores fixed windows of lm05b tokens, which a model with another
tokenizer cannot read. Here the validation documents of each domain are decoded back to text with the lm05b
tokenizer, and every model scores that same text with its own tokenizer: a document starts with the model's
end-of-text token and is scored left to right in windows of --ctx of the model's tokens with stride ctx/2, so
each token past the first window has at least ctx/2 tokens of context. BPB = total NLL in bits / total UTF-8 bytes
of the documents. Documents are taken in file order until --max_bytes per domain, so every model sees the same set.

    python -m lm05b.eval.bpb_text --ckpt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00028612 \
        --data configs/data/stage1_mix.yaml --out bpb_text.json
    python -m lm05b.eval.bpb_text --hf /root/autodl-tmp/models/pythia-410m/step19000 \
        --hf_tokenizer /root/autodl-tmp/models/pythia-410m/main --data configs/data/stage1_mix.yaml --out bpb_text.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..config import load_data_config


# ---------------------------------------------------------------------------- documents
def _cut_utf8(text: str, max_bytes: int) -> str:
    """The longest prefix of text whose UTF-8 encoding fits in max_bytes (never splits a character)."""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def val_documents(path: str, tokenizer_dir: str, max_bytes: float, max_doc_bytes: int = 0) -> list[str]:
    """Decoded validation documents of one source (its meta.json 'val' shards, split at the separator).

    max_doc_bytes > 0 keeps only the first max_doc_bytes of each document. Without it a few giant documents can
    dominate a domain: on 2026-12-25 three math documents (two spelled-out giant numbers, 1.04 MB and 0.13 MB of
    digits, and a 0.77 MB repetitive solutions manual) held 45% of the bytes of a 4.3 MB math sample."""
    from tokenizers import Tokenizer

    meta_file = path if path.endswith(".json") else os.path.join(path, "meta.json")
    with open(meta_file) as f:
        meta = json.load(f)
    tok = Tokenizer.from_file(os.path.join(tokenizer_dir, "tokenizer.json"))
    sep, dtype, base = int(meta["sep_token_id"]), np.dtype(meta["dtype"]), os.path.dirname(meta_file)
    docs, total = [], 0
    for m in meta["val"]:
        arr = np.memmap(os.path.join(base, m["file"]), dtype=dtype, mode="r", shape=(int(m["n_tokens"]),))
        cuts = np.flatnonzero(np.asarray(arr) == sep)
        bounds = list(cuts) + [len(arr)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            ids = np.asarray(arr[a + 1:b], dtype=np.int64).tolist()
            if not ids:
                continue
            text = tok.decode(ids, skip_special_tokens=False)
            if max_doc_bytes and max_doc_bytes > 0:
                text = _cut_utf8(text, int(max_doc_bytes))
            if not text.strip():
                continue
            docs.append(text)
            total += len(text.encode("utf-8"))
            if total >= max_bytes:
                return docs
    return docs


def doc_windows(ids: list[int], ctx: int, stride: int) -> list[tuple[list[int], list[int]]]:
    """(inputs, targets) windows over ids[0..T): ids[0] is the end-of-text token; each of ids[1:] is a target
    exactly once (targets already scored by an earlier window are -1)."""
    T = len(ids)
    out, scored_to = [], 1          # ids[1:scored_to] are scored
    begin = 0
    while scored_to < T:
        end = min(begin + ctx, T - 1)                # inputs ids[begin:end], targets ids[begin+1:end+1]
        inp = ids[begin:end]
        tgt = [ids[j] if j >= scored_to else -1 for j in range(begin + 1, end + 1)]
        out.append((inp, tgt))
        scored_to = end + 1
        begin += stride
        if begin + 1 >= T or end == T - 1:
            break
    return out


# ---------------------------------------------------------------------------- models
class NativeScorer:
    def __init__(self, ckpt: str, tokenizer_dir: str, device: torch.device, dtype=torch.bfloat16):
        from transformers import AutoTokenizer

        from ..train_utils import load_model_from_checkpoint

        self.model, self.cfg = load_model_from_checkpoint(ckpt)
        self.model.to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.eot = self.cfg.sep_token_id if self.cfg.sep_token_id >= 0 else self.tok.eos_token_id
        self.device, self.dtype = device, dtype
        self.name = os.path.abspath(ckpt)

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def nll(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            return self.model.token_nll(x, y).view_as(y).float()


def hf_dtype(path: str, dtype: str = "auto") -> torch.dtype:
    """The dtype to run a Hugging Face model in: "auto" takes the float16/bfloat16 it was saved in (its config's
    torch_dtype or dtype), else bfloat16. Pythia was trained in float16, and in bfloat16 it loses 4.3 points of
    LAMBADA accuracy (lm-eval 0.4.13 on pythia-410m, 2026-12-25: 0.5170 in fp16, 0.4739 in bf16)."""
    names = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16,
             "fp32": torch.float32, "float32": torch.float32}
    if dtype != "auto":
        return names[dtype]
    try:
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        saved = str(cfg.get("torch_dtype") or cfg.get("dtype") or "")
    except (OSError, ValueError):
        saved = ""
    return names.get(saved, torch.bfloat16) if saved in ("float16", "bfloat16") else torch.bfloat16


class HFScorer:
    def __init__(self, path: str, tokenizer_dir: str | None, device: torch.device, dtype="auto"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir or path)
        self.dtype = dtype if isinstance(dtype, torch.dtype) else hf_dtype(path, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=self.dtype).to(device).eval()
        self.eot = self.tok.eos_token_id
        self.device = device
        self.name = os.path.abspath(path)

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def nll(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = self.model(input_ids=x).logits.float()
        out = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.clamp_min(0).view(-1), reduction="none")
        return (out * (y.view(-1) >= 0)).view_as(y)


def score_documents(scorer, docs: list[str], ctx: int, stride: int, batch: int) -> dict:
    wins, nbytes, ntok = [], 0, 0
    for text in docs:
        ids = [scorer.eot] + scorer.encode(text)
        nbytes += len(text.encode("utf-8"))
        ntok += len(ids) - 1
        if len(ids) > 1:
            wins += doc_windows(ids, ctx, stride)
    order = sorted(range(len(wins)), key=lambda i: -len(wins[i][0]))
    total = 0.0
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        L = max(len(wins[i][0]) for i in idx)
        x = torch.full((len(idx), L), scorer.eot, dtype=torch.long)
        y = torch.full((len(idx), L), -1, dtype=torch.long)
        for r, i in enumerate(idx):
            inp, tgt = wins[i]
            x[r, :len(inp)] = torch.tensor(inp)
            y[r, :len(tgt)] = torch.tensor(tgt)
        nll = scorer.nll(x.to(scorer.device), y.to(scorer.device))
        total += float(nll.double().sum())
    return {"bpb": total / (math.log(2) * nbytes) if nbytes else float("nan"), "nll_nats": total, "bytes": nbytes,
            "tokens": ntok, "tokens_per_byte": ntok / nbytes if nbytes else float("nan"), "docs": len(docs),
            "windows": len(wins)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="lm05b checkpoint directory")
    g.add_argument("--hf", help="Hugging Face model directory")
    ap.add_argument("--hf_tokenizer", default=None, help="tokenizer directory for --hf (default: the model's)")
    ap.add_argument("--data", required=True, help="data config: its val domains and the lm05b tokenizer")
    ap.add_argument("--domains", default=None, help="comma-separated subset of the val domains")
    ap.add_argument("--max_bytes", type=float, default=4e6, help="UTF-8 bytes of documents per domain")
    ap.add_argument("--ctx", type=int, default=2048, help="window in the model's tokens")
    ap.add_argument("--stride", type=int, default=0, help="default ctx // 2")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_doc_bytes", type=int, default=32768,
                    help="score only the first N bytes of each document (0: whole documents)")
    ap.add_argument("--dtype", default="auto", help="for --hf: auto (as saved), bf16, fp16 or fp32")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dcfg = load_data_config(args.data)
    scorer = (NativeScorer(args.ckpt, dcfg.tokenizer, device) if args.ckpt
              else HFScorer(args.hf, args.hf_tokenizer, device, args.dtype))
    want = set(args.domains.split(",")) if args.domains else None
    res = {"model": scorer.name, "ctx": args.ctx, "stride": args.stride or args.ctx // 2, "max_bytes": args.max_bytes,
           "max_doc_bytes": args.max_doc_bytes, "dtype": str(getattr(scorer, "dtype", "bfloat16")), "domains": {}}
    for v in dcfg.val:
        if want and v.name not in want:
            continue
        t0 = time.time()
        docs = val_documents(v.path, dcfg.tokenizer, args.max_bytes, args.max_doc_bytes)
        r = score_documents(scorer, docs, args.ctx, args.stride or args.ctx // 2, args.batch)
        r["seconds"] = round(time.time() - t0, 1)
        res["domains"][v.name] = r
        print(f"[bpb_text] {v.name}: bpb {r['bpb']:.4f} over {r['docs']} docs, {r['bytes'] / 1e6:.2f} MB, "
              f"{r['tokens_per_byte']:.3f} tokens/byte, {r['seconds']:.0f}s", flush=True)
    bpbs = [r["bpb"] for r in res["domains"].values()]
    res["mean_bpb"] = sum(bpbs) / len(bpbs) if bpbs else float("nan")
    print(f"[bpb_text] mean {res['mean_bpb']:.4f}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
