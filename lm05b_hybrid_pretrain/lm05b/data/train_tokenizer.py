"""Train a byte-level BPE tokenizer on a weighted sample of the pre-training mix, then audit fertility.

    python -m lm05b.data.train_tokenizer \
        --source "raw/fineweb-edu/*.parquet" 0.40 --source "raw/zh-edu/*.parquet" 0.30 \
        --source "raw/stack-edu/*.parquet" 0.15 --source "raw/finemath/*.parquet" 0.10 \
        --source "raw/wiki/*.parquet" 0.05 --sample_chars 6e9 --vocab_size 65536 --out tokenizer

Design (pretrain-index tokenizer-design-and-fertility-audit playbook):
  * Qwen2-style pre-tokenisation regex: single digits, contractions, letter runs (CJK runs merge inside BPE)
  * <|endoftext|> is id 0 and doubles as the document separator; 30 more specials reserved for post-training
  * vocab 65,536 so token ids fit in uint16 shards
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Iterator

from .readers import expand, iter_texts

PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
SPECIAL_TOKENS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>", "<think>", "</think>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
] + [f"<|reserved_{i}|>" for i in range(16)]


def weighted_sample(sources: list[tuple[str, float]], total_chars: float, text_field: str, max_doc_chars: int,
                    seed: int) -> Iterator[str]:
    rng = random.Random(seed)
    wsum = sum(w for _, w in sources)
    for pattern, w in sources:
        budget = total_chars * w / wsum
        files = expand([pattern])
        rng.shuffle(files)
        used = 0
        for f in files:
            for t in iter_texts(f, text_field):
                t = t[:max_doc_chars]
                used += len(t)
                yield t
                if used >= budget:
                    break
            if used >= budget:
                break
        print(f"[tokenizer] {pattern}: sampled {used/1e6:.1f}M chars (target {budget/1e6:.1f}M)")


def build_tokenizer(vocab_size: int):
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    return tok, trainer


def save_hf(tok, out: str, model_max_length: int = 1 << 20):
    from transformers import PreTrainedTokenizerFast

    os.makedirs(out, exist_ok=True)
    tok.save(os.path.join(out, "tokenizer.json"))
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|pad|>",
                                 additional_special_tokens=[t for t in SPECIAL_TOKENS if t not in ("<|endoftext|>", "<|pad|>")],
                                 model_max_length=model_max_length, clean_up_tokenization_spaces=False)
    hf.save_pretrained(out)
    return hf


def fertility_report(hf_tok, sources: list[tuple[str, float]], text_field: str, docs_per_source: int = 2000) -> dict:
    report = {}
    for pattern, _ in sources:
        files = expand([pattern])
        n_bytes = n_tok = n_doc = 0
        # audit on documents from the *last* file so they are unlikely to be in the training sample
        for t in iter_texts(files[-1], text_field):
            ids = hf_tok(t, add_special_tokens=False)["input_ids"]
            n_bytes += len(t.encode("utf-8"))
            n_tok += len(ids)
            n_doc += 1
            if n_doc >= docs_per_source:
                break
        report[pattern] = {"bytes_per_token": n_bytes / max(1, n_tok), "docs": n_doc, "tokens": n_tok}
        print(f"[fertility] {pattern}: {n_bytes / max(1, n_tok):.3f} bytes/token over {n_doc} docs")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", nargs=2, action="append", metavar=("GLOB", "WEIGHT"), required=True)
    ap.add_argument("--text_field", default="text")
    ap.add_argument("--sample_chars", type=float, default=6e9)
    ap.add_argument("--max_doc_chars", type=int, default=100_000)
    ap.add_argument("--vocab_size", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sources = [(g, float(w)) for g, w in args.source]
    tok, trainer = build_tokenizer(args.vocab_size)
    tok.train_from_iterator(weighted_sample(sources, args.sample_chars, args.text_field, args.max_doc_chars, args.seed),
                            trainer=trainer)
    assert tok.token_to_id("<|endoftext|>") == 0, "separator must be id 0"
    hf = save_hf(tok, args.out)
    rep = fertility_report(hf, sources, args.text_field)
    with open(os.path.join(args.out, "fertility.json"), "w") as f:
        json.dump({"vocab_size": tok.get_vocab_size(), "sources": rep}, f, indent=2)
    print(f"[tokenizer] saved {tok.get_vocab_size()} tokens to {args.out}")


if __name__ == "__main__":
    main()
