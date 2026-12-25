"""Tokenize raw documents into flat binary shards: every document is written as [<|endoftext|>] + tokens.

    python -m lm05b.data.prepare --tokenizer tokenizer --input "raw/fineweb-edu/**/*.parquet" \
        --out data/tok/fineweb_edu --val_docs 5000 --workers 32

Output directory:
    train_GGGGG_PPP.bin   uint16 (vocab <= 65536) or uint32 token ids; group GGGGG packs consecutive input files
                          (up to ~1 GB raw, one worker each), part PPP every --shard_tokens tokens
    val_00000.bin         the first --val_docs documents of the first input file
    meta.json             dtype, vocab, separator id, per-shard token / document / byte counts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time

import numpy as np

from .readers import expand, iter_texts

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_TOK = None


def _init_worker(tok_path: str, threads: int = 1):
    """Worker start (spawned, so no fork hazard): with threads > 1 the tokenizer's rayon pool encodes each batch
    on that many threads. A big parquet file is one job, so without this a lane tokenizes it on a single core."""
    global _TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if threads > 1 else "false"
    os.environ["RAYON_NUM_THREADS"] = str(max(1, threads))
    from tokenizers import Tokenizer

    _TOK = Tokenizer.from_file(os.path.join(tok_path, "tokenizer.json"))


def _flush(out_dir: str, name: str, buf: list[np.ndarray], dtype, n_docs: int, n_bytes: int) -> dict:
    arr = np.concatenate(buf).astype(dtype, copy=False)
    path = os.path.join(out_dir, name)
    tmp = path + ".tmp"
    arr.tofile(tmp)
    os.replace(tmp, path)
    return {"file": name, "n_tokens": int(arr.size), "n_docs": n_docs, "n_bytes": n_bytes}


def _process_file(job) -> list[dict]:
    """Tokenize one group of input files (consecutive, in order) into train_<group>_<part>.bin shards."""
    (file_idx, paths, out_dir, text_field, shard_tokens, val_docs, dtype_name, sep_id, min_chars, max_docs,
     score_field, min_score) = job
    if isinstance(paths, str):
        paths = [paths]
    dtype = np.dtype(dtype_name)
    metas: list[dict] = []
    buf: list[np.ndarray] = []
    buf_tokens = n_docs = n_bytes = part = 0
    val_buf: list[np.ndarray] = []
    val_left = val_docs if file_idx == 0 else 0
    val_docs_n = val_bytes = 0
    batch: list[str] = []

    def encode(texts):
        nonlocal buf_tokens, n_docs, n_bytes, part, val_left, val_docs_n, val_bytes
        encs = _TOK.encode_batch(texts, add_special_tokens=False)
        for t, e in zip(texts, encs):
            ids = np.empty(len(e.ids) + 1, dtype=np.int64)
            ids[0] = sep_id
            ids[1:] = e.ids
            nb = len(t.encode("utf-8"))
            if val_left > 0:
                val_buf.append(ids)
                val_left -= 1
                val_docs_n += 1
                val_bytes += nb
                continue
            buf.append(ids)
            buf_tokens += ids.size
            n_docs += 1
            n_bytes += nb
            if buf_tokens >= shard_tokens:
                metas.append(_flush(out_dir, f"train_{file_idx:05d}_{part:03d}.bin", buf, dtype, n_docs, n_bytes))
                buf.clear()
                buf_tokens = n_docs = n_bytes = 0
                part += 1

    for path in paths:
        seen = 0
        for text in iter_texts(path, text_field, score_field=score_field, min_score=min_score):
            if len(text) < min_chars:
                continue
            batch.append(text)
            seen += 1
            if len(batch) >= 512:
                encode(batch)
                batch = []
            if max_docs and seen >= max_docs:
                break
    if batch:
        encode(batch)
    if buf:
        metas.append(_flush(out_dir, f"train_{file_idx:05d}_{part:03d}.bin", buf, dtype, n_docs, n_bytes))
    if val_buf:
        m = _flush(out_dir, "val_00000.bin", val_buf, dtype, val_docs_n, val_bytes)
        m["split"] = "val"
        metas.append(m)
    return metas


def tokenizer_info(tokenizer: str) -> dict:
    """vocab size, separator id, shard dtype and a short hash of tokenizer.json."""
    from tokenizers import Tokenizer

    path = os.path.join(tokenizer, "tokenizer.json")
    tok = Tokenizer.from_file(path)
    vocab = tok.get_vocab_size()
    sep_id = tok.token_to_id("<|endoftext|>")
    if sep_id is None:
        raise SystemExit("tokenizer has no <|endoftext|> token")
    with open(path, "rb") as f:
        tok_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    return {"dtype": "uint16" if vocab <= 65536 else "uint32", "vocab_size": vocab, "sep_token_id": sep_id,
            "tokenizer_sha256_16": tok_hash}


def group_files(files: list[str], workers: int, max_group_bytes: float = 1e9) -> list[list[str]]:
    """Consecutive files packed into groups of up to ~max_group_bytes (but at least `workers` groups when the
    files allow), so thousands of small files do not become thousands of tiny shards (one open memmap each)."""
    sizes = [os.path.getsize(f) for f in files]
    target = min(max_group_bytes, max(1.0, sum(sizes) / max(1, workers)))
    groups: list[list[str]] = []
    cur, cur_bytes = [], 0
    for f, sz in zip(files, sizes):
        if cur and cur_bytes + sz > target:
            groups.append(cur)
            cur, cur_bytes = [], 0
        cur.append(f)
        cur_bytes += sz
    if cur:
        groups.append(cur)
    return groups


def prepare_files(files: list[str], tokenizer: str, out: str, *, text_field: str = "text",
                  shard_tokens: int = 250_000_000, val_docs: int = 5000, workers: int = 0, min_chars: int = 32,
                  max_docs_per_file: int = 0, score_field: str | None = None, min_score: float | None = None,
                  inputs: list[str] | None = None, threads_per_worker: int = 1) -> dict:
    """Tokenize `files` (one worker per file) into shards under `out`; writes and returns meta.json.
    meta.json is written last, so a directory without it is an interrupted run."""
    if not files:
        raise SystemExit("no input files")
    info = tokenizer_info(tokenizer)
    workers = max(1, min(workers or max(1, (os.cpu_count() or 2) - 1), len(files)))
    groups = group_files(files, workers)
    workers = min(workers, len(groups))
    os.makedirs(out, exist_ok=True)
    jobs = [(i, g, out, text_field, shard_tokens, val_docs, info["dtype"], info["sep_token_id"], min_chars,
             max_docs_per_file, score_field, min_score) for i, g in enumerate(groups)]
    t0 = time.time()
    shards: list[dict] = []
    n_done = 0
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(tokenizer, threads_per_worker)) as pool:
        for i, metas in enumerate(pool.imap(_process_file, jobs)):
            shards.extend(metas)
            n_done += len(groups[i])
            done = sum(m["n_tokens"] for m in shards)
            print(f"[prepare] {n_done}/{len(files)} files, {done / 1e9:.3f}B tokens, {time.time() - t0:.0f}s", flush=True)
    meta = {**info, "inputs": inputs if inputs is not None else list(files),
            "train": [m for m in shards if m.get("split") != "val"],
            "val": [m for m in shards if m.get("split") == "val"]}
    meta["train_tokens"] = sum(m["n_tokens"] for m in meta["train"])
    meta["val_tokens"] = sum(m["n_tokens"] for m in meta["val"])
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--input", nargs="+", required=True, help="glob(s) of parquet / jsonl / txt files")
    ap.add_argument("--text_field", default="text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard_tokens", type=int, default=250_000_000)
    ap.add_argument("--val_docs", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--min_chars", type=int, default=32)
    ap.add_argument("--tok_threads", type=int, default=1, help="tokenizer threads per worker")
    ap.add_argument("--max_docs_per_file", type=int, default=0)
    ap.add_argument("--skip_files", type=int, default=0,
                    help="skip the first K sorted files (e.g. 1 for a derived slice, so it never contains the "
                         "validation documents that the full source took from its first file)")
    ap.add_argument("--score_field", default=None, help="numeric quality field, e.g. int_score (FineWeb-Edu)")
    ap.add_argument("--min_score", type=float, default=None, help="keep rows with score_field >= min_score")
    args = ap.parse_args()

    files = expand(args.input)[args.skip_files:]
    if not files:
        raise SystemExit("no input files left after --skip_files")
    meta = prepare_files(files, args.tokenizer, args.out, text_field=args.text_field, shard_tokens=args.shard_tokens,
                         val_docs=args.val_docs, workers=args.workers, min_chars=args.min_chars,
                         max_docs_per_file=args.max_docs_per_file, score_field=args.score_field,
                         min_score=args.min_score, inputs=args.input, threads_per_worker=args.tok_threads)
    print(f"[prepare] done: train {meta['train_tokens'] / 1e9:.3f}B tokens, val {meta['val_tokens'] / 1e6:.2f}M tokens")


if __name__ == "__main__":
    main()
