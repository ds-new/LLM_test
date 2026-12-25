"""Streaming text readers for parquet / jsonl(.gz|.zst) / txt files."""
from __future__ import annotations

import glob
import gzip
import io
import json
import os
import re
from typing import Any, Iterator


def split_field(field: str) -> tuple[str, list]:
    """'rollout_results[0].text' -> ('rollout_results', [0, 'text']): a column plus list indexes / struct keys,
    for datasets that keep the text inside a nested record (e.g. FinePhrase's rephrased completions)."""
    m = re.match(r"^([^.\[]+)(.*)$", field)
    if not m:
        raise ValueError(f"bad field {field!r}")
    path: list = []
    for idx, key in re.findall(r"\[(\d+)\]|\.([^.\[]+)", m.group(2)):
        path.append(int(idx) if idx else key)
    return m.group(1), path


def dig(value: Any, path: list) -> Any:
    for p in path:
        if value is None:
            return None
        try:
            value = value[p]
        except (IndexError, KeyError, TypeError):
            return None
    return value


def expand(patterns: list[str]) -> list[str]:
    files: list[str] = []
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if not hits and os.path.isfile(pat):
            hits = [pat]
        files.extend(hits)
    if not files:
        raise FileNotFoundError(f"no files match {patterns}")
    return files


def iter_texts(path: str, text_field: str = "text", batch_rows: int = 1024, score_field: str | None = None,
               min_score: float | None = None) -> Iterator[str]:
    """Yields document texts. With score_field/min_score, keeps rows whose numeric score >= min_score
    (e.g. FineWeb-Edu `int_score >= 4` for the anneal slice). Scores are supported for parquet and jsonl."""
    lower = path.lower()
    col, sub = split_field(text_field)
    if lower.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        cols = [col] + ([score_field] if score_field else [])
        for batch in pf.iter_batches(batch_size=batch_rows, columns=cols):
            texts = batch.column(0).to_pylist()
            if sub:
                texts = [dig(t, sub) for t in texts]
            scores = batch.column(1).to_pylist() if score_field else [None] * len(texts)
            for t, sc in zip(texts, scores):
                if t and (min_score is None or (sc is not None and sc >= min_score)):
                    yield t
        return
    if lower.endswith(".arrow"):  # datasets.save_to_disk shards (Arrow IPC stream or file)
        import pyarrow as pa

        try:
            reader = pa.ipc.open_stream(pa.memory_map(path, "r"))
            batches = iter(reader)
        except pa.ArrowInvalid:
            f = pa.ipc.open_file(pa.memory_map(path, "r"))
            batches = (f.get_batch(i) for i in range(f.num_record_batches))
        for batch in batches:
            for t in batch.column(batch.schema.get_field_index(col)).to_pylist():
                t = dig(t, sub)
                if t:
                    yield t
        return
    if lower.endswith(".jsonl.zst") or lower.endswith(".json.zst"):
        import zstandard as zstd

        with open(path, "rb") as fh:
            stream = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
            for line in stream:
                if line.strip():
                    t = dig(json.loads(line).get(col), sub)
                    if t:
                        yield t
        return
    if lower.endswith((".jsonl", ".json", ".jsonl.gz", ".json.gz")):
        opener = gzip.open if lower.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    t = dig(rec.get(col), sub)
                    if t and (min_score is None or (rec.get(score_field) is not None and rec[score_field] >= min_score)):
                        yield t
        return
    if lower.endswith(".txt"):
        with open(path, "r", encoding="utf-8") as fh:
            buf = []
            for line in fh:  # blank line separates documents
                if line.strip():
                    buf.append(line)
                elif buf:
                    yield "".join(buf)
                    buf = []
            if buf:
                yield "".join(buf)
        return
    raise ValueError(f"unsupported file type: {path}")
