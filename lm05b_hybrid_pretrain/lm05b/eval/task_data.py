"""Local parquet copies of evaluation datasets, read in place of the Hugging Face Hub.

lm-eval loads each task's data with ``datasets.load_dataset(path=..., name=...)``. For a dataset with many
configs (cais/mmlu has 57 subjects), every config lists the repository through the Hub's /api route, which
hf-mirror rate-limits as a shared quota (HTTP 429): MMLU then spends many minutes in retries or fails.
``fetch`` downloads the few plain parquet files through direct resolve URLs instead and writes one folder per
config; ``redirect`` makes ``datasets.load_dataset`` read those folders for the repositories that have one,
and leaves every other dataset alone.

Layout: ROOT/<owner>__<name>/<config, or "default">/<split>.parquet; downloads are kept in ROOT/_downloads/.

cais/mmlu is split from its "all" config by the ``subject`` column. Each subject gets the same rows as its
own config; their order inside a subject follows "all", which matters only for runs with ``--limit``.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

SOURCES = {
    "cais/mmlu": {"files": {"test": "all/test-00000-of-00001.parquet",
                            "validation": "all/validation-00000-of-00001.parquet",
                            "dev": "all/dev-00000-of-00001.parquet"},
                  "split_by": "subject"},
}


def repo_dir(root, repo: str) -> Path:
    return Path(root) / repo.replace("/", "__")


def local_files(root, path, name) -> Optional[dict]:
    """{split: parquet file} of the local copy of (path, name) under root, or None."""
    if not root or not isinstance(path, str) or "/" not in path:
        return None
    d = repo_dir(root, path) / (name or "default")
    if not d.is_dir():
        return None
    files = {p.stem: str(p) for p in sorted(d.glob("*.parquet"))}
    return files or None


def covered(root) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name.replace("__", "/", 1) for p in root.iterdir() if p.is_dir() and "__" in p.name)


def redirect(root) -> list[str]:
    """Make datasets.load_dataset read root's local copies; returns the repositories that have one."""
    import datasets

    current = datasets.load_dataset
    orig = getattr(current, "_lm05b_orig", current)

    def load_dataset(path=None, name=None, *args, **kwargs):
        files = local_files(root, path, name)
        if files is None:
            return orig(path, name, *args, **kwargs)
        keep = {k: kwargs[k] for k in ("cache_dir", "download_mode") if kwargs.get(k) is not None}
        return orig("parquet", data_files=files, **keep)

    load_dataset._lm05b_orig = orig
    datasets.load_dataset = load_dataset
    return covered(root)


def fetch(root, repo: str, endpoint: Optional[str] = None, revision: str = "main") -> list[str]:
    """Download repo's parquet files by resolve URL and write its configs under root; returns the configs."""
    import pandas as pd

    from lm05b.data.fetch import fetch_url

    src = SOURCES[repo]
    endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    dl = Path(root) / "_downloads" / repo.replace("/", "__")
    dl.mkdir(parents=True, exist_ok=True)
    frames = {}
    for split, rel in src["files"].items():
        dst = dl / f"{split}.parquet"
        if not dst.exists():
            fetch_url(f"{endpoint}/datasets/{repo}/resolve/{revision}/{rel}", str(dst), None)
        frames[split] = pd.read_parquet(dst)
    key = src.get("split_by")
    configs = sorted(set().union(*(set(f[key]) for f in frames.values()))) if key else ["default"]
    for cfg in configs:
        d = repo_dir(root, repo) / cfg
        d.mkdir(parents=True, exist_ok=True)
        for split, df in frames.items():
            part = df[df[key] == cfg] if key else df
            tmp = d / f".{split}.parquet.tmp"
            part.reset_index(drop=True).to_parquet(tmp, index=False)
            os.replace(tmp, d / f"{split}.parquet")
    return configs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="/root/autodl-tmp/eval_data")
    ap.add_argument("--repos", default=",".join(SOURCES))
    ap.add_argument("--revision", default="main")
    args = ap.parse_args()
    for repo in [r for r in args.repos.split(",") if r]:
        configs = fetch(args.root, repo, revision=args.revision)
        print(f"[task_data] {repo}: {len(configs)} configs under {repo_dir(args.root, repo)}", flush=True)


if __name__ == "__main__":
    main()
