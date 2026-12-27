import json
import os
import shutil
import sys

import numpy as np
import pytest

from lm05b.data import fetch
from lm05b.data.loader import TokenSource


@pytest.fixture()
def fake_hub(synth, tmp_path, monkeypatch):
    """A local stand-in for a dataset repo: 8 jsonl files under data/, served through patched list/download."""
    repo_root = tmp_path / "hub"
    srcs = [os.path.join(synth["raw_en"], "part0.jsonl"), os.path.join(synth["raw_zh"], "part0.jsonl"),
            os.path.join(synth["raw_en"], "part1.jsonl"), os.path.join(synth["raw_zh"], "part1.jsonl")]
    for i in range(8):
        dst = repo_root / "data" / f"part{i:02d}.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(srcs[i % 4], dst)
    downloads = []

    def list_files(repo, paths, revision=None):
        out = []
        for p in paths:
            for name in sorted(os.listdir(repo_root / p)):
                out.append(fetch.RemoteFile(f"{p}/{name}", os.path.getsize(repo_root / p / name)))
        return out

    def download_file(repo, rf, raw, revision=None, retries=1):
        local = os.path.join(fetch.repo_dir(raw, repo), rf.path)
        if fetch.is_local(local, rf):
            return local
        os.makedirs(os.path.dirname(local), exist_ok=True)
        shutil.copy(repo_root / rf.path, local)
        downloads.append(rf.path)
        return local

    monkeypatch.setattr(fetch, "list_files", list_files)
    monkeypatch.setattr(fetch, "download_file", download_file)
    size = os.path.getsize(repo_root / "data" / "part00.jsonl")
    return {"downloads": downloads, "file_bytes": size, "tmp": tmp_path}


def run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["fetch", *argv])
    fetch.main()


def args(synth, hub, out, target, *extra):
    return ["prepare", "--repo", "test/repo", "--path", "data", "--tokenizer", synth["tokenizer"], "--out", out,
            "--target_tokens", str(target), "--raw", str(hub["tmp"] / "raw"), "--val_docs", "100", "--workers", "2",
            "--batch_bytes", str(2.5 * hub["file_bytes"]), "--shard_tokens", "50000", "--min_free_gb", "0", *extra]


def test_streams_to_target_and_deletes_raw(synth, fake_hub, monkeypatch):
    out = str(fake_hub["tmp"] / "tok")
    run(monkeypatch, *args(synth, fake_hub, out, 3e5))
    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["train_tokens"] >= 3e5
    assert len(meta["inputs"]) < 8                       # stopped early, not the whole repo
    assert all(e["file"].startswith("part_0000/") for e in meta["val"]) and meta["val_tokens"] > 0
    src = TokenSource("x", out, 64)
    assert src.n_windows > 0 and src.window(src.n_windows - 1).shape == (65,)
    val = TokenSource("v", out, 64, split="val")
    assert val.window(0)[0] == 0                         # documents start with the separator
    raw_repo = fetch.repo_dir(str(fake_hub["tmp"] / "raw"), "test/repo")
    assert not os.path.exists(os.path.join(raw_repo, "data"))   # nothing raw left behind


def test_slice_skips_val_file_and_continues_alone(synth, fake_hub, monkeypatch):
    out, sl = str(fake_hub["tmp"] / "tok"), str(fake_hub["tmp"] / "tok_hq")
    run(monkeypatch, *args(synth, fake_hub, out, 2e5, "--slice", f"{sl}:int_score:4:2.5e5"))
    main, hq = json.load(open(os.path.join(out, "meta.json"))), json.load(open(os.path.join(sl, "meta.json")))
    assert "data/part00.jsonl" in main["inputs"] and "data/part00.jsonl" not in hq["inputs"]
    assert hq["train_tokens"] >= 2.5e5 and hq["val"] == []
    assert set(hq["inputs"]) - set(main["inputs"])       # kept downloading for the slice after the main target
    assert main["train_tokens"] < 1.6 * 2e5 + 2.5 * 150_000  # main stopped near its own target


def test_resume_raises_target_without_redoing_batches(synth, fake_hub, monkeypatch):
    out = str(fake_hub["tmp"] / "tok")
    run(monkeypatch, *args(synth, fake_hub, out, 1e5))
    first = list(fake_hub["downloads"])
    os.makedirs(os.path.join(out, "part_0099"))         # debris of an interrupted batch
    run(monkeypatch, *args(synth, fake_hub, out, 4e5))
    assert not os.path.exists(os.path.join(out, "part_0099"))
    again = fake_hub["downloads"][len(first):]
    assert again and not set(again) & set(first)         # only new files were fetched
    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["train_tokens"] >= 4e5
    assert len(meta["inputs"]) == len(set(meta["inputs"]))


def test_interleaves_paths(monkeypatch):
    class Api:
        def list_repo_tree(self, repo, path_in_repo=None, **kw):
            from huggingface_hub.hf_api import RepoFile

            n = 3 if path_in_repo == "a" else 1
            return [RepoFile(path=f"{path_in_repo}/{i}.parquet", size=10, oid="x") for i in range(n)]

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: Api())
    files = fetch.list_files("r", ["a", "b"])
    assert [f.path for f in files] == ["a/0.parquet", "b/0.parquet", "a/1.parquet", "a/2.parquet"]


def test_parallel_files_give_the_same_shards(synth, fake_hub, monkeypatch):
    seq, par = str(fake_hub["tmp"] / "tok_seq"), str(fake_hub["tmp"] / "tok_par")
    run(monkeypatch, *args(synth, fake_hub, seq, 3e5))
    run(monkeypatch, *args(synth, fake_hub, par, 3e5), "--parallel_files", "3")
    a, b = (json.load(open(os.path.join(d, "meta.json"))) for d in (seq, par))
    assert a["inputs"] == b["inputs"] and a["train_tokens"] == b["train_tokens"]


def test_download_batch_runs_files_at_once_in_order(monkeypatch):
    import threading
    import time

    live, peak, lock = [0], [0], threading.Lock()

    def slow(repo, rf, raw, revision=None):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        return rf.path

    monkeypatch.setattr(fetch, "download_file", slow)
    files = [fetch.RemoteFile(f"f{i}", 1) for i in range(6)]
    assert fetch.download_batch("r", files, "raw", None, parallel=3) == [f.path for f in files]
    assert peak[0] == 3
    assert fetch.download_batch("r", files, "raw", None, parallel=1) == [f.path for f in files]


def test_take_batch_respects_budget():
    fs = [fetch.RemoteFile(f"{i}", 10) for i in range(5)]
    assert len(fetch.take_batch(fs, 0, 25, 99)) == 2
    assert len(fetch.take_batch(fs, 4, 25, 99)) == 1
    assert len(fetch.take_batch(fs, 0, 1, 99)) == 1      # always at least one file
    assert len(fetch.take_batch([fetch.RemoteFile("x")] * 5, 0, 1, 3)) == 3   # no sizes: count cap


def test_sample_download_is_reused_then_removed(synth, fake_hub, monkeypatch):
    raw = str(fake_hub["tmp"] / "raw")
    run(monkeypatch, "download", "--repo", "test/repo", "--path", "data", "--raw", raw,
        "--max_bytes", str(2.5 * fake_hub["file_bytes"]))
    sampled = list(fake_hub["downloads"])
    assert len(sampled) == 2 and all(os.path.exists(os.path.join(fetch.repo_dir(raw, "test/repo"), p)) for p in sampled)
    out = str(fake_hub["tmp"] / "tok")
    run(monkeypatch, *args(synth, fake_hub, out, 1e5))
    assert not set(fake_hub["downloads"][2:]) & set(sampled)   # the sample files were not fetched again
    assert not os.path.exists(os.path.join(fetch.repo_dir(raw, "test/repo"), "data"))


def test_group_files_packs_small_files(tmp_path):
    from lm05b.data.prepare import group_files

    small = []
    for i in range(10):
        f = tmp_path / f"s{i:02d}.jsonl"
        f.write_bytes(b"x" * 100)
        small.append(str(f))
    groups = group_files(small, workers=2, max_group_bytes=1e9)
    assert len(groups) == 2 and sum(groups, []) == small          # order kept, every file once
    assert len(group_files(small, workers=1, max_group_bytes=250)) == 5    # capped by max_group_bytes
    assert len(group_files(small, workers=16)) == 10                          # never fewer groups than workers allow


def test_listing_falls_back_to_repo_info(monkeypatch):
    from types import SimpleNamespace

    class Api:
        def list_repo_tree(self, *a, **kw):
            raise RuntimeError("tree API not served")

        def dataset_info(self, repo, revision=None, files_metadata=False):
            sib = [SimpleNamespace(rfilename=n, size=5) for n in ("README.md", "a/1.parquet", "a/0.parquet", "b/0.parquet")]
            return SimpleNamespace(siblings=sib)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: Api())
    assert [f.path for f in fetch.list_files("r", ["a"])] == ["a/0.parquet", "a/1.parquet"]


# ---------------------------------------------------------------------------- ModelScope listing, range downloads
def test_modelscope_listing_pages_and_filters(monkeypatch):
    pages = {1: [{"Type": "tree", "Path": "3_4/sub", "Size": 0}] + [
                 {"Type": "blob", "Path": f"3_4/{i:06d}.parquet", "Size": 10 + i} for i in range(98, -1, -1)],
             2: [{"Type": "blob", "Path": "3_4/README.md", "Size": 5},
                 {"Type": "blob", "Path": "3_4/sub/x.jsonl", "Size": 7}]}
    seen = []

    def http_json(url, timeout=30):
        from urllib.parse import parse_qs, urlparse

        q = parse_qs(urlparse(url).query)
        seen.append((q["Root"][0], int(q["PageNumber"][0]), q["Recursive"][0]))
        return {"Code": 200, "Data": {"Files": pages[int(q["PageNumber"][0])]}}

    monkeypatch.setattr(fetch, "HUB", "modelscope")
    monkeypatch.setattr(fetch, "http_json", http_json)
    files = fetch.list_files("opencsg/Fineweb-Edu-Chinese-V2.1", ["3_4"])
    assert seen == [("3_4", 1, "True"), ("3_4", 2, "True")]           # paged until a short page
    assert [f.path for f in files[:2]] == ["3_4/000000.parquet", "3_4/000001.parquet"]
    assert files[-1].path == "3_4/sub/x.jsonl" and len(files) == 100   # blobs with data suffixes, sorted
    assert all(not f.path.endswith(".md") for f in files) and files[0].size == 10


def test_modelscope_listing_error_is_reported(monkeypatch):
    monkeypatch.setattr(fetch, "HUB", "modelscope")
    monkeypatch.setattr(fetch, "http_json", lambda url, timeout=30: {"Code": 10990601003, "Message": "dataset not found"})
    with pytest.raises(SystemExit, match="dataset not found"):
        fetch.list_files("nobody/none", ["data"])


def test_http_json_retries_timeouts(monkeypatch):
    calls = []

    def _open(url, headers=None, timeout=60):
        calls.append(url)
        if len(calls) < 3:
            raise TimeoutError("The read operation timed out")   # what ModelScope's tree API did on 2026-12-25
        return _Resp(b'{"Code": 200}', 200, 13, url)

    waits = []
    monkeypatch.setattr(fetch, "_open", _open)
    monkeypatch.setattr(fetch.time, "sleep", waits.append)
    assert fetch.http_json("https://ms.example/api?x=1") == {"Code": 200}
    assert len(calls) == 3 and waits == [5.0, 10.0]


def test_http_json_does_not_retry_not_found(monkeypatch):
    import urllib.error

    calls = []

    def _open(url, headers=None, timeout=60):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(fetch, "_open", _open)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    with pytest.raises(urllib.error.HTTPError):
        fetch.http_json("https://ms.example/api")
    assert len(calls) == 1
    assert fetch._transient(urllib.error.HTTPError("u", 503, "busy", {}, None))


class _Resp:
    def __init__(self, body: bytes, status: int, total: int, url: str, start: int = 0):
        self.body, self.status, self.pos, self.url = body, status, 0, url
        self.headers = {"Content-Range": f"bytes {start}-{start + len(body) - 1}/{total}"} if status == 206 else {}

    def read(self, n=-1):
        n = len(self.body) - self.pos if n is None or n < 0 else n
        out = self.body[self.pos:self.pos + n]
        self.pos += len(out)
        return out

    def geturl(self):
        return self.url

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _server(data: bytes, ranges=True, fail_once=None):
    """A fake HTTP server for fetch._open: byte ranges (206) or whole bodies (200); one range can fail once."""
    calls = []

    def _open(url, headers=None, timeout=60):
        rng = (headers or {}).get("Range")
        calls.append(rng)
        if rng and ranges:
            s, e = (int(x) for x in rng.split("=")[1].split("-"))
            if fail_once is not None and s == fail_once and calls.count(rng) == 1:
                raise ConnectionResetError("reset by peer")
            return _Resp(data[s:e + 1], 206, len(data), "https://cdn.example/f", s)
        return _Resp(data, 200, len(data), "https://cdn.example/f")

    return _open, calls


def test_range_download_assembles_and_retries(tmp_path, monkeypatch):
    data = np.random.default_rng(0).integers(0, 256, 1_000_003, dtype=np.uint8).tobytes()
    _open, calls = _server(data, fail_once=300_000)
    monkeypatch.setattr(fetch, "_open", _open)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    out = fetch.fetch_url("https://hub.example/f", str(tmp_path / "d" / "f.parquet"), len(data),
                          connections=4, chunk=100_000)
    assert open(out, "rb").read() == data and not os.path.exists(out + ".part")
    assert calls.count("bytes=300000-399999") == 2                     # the failed range was fetched again
    assert len([c for c in calls if c and c != "bytes=0-0"]) == 12     # 11 ranges + 1 retry


def test_download_streams_when_ranges_are_not_served(tmp_path, monkeypatch):
    data = b"abc" * 50_000
    _open, calls = _server(data, ranges=False)
    monkeypatch.setattr(fetch, "_open", _open)
    out = fetch.fetch_url("https://hub.example/f", str(tmp_path / "f.jsonl"), len(data), connections=8, chunk=1000)
    assert open(out, "rb").read() == data and calls == ["bytes=0-0", None]


def test_download_rejects_size_mismatch(tmp_path, monkeypatch):
    _open, _ = _server(b"x" * 5000)
    monkeypatch.setattr(fetch, "_open", _open)
    with pytest.raises(IOError, match="reports 5000 bytes"):
        fetch.fetch_url("https://hub.example/f", str(tmp_path / "f"), 4999, connections=2, chunk=1000)
    assert not os.listdir(tmp_path)


def test_file_urls(monkeypatch):
    monkeypatch.setattr(fetch, "HUB", "modelscope")
    u = fetch.file_url("HuggingFaceFW/fineweb-edu", "sample/100BT/000_00000.parquet")
    assert u.startswith("https://www.modelscope.cn/api/v1/datasets/HuggingFaceFW/fineweb-edu/repo?")
    assert "FilePath=sample%2F100BT%2F000_00000.parquet" in u and "Revision=master" in u
    monkeypatch.setattr(fetch, "HUB", "hf")
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com/")
    assert fetch.file_url("a/b", "data/x y.parquet") == "https://hf-mirror.com/datasets/a/b/resolve/main/data/x%20y.parquet"


def test_frozen_meta_keeps_a_fixed_shard_list(synth, fake_hub, monkeypatch):
    out = str(fake_hub["tmp"] / "tok")
    run(monkeypatch, *args(synth, fake_hub, out, 1e5))
    shutil.copy(os.path.join(out, "meta.json"), os.path.join(out, "meta_abl.json"))
    frozen = TokenSource("x", os.path.join(out, "meta_abl.json"), 64)
    run(monkeypatch, *args(synth, fake_hub, out, 3e5))               # the directory grows after the freeze
    grown = TokenSource("x", out, 64)
    assert grown.n_windows > frozen.n_windows > 0
    assert TokenSource("x", os.path.join(out, "meta_abl.json"), 64).n_windows == frozen.n_windows
    assert TokenSource("v", os.path.join(out, "meta_abl.json"), 64, split="val").n_windows > 0
