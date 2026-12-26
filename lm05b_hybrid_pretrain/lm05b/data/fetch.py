"""Stream a dataset repo (Hugging Face or ModelScope) into token shards with a bounded disk footprint.

The repo's files are listed once, then processed in batches: download a batch, tokenize it into
<out>/part_NNNN, delete the raw files, and stop once --target_tokens is reached. Optional slices (for example
FineWeb-Edu int_score >= 4 for the anneal mix) are tokenized from the same downloads into their own directory;
after the main target is met, batches keep coming for the slices alone until each reaches its own target.

    python -m lm05b.data.fetch prepare --hub modelscope --repo HuggingFaceFW/fineweb-edu --path sample/100BT \
        --tokenizer /root/autodl-tmp/tokenizer --out /root/autodl-tmp/data/tok/fineweb_edu --target_tokens 5e9 \
        --slice /root/autodl-tmp/data/tok/fineweb_edu_score4:int_score:4:0.9e9

    # a raw sample (for example to train the tokenizer); `prepare` later reuses and deletes these files
    python -m lm05b.data.fetch download --repo HuggingFaceFW/fineweb-edu --path sample/100BT --max_bytes 2.2e9

Raw files live under <raw>/<owner>__<name>/<path in repo>. Each output directory gets a merged meta.json after
every batch (shards listed as part_NNNN/train_*.bin), so a partial run is usable, and progress.json (with the
file list), so a rerun resumes after the last finished batch. The first file of the first batch supplies the
validation documents (--val_docs); slices skip that file so validation text never reaches them. With several
--path values the files are interleaved round-robin (for example zh and en Wikipedia).

Hubs: --hub hf uses $HF_ENDPOINT (for example https://hf-mirror.com); --hub modelscope uses www.modelscope.cn,
which mirrors most of these datasets under the same repo ids. Files are fetched with parallel HTTP range requests
(--connections), which matters when a CDN throttles each connection, and verified against the listed size;
--parallel_files fetches several files of a batch at once, for a mirror that is slow per file.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import queue
import shutil
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from .prepare import prepare_files
from .readers import split_field

SUFFIXES = (".parquet", ".arrow", ".jsonl", ".jsonl.gz", ".jsonl.zst", ".json.gz", ".json.zst", ".txt")
HUB = os.environ.get("LM05B_HUB", "hf")              # hf ($HF_ENDPOINT) | modelscope; set by --hub
CONNECTIONS = int(os.environ.get("LM05B_CONNECTIONS", "8"))
MS_ENDPOINT = os.environ.get("MODELSCOPE_DOMAIN", "https://www.modelscope.cn").rstrip("/")
CHUNK = 32 << 20                                      # bytes per range request
UA = "lm05b-fetch/1.1"


@dataclass
class RemoteFile:
    path: str
    size: int | None = None


@dataclass
class Output:
    """One output directory: the main source or a score-filtered slice of it."""
    out: str
    target: float
    score_field: str | None = None
    min_score: float | None = None
    parts: list = field(default_factory=list)
    inputs: list = field(default_factory=list)
    tokens: int = 0
    nbytes: int = 0
    batches_seen: int = 0

    @property
    def done(self) -> bool:
        return self.tokens >= self.target

    def state(self) -> dict:
        return {"parts": self.parts, "inputs": self.inputs, "tokens": self.tokens, "bytes": self.nbytes,
                "batches_seen": self.batches_seen}

    def load(self, st: dict):
        self.parts, self.inputs = st.get("parts", []), st.get("inputs", [])
        self.tokens, self.nbytes, self.batches_seen = st.get("tokens", 0), st.get("bytes", 0), st.get("batches_seen", 0)

    def bytes_needed(self) -> float | None:
        """Raw bytes still needed at the yield observed so far (None before the first tokens)."""
        if self.done or not self.tokens or not self.nbytes:
            return None
        return (self.target - self.tokens) / (self.tokens / self.nbytes) * 1.05


def repo_dir(raw: str, repo: str) -> str:
    return os.path.join(raw, repo.replace("/", "__"))


# ---------------------------------------------------------------------------- hub access (patched in tests)
def _open(url: str, headers: dict | None = None, timeout: float = 60):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}


def _transient(e: BaseException) -> bool:
    """Worth retrying: timeouts, resets, truncated bodies and 408/429/5xx answers; not 403/404 and the like."""
    code = getattr(e, "code", None)                                         # urllib's HTTPError
    if not isinstance(code, int):
        code = getattr(getattr(e, "response", None), "status_code", None)   # requests / huggingface_hub
    if isinstance(code, int):
        return code in TRANSIENT_HTTP
    return isinstance(e, (OSError, http.client.HTTPException, json.JSONDecodeError))


def _retry(fn, what: str, attempts: int = 6, base: float = 5.0):
    """fn() with exponential backoff (5, 10, 20, 40, 80 s) on transient network errors."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if i == attempts - 1 or not _transient(e):
                raise
            wait = min(120.0, base * 2 ** i)
            print(f"[fetch] {what} failed ({e!r}); retry {i + 1}/{attempts - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def http_json(url: str, timeout: float = 30, attempts: int = 6) -> dict:
    """GET a JSON document. Listing calls had no retry, so one read timeout on ModelScope killed a whole data lane."""
    def get():
        with _open(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    return _retry(get, f"GET {url.split('?')[0]}", attempts)


def _ms_tree(repo: str, root: str, revision: str | None, page_size: int = 100) -> list[RemoteFile]:
    """Every file under `root` of a ModelScope dataset repo (the tree API is paged)."""
    out, page = [], 1
    while True:
        q = urllib.parse.urlencode({"Revision": revision or "master", "Root": root, "Recursive": "True",
                                    "PageNumber": page, "PageSize": page_size})
        d = http_json(f"{MS_ENDPOINT}/api/v1/datasets/{repo}/repo/tree?{q}")
        if d.get("Code") != 200:
            raise SystemExit(f"[fetch] ModelScope listing of {repo}/{root} failed: {d.get('Code')} {d.get('Message')}")
        items = (d.get("Data") or {}).get("Files") or []
        out += [RemoteFile(x["Path"], int(x["Size"]) if x.get("Size") is not None else None)
                for x in items if x.get("Type") == "blob"]
        if len(items) < page_size:
            return out
        page += 1


def _hf_tree(repo: str, p: str, revision: str | None) -> list[RemoteFile]:
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        from huggingface_hub.hf_api import RepoFile

        return [RemoteFile(x.path, int(x.size)) for x in
                api.list_repo_tree(repo, path_in_repo=p or None, repo_type="dataset", recursive=True,
                                   revision=revision) if isinstance(x, RepoFile)]
    except Exception as e:  # if a mirror does not serve the tree API, use the repo info's file list
        print(f"[fetch] list_repo_tree failed ({e!r}); falling back to dataset_info", flush=True)
        info = api.dataset_info(repo, revision=revision, files_metadata=True)
        return [RemoteFile(x.rfilename, x.size) for x in info.siblings or []
                if not p or x.rfilename == p or x.rfilename.startswith(p + "/")]


def list_files(repo: str, paths: list[str], revision: str | None = None) -> list[RemoteFile]:
    """Data files under each path (sorted), interleaved round-robin across paths."""
    per_path: list[list[RemoteFile]] = []
    for p in paths:
        p = p.strip("/")
        if HUB == "modelscope":
            items = _ms_tree(repo, p, revision)          # each page request retries on its own
        else:
            items = _retry(lambda: _hf_tree(repo, p, revision), f"listing {repo}/{p}")
        items = sorted((f for f in items if f.path.lower().endswith(SUFFIXES)
                        and (not p or f.path == p or f.path.startswith(p + "/"))), key=lambda f: f.path)
        if not items:
            raise SystemExit(f"[fetch] no data files under {repo}/{p} on {HUB}")
        per_path.append(items)
    out: list[RemoteFile] = []
    for i in range(max(len(x) for x in per_path)):
        out.extend(x[i] for x in per_path if i < len(x))
    return out


def file_url(repo: str, path: str, revision: str | None = None) -> str:
    if HUB == "modelscope":
        q = urllib.parse.urlencode({"Source": "SDK", "Revision": revision or "master", "FilePath": path})
        return f"{MS_ENDPOINT}/api/v1/datasets/{repo}/repo?{q}"
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return f"{ep}/datasets/{repo}/resolve/{urllib.parse.quote(revision or 'main', safe='')}/{urllib.parse.quote(path)}"


def _probe(url: str) -> tuple[str, int | None]:
    """The address after redirects and the total size, or None when the server does not serve byte ranges."""
    with _open(url, {"Range": "bytes=0-0"}) as r:
        final, status, cr = r.geturl(), getattr(r, "status", 200), r.headers.get("Content-Range") or ""
        if status == 206 and "/" in cr and cr.rsplit("/", 1)[1].strip().isdigit():
            return final, int(cr.rsplit("/", 1)[1])
        return final, None


def _stream(url: str, tmp: str):
    with _open(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 8 << 20)


def _ranged(url: str, tmp: str, total: int, connections: int, chunk: int, refresh=None):
    """Download [0, total) with `connections` threads, each taking 32 MB ranges from a shared queue."""
    with open(tmp, "wb") as f:
        f.truncate(total)
    todo: queue.Queue = queue.Queue()
    for s in range(0, total, chunk):
        todo.put((s, min(s + chunk, total) - 1))
    n_threads = max(1, min(connections, todo.qsize()))
    errors: list[Exception] = []
    cur = {"url": url}
    lock = threading.Lock()
    fd = os.open(tmp, os.O_WRONLY)

    def work():
        while not errors:
            try:
                s, e = todo.get_nowait()
            except queue.Empty:
                return
            for attempt in range(6):
                try:
                    with _open(cur["url"], {"Range": f"bytes={s}-{e}"}, timeout=120) as r:
                        if getattr(r, "status", 200) != 206:
                            raise IOError(f"range request answered with status {getattr(r, 'status', '?')}")
                        off = s
                        while True:
                            buf = r.read(1 << 20)
                            if not buf:
                                break
                            os.pwrite(fd, buf, off)
                            off += len(buf)
                    if off != e + 1:
                        raise IOError(f"range {s}-{e}: {off - s} of {e - s + 1} bytes")
                    break
                except Exception as ex:
                    if attempt == 5:
                        errors.append(ex)
                        return
                    time.sleep(min(30, 3 * (attempt + 1)))
                    if refresh is not None and attempt >= 1:   # signed CDN links expire: resolve again
                        try:
                            new = refresh()
                            with lock:
                                cur["url"] = new
                        except Exception:
                            pass

    threads = [threading.Thread(target=work, daemon=True) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    os.close(fd)
    if errors:
        raise errors[0]


def fetch_url(url: str, local: str, size: int | None, connections: int | None = None, chunk: int | None = None) -> str:
    """Download `url` to `local` (via local + '.part'), in parallel ranges when the server allows it."""
    connections = CONNECTIONS if connections is None else connections
    chunk = CHUNK if chunk is None else chunk
    os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
    tmp = local + ".part"
    final, total = _probe(url)
    if size is not None and total is not None and total != size:
        raise IOError(f"{os.path.basename(local)}: the server reports {total} bytes, the listing {size}")
    try:
        if total and connections > 1 and total > chunk:
            _ranged(final, tmp, total, connections, chunk, refresh=lambda: _probe(url)[0])
        else:
            _stream(url, tmp)
        got, want = os.path.getsize(tmp), (size if size is not None else total)
        if want is not None and got != want:
            raise IOError(f"{os.path.basename(local)}: {got} bytes, expected {want}")
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, local)
    return local


def _hf_client_download(repo: str, rf: RemoteFile, local_root: str, revision: str | None) -> str:
    import huggingface_hub
    from huggingface_hub import hf_hub_download

    kw = {}
    if tuple(int(x) for x in huggingface_hub.__version__.split(".")[:2]) < (0, 23):
        kw["local_dir_use_symlinks"] = False  # old versions would leave the blob in the system-disk cache
    return hf_hub_download(repo, rf.path, repo_type="dataset", revision=revision, local_dir=local_root, **kw)


def download_file(repo: str, rf: RemoteFile, raw: str, revision: str | None = None, retries: int = 4) -> str:
    local_root = repo_dir(raw, repo)
    local = os.path.join(local_root, rf.path)
    if is_local(local, rf):
        return local
    url = file_url(repo, rf.path, revision)
    for attempt in range(retries):
        t0 = time.time()
        try:
            out = fetch_url(url, local, rf.size)
            mb = os.path.getsize(out) / 1e6
            print(f"[fetch] {rf.path}: {mb:.0f} MB in {time.time() - t0:.0f}s ({mb / max(time.time() - t0, 1e-3):.1f} MB/s)",
                  flush=True)
            return out
        except Exception as e:
            if attempt == retries - 1:
                if HUB == "hf":   # last resort: the hub client
                    print(f"[fetch] range download of {rf.path} failed ({e!r}); trying huggingface_hub", flush=True)
                    return _hf_client_download(repo, rf, local_root, revision)
                raise
            wait = 15 * (attempt + 1)
            print(f"[fetch] download of {rf.path} failed ({e!r}); retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def download_batch(repo: str, batch: list[RemoteFile], raw: str, revision: str | None = None,
                   parallel: int = 1) -> list[str]:
    """Local paths of a batch's files, in batch order. parallel > 1 fetches that many files at once, which helps
    when the mirror serves each file slowly whatever the connection count (an uncached file on hf-mirror ran at
    0.4 MB/s on 2026-12-25 with 8 range connections, then at ~4 MB/s once cached)."""
    if parallel <= 1 or len(batch) <= 1:
        return [download_file(repo, rf, raw, revision) for rf in batch]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(parallel, len(batch))) as ex:
        return list(ex.map(lambda rf: download_file(repo, rf, raw, revision), batch))


# ---------------------------------------------------------------------------- helpers
def is_local(path: str, rf: RemoteFile) -> bool:
    return os.path.isfile(path) and (rf.size is None or os.path.getsize(path) == rf.size)


def take_batch(files: list[RemoteFile], start: int, max_bytes: float, max_files: int) -> list[RemoteFile]:
    """Files from `start` while the batch stays within max_bytes (always at least one file). Without sizes the
    batch is max_files long."""
    batch: list[RemoteFile] = []
    total = 0
    for rf in files[start:]:
        if len(batch) >= max_files:
            break
        if rf.size is not None and batch and total + rf.size > max_bytes:
            break
        batch.append(rf)
        total += rf.size or 0
    return batch


def merge_meta(o: Output) -> dict | None:
    """One meta.json for the whole directory; shard paths are relative to it."""
    if not o.parts:
        return None
    merged, train, val = None, [], []
    for p in o.parts:
        with open(os.path.join(o.out, p, "meta.json")) as f:
            m = json.load(f)
        if merged is None:
            merged = {k: m[k] for k in ("dtype", "vocab_size", "sep_token_id", "tokenizer_sha256_16")}
        elif m["tokenizer_sha256_16"] != merged["tokenizer_sha256_16"]:
            raise SystemExit(f"[fetch] {o.out}/{p} was tokenized with another tokenizer; delete {o.out} and rerun")
        train += [{**e, "file": f"{p}/{e['file']}"} for e in m["train"]]
        val += [{**e, "file": f"{p}/{e['file']}"} for e in m["val"]]
    merged.update(inputs=o.inputs, parts=o.parts, train=train, val=val,
                  train_tokens=sum(e["n_tokens"] for e in train), val_tokens=sum(e["n_tokens"] for e in val))
    tmp = os.path.join(o.out, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(merged, f, indent=2)
    os.replace(tmp, os.path.join(o.out, "meta.json"))
    return merged


def drop_unfinished_parts(out: str, keep: list[str]):
    """Remove part directories that a crash left behind (not recorded in progress.json)."""
    if not os.path.isdir(out):
        return
    for d in os.listdir(out):
        if d.startswith("part_") and d not in keep:
            shutil.rmtree(os.path.join(out, d), ignore_errors=True)


def check_columns(path: str, needed: list[str]):
    if not path.lower().endswith(".parquet"):
        return
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    missing = [c for c in needed if split_field(c)[0] not in names]
    if missing:
        raise SystemExit(f"[fetch] {os.path.basename(path)} has no column(s) {missing}; columns are {names}")


def free_gb(path: str) -> float:
    os.makedirs(path, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


# ---------------------------------------------------------------------------- commands
def cmd_download(args):
    files = list_files(args.repo, args.path, args.revision)
    batch = take_batch(files, 0, args.max_bytes, args.max_files)
    download_batch(args.repo, batch, args.raw, args.revision, args.parallel_files)
    gb = sum(rf.size or 0 for rf in batch) / 1e9
    print(f"[fetch] downloaded {len(batch)} files ({gb:.2f} GB) of {args.repo} -> {repo_dir(args.raw, args.repo)}")


def cmd_prepare(args):
    main = Output(out=args.out, target=float(args.target_tokens))
    slices = []
    for spec in args.slice or []:
        out, fld, score, tgt = spec.rsplit(":", 3)
        slices.append(Output(out=out, target=float(tgt), score_field=fld, min_score=float(score)))
    outputs = [main] + slices
    prog_path = os.path.join(args.out, "progress.json")
    os.makedirs(args.out, exist_ok=True)
    state = {"repo": args.repo, "paths": args.path, "skip_files": args.skip_files, "next": 0, "batches": 0,
             "files": None, "outputs": {}}
    if os.path.exists(prog_path):
        with open(prog_path) as f:
            old = json.load(f)
        if old.get("repo") != args.repo or old.get("paths") != args.path:
            raise SystemExit(f"[fetch] {args.out} holds another source ({old.get('repo')} {old.get('paths')})")
        state.update(old)
        print(f"[fetch] resuming {args.out} after batch {state['batches'] - 1} ({state['next']} files done)", flush=True)
    for o in outputs:
        o.load(state["outputs"].get(o.out, {}))
        os.makedirs(o.out, exist_ok=True)
        drop_unfinished_parts(o.out, o.parts)
    if state["files"] is None:
        state["files"] = [[rf.path, rf.size] for rf in list_files(args.repo, args.path, args.revision)[args.skip_files:]]
    files = [RemoteFile(p, s) for p, s in state["files"]]
    print(f"[fetch] {args.repo} ({HUB}) {args.path}: {len(files)} files; target {main.target / 1e9:.2f}B tokens"
          + "".join(f"; slice {os.path.basename(s.out)} ({s.score_field} >= {s.min_score:g}) {s.target / 1e9:.2f}B"
                    for s in slices), flush=True)
    t0 = time.time()
    while state["next"] < len(files) and not all(o.done for o in outputs):
        # size the batch from the yield so far, so the last batch does not overshoot a target by much
        needs = [o.bytes_needed() for o in outputs if not o.done]
        budget = args.batch_bytes if (not needs or None in needs) else min(args.batch_bytes, max(needs))
        batch = take_batch(files, state["next"], budget, args.batch_files)
        repo_root = repo_dir(args.raw, args.repo)

        def need(bt):  # raw still to download + shards written from the batch (conservatively the raw size again)
            raw = sum(rf.size or 0 for rf in bt if not is_local(os.path.join(repo_root, rf.path), rf))
            return (raw + sum(rf.size or 0 for rf in bt)) / 1e9 + args.min_free_gb

        while len(batch) > 1 and free_gb(args.raw) < need(batch):
            batch = batch[:-1]
        if free_gb(args.raw) < need(batch):
            raise SystemExit(f"[fetch] only {free_gb(args.raw):.1f} GB free; the next file needs ~{need(batch):.1f} GB")
        b = state["batches"]
        local = download_batch(args.repo, batch, args.raw, args.revision, args.parallel_files)
        names = [rf.path for rf in batch]
        if b == 0:
            check_columns(local[0], [args.text_field] + [s.score_field for s in slices])
        kw = dict(text_field=args.text_field, shard_tokens=args.shard_tokens, workers=args.workers,
                  min_chars=args.min_chars, threads_per_worker=args.tok_threads)
        part = f"part_{b:04d}"
        for o in outputs:
            if o.done:
                continue
            if o is main:
                fl, nm, val = local, names, (args.val_docs if b == 0 else 0)
            else:  # slices never see the file that supplied the validation documents
                skip = 1 if (b == 0 and args.val_docs > 0 and main.target > 0) else 0
                fl, nm, val = local[skip:], names[skip:], 0
            if not fl:
                continue
            m = prepare_files(fl, args.tokenizer, os.path.join(o.out, part), val_docs=val, inputs=nm,
                              score_field=o.score_field, min_score=o.min_score, **kw)
            o.parts.append(part)
            o.inputs += nm
            o.tokens += m["train_tokens"]
            o.nbytes += sum(os.path.getsize(p) for p in fl)
            o.batches_seen += 1
            merge_meta(o)
            if o.tokens == 0 and o.batches_seen >= 2:
                what = f"--text_field {args.text_field}" if o is main else f"slice field {o.score_field} >= {o.min_score:g}"
                raise SystemExit(f"[fetch] {o.out}: no tokens after {o.batches_seen} batches; check {what}")
        if not args.keep_raw:
            for p in local:
                os.remove(p)
        state["next"] += len(batch)
        state["batches"] += 1
        state["outputs"] = {o.out: o.state() for o in outputs}
        tmp = prog_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, prog_path)
        gb = sum(rf.size or 0 for rf in batch) / 1e9
        print(f"[fetch] batch {b}: {len(batch)} files, {gb:.2f} GB raw | "
              + " | ".join(f"{os.path.basename(o.out)} {o.tokens / 1e9:.2f}/{o.target / 1e9:.2f}B" for o in outputs)
              + f" | {free_gb(args.raw):.1f} GB free | {time.time() - t0:.0f}s", flush=True)
    if not all(o.done for o in outputs):
        print("[fetch] WARNING: files exhausted before every target was met: "
              + ", ".join(f"{o.out} {o.tokens / 1e9:.2f}B" for o in outputs))
    if not args.keep_raw:  # leftovers, e.g. tokenizer-sample files this source never reached
        for p in args.path:
            shutil.rmtree(os.path.join(repo_dir(args.raw, args.repo), p.strip("/")), ignore_errors=True)
    for o in outputs:
        print(f"[fetch] done {o.out}: {o.tokens / 1e9:.3f}B tokens from {len(o.inputs)} files")


def main():
    global HUB, CONNECTIONS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "prepare"):
        p = sub.add_parser(name)
        p.add_argument("--repo", required=True, help="dataset repo id, e.g. HuggingFaceFW/fineweb-edu")
        p.add_argument("--path", action="append", required=True, help="folder in the repo (repeatable)")
        p.add_argument("--revision", default=None)
        p.add_argument("--raw", default="/root/autodl-tmp/raw", help="where raw files are downloaded")
        p.add_argument("--hub", choices=("hf", "modelscope"), default=HUB,
                       help="hf = $HF_ENDPOINT (e.g. hf-mirror.com), modelscope = www.modelscope.cn")
        p.add_argument("--connections", type=int, default=CONNECTIONS, help="parallel range requests per file")
        p.add_argument("--parallel_files", type=int, default=int(os.environ.get("LM05B_PARALLEL_FILES", "1")),
                       help="files of a batch downloaded at once (each with --connections range requests)")
    d = sub.choices["download"]
    d.add_argument("--max_bytes", type=float, default=2e9)
    d.add_argument("--max_files", type=int, default=100000)
    p = sub.choices["prepare"]
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target_tokens", type=float, required=True, help="stop once the main output has this many")
    p.add_argument("--slice", action="append", help="OUT:FIELD:MIN_SCORE:TARGET_TOKENS (repeatable)")
    p.add_argument("--text_field", default="text")
    p.add_argument("--val_docs", type=int, default=5000)
    p.add_argument("--skip_files", type=int, default=0)
    p.add_argument("--batch_bytes", type=float, default=10e9, help="raw bytes per batch")
    p.add_argument("--batch_files", type=int, default=512, help="max files per batch")
    p.add_argument("--workers", type=int, default=0, help="0 = one per CPU core (capped by the batch size)")
    p.add_argument("--tok_threads", type=int, default=1, help="tokenizer threads per worker (big files are one job)")
    p.add_argument("--min_chars", type=int, default=32)
    p.add_argument("--shard_tokens", type=int, default=250_000_000)
    p.add_argument("--min_free_gb", type=float, default=5.0)
    p.add_argument("--keep_raw", action="store_true")
    args = ap.parse_args()
    HUB, CONNECTIONS = args.hub, args.connections
    (cmd_download if args.cmd == "download" else cmd_prepare)(args)


if __name__ == "__main__":
    main()
