#!/usr/bin/env python3
"""Read members of a huge remote zip via HTTP Range requests (stdlib only, low memory).

  python3 remote_zip.py check   URL                      # does the server honour Range? (follows redirects)
  python3 remote_zip.py list    URL --filter /spider/ [--json out.json]
  python3 remote_zip.py extract URL --filter /spider/ --dest DIR [--exclude PATTERN ...]

URL may be a ModelScope dataset file, e.g.
  https://www.modelscope.cn/api/v1/datasets/seeklhy/OmniSQL-datasets/repo?Revision=master&FilePath=data.zip
Extraction is idempotent (skips members whose final file exists with the right size),
streams each member to <file>.part then renames, and relies on zipfile's CRC check.
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile

UA = {"User-Agent": "arl-data/1.0"}


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range. `fetch(start, end_inclusive) -> bytes`."""

    def __init__(self, size: int, fetch, block: int = 4 << 20):
        self.size, self.fetch, self.block = size, fetch, block
        self.pos = 0
        self._cache_start, self._cache = -1, b""
        self.n_requests, self.bytes_fetched = 0, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = off
        elif whence == io.SEEK_CUR:
            self.pos += off
        elif whence == io.SEEK_END:
            self.pos = self.size + off
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _get(self, start, n):
        cs = self._cache_start
        if cs >= 0 and cs <= start and start + n <= cs + len(self._cache):
            return self._cache[start - cs:start - cs + n]
        end = min(self.size, start + self.block) - 1  # bounded requests: a stall only costs one block
        data = self.fetch(start, end)
        self.n_requests += 1
        self.bytes_fetched += len(data)
        self._cache_start, self._cache = start, data
        return data[:n]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        out = bytearray()
        while len(out) < n:
            chunk = self._get(self.pos, n - len(out))
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


class HttpRange:
    """Resolves redirects once (re-resolves on 403/404/410, e.g. expired signed CDN URL)."""

    def __init__(self, url, timeout=30, retries=10):
        self.url, self.timeout, self.retries = url, timeout, retries
        self.final_url, self.size = None, None
        self.resolve()

    def resolve(self):
        last = None
        for i in range(self.retries):
            try:
                return self._resolve_once()
            except Exception as e:  # noqa: BLE001  (modelscope.cn intermittently times out)
                last = e
                time.sleep(min(60, 5 * (i + 1)))
        raise RuntimeError(f"resolve failed: {last}")

    def _resolve_once(self):
        req = urllib.request.Request(self.url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            self.final_url = r.geturl()
            status = r.status
            cr = r.headers.get("Content-Range")
            r.read()
        if status != 206 or not cr:
            raise RuntimeError(f"Range not honoured: status={status} Content-Range={cr} final={self.final_url}")
        self.size = int(cr.split("/")[-1])
        return status, cr

    def fetch(self, start, end):
        last = None
        for i in range(self.retries):
            try:
                req = urllib.request.Request(self.final_url, headers={**UA, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    if r.status != 206:
                        raise RuntimeError(f"status {r.status} for range {start}-{end}")
                    data = r.read()
                if len(data) != end - start + 1:
                    raise RuntimeError(f"short read {len(data)} != {end - start + 1}")
                return data
            except urllib.error.HTTPError as e:
                last = e
                if e.code in (401, 403, 404, 410):
                    self.resolve()
            except Exception as e:  # noqa: BLE001
                last = e
            time.sleep(min(60, 5 * (i + 1)))
        raise RuntimeError(f"range {start}-{end} failed: {last}")


def open_remote_zip(url, block=4 << 20):
    h = HttpRange(url)
    rf = RangeFile(h.size, h.fetch, block)
    return h, rf, zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))


def select(z, flt, excludes, includes=()):
    out = []
    for m in z.infolist():
        if flt and flt not in "/" + m.filename:
            continue
        if includes and not any(fnmatch.fnmatch(m.filename, p) for p in includes):
            continue
        if any(fnmatch.fnmatch(m.filename, p) for p in excludes):
            continue
        out.append(m)
    return out


def summarize(members):
    from collections import defaultdict
    tops = defaultdict(lambda: [0, 0, 0])
    for m in members:
        parts = m.filename.split("/")
        key = "/".join(parts[:3]) if len(parts) > 3 else m.filename
        tops[key][0] += 1
        tops[key][1] += m.compress_size
        tops[key][2] += m.file_size
    return {k: {"n": v[0], "compressed": v[1], "uncompressed": v[2]} for k, v in sorted(tops.items())}


def extract(z, members, dest, log=print):
    dest_abs = os.path.abspath(dest)
    done = 0
    t0 = time.time()
    for i, m in enumerate(members):
        target = os.path.abspath(os.path.join(dest, m.filename))
        if not target.startswith(dest_abs + os.sep):
            raise SystemExit(f"unsafe member {m.filename!r}")
        if m.is_dir():
            os.makedirs(target, exist_ok=True)
            continue
        if os.path.isfile(target) and os.path.getsize(target) == m.file_size:
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(m) as src, open(target + ".part", "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)  # zipfile verifies CRC at EOF
        os.replace(target + ".part", target)
        done += m.compress_size
        if i % 20 == 0 or m.compress_size > 50 << 20:
            el = time.time() - t0
            log(f"[{i + 1}/{len(members)}] {m.filename} ({m.file_size} B); {done / 1e6:.1f} MB compressed in "
                f"{el:.0f}s ({done / 1e6 / max(el, 1):.2f} MB/s)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "list", "extract"])
    ap.add_argument("url")
    ap.add_argument("--filter", default="/spider/")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--include", action="append", default=[], help="keep only members matching any glob")
    ap.add_argument("--dest")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        h = HttpRange(a.url)
        d = h.fetch(h.size - 22, h.size - 1)
        print(json.dumps({"final_url_host": urllib.request.urlparse(h.final_url).netloc, "size": h.size,
                          "tail_hex": d.hex(), "eocd_sig_ok": d[:4] == b"PK\x05\x06"}))
        return
    h, rf, z = open_remote_zip(a.url)
    members = sorted(select(z, a.filter, a.exclude, a.include), key=lambda m: m.header_offset)  # contiguous reads
    info = {"zip_size": h.size, "zip_members_total": len(z.infolist()), "selected": len(members),
            "selected_compressed": sum(m.compress_size for m in members),
            "selected_uncompressed": sum(m.file_size for m in members),
            "requests": rf.n_requests, "bytes_fetched_for_directory": rf.bytes_fetched,
            "by_prefix": summarize(members)}
    if a.cmd == "list":
        print(json.dumps({k: v for k, v in info.items() if k != "by_prefix"}, indent=1))
        for k, v in info["by_prefix"].items():
            print(f"  {k:70s} n={v['n']:6d} comp={v['compressed'] / 1e6:10.1f}MB unc={v['uncompressed'] / 1e6:10.1f}MB")
        if a.json:
            with open(a.json, "w") as f:
                json.dump({**info, "members": [[m.filename, m.compress_size, m.file_size] for m in members]}, f)
        return
    if not a.dest:
        sys.exit("--dest required")
    print(json.dumps({k: v for k, v in info.items() if k != "by_prefix"}), flush=True)
    extract(z, members, a.dest, log=lambda s: print(time.strftime("%T ") + s, flush=True))
    print(time.strftime("%T ") + f"DONE requests={rf.n_requests} fetched={rf.bytes_fetched / 1e6:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
