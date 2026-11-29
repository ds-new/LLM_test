#!/usr/bin/env python3
"""Verify and unpack the transfer bundle written by machine/bundle.py.
incoming/INDEX.txt + incoming/c<i>.b64 (copied verbatim from machine out/bundle/) -> data/ (files replaced).
Exit 1 and list the bad chunks if any md5 differs (re-copy only those chunks)."""
import base64, hashlib, io, os, sys, tarfile
H = os.path.dirname(os.path.abspath(__file__))
inc, data = os.path.join(H, "incoming"), os.path.join(H, "data")
lines = open(os.path.join(inc, "INDEX.txt")).read().split("\n")
n, whole_md5, nbytes = lines[0].split()
bad, parts = [], []
for l in lines[1:]:
    if not l.strip():
        continue
    i, m = l.split()
    p = os.path.join(inc, f"c{i}.b64")
    c = open(p).read().strip() if os.path.exists(p) else ""
    if hashlib.md5(c.encode()).hexdigest() != m:
        bad.append(int(i))
    parts.append(c)
if bad or len(parts) != int(n):
    print(f"BAD chunks: {bad} (have {len(parts)}/{n})"); sys.exit(1)
b = "".join(parts)
assert hashlib.md5(b.encode()).hexdigest() == whole_md5 and len(b) == int(nbytes), "whole-bundle md5 mismatch"
os.makedirs(data, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b)), mode="r:xz") as t:
    names = t.getnames()
    for m in t.getmembers():
        assert "/" not in m.name and not m.name.startswith("."), m.name
    t.extractall(data, filter="data")
print("unpacked:", names)
