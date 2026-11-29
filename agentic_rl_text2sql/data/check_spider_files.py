#!/usr/bin/env python3
"""Lightweight Spider file check (no SQL executed; fine for the 0.5-core no-GPU mode).

  python3 check_spider_files.py --root /root/autodl-tmp/arl/data/spider_raw/omnisql/data/spider \
      --listing /root/autodl-tmp/arl/state/data/omnisql_spider_listing.json \
      --yuchen /root/autodl-tmp/arl/data/raw/spider_ms_yuchen --out report.json
Checks: expected files present; json row counts; every .sqlite starts with b"SQLite format 3\\0"
and has the size recorded in the zip listing; db_ids referenced by each json exist as databases;
dev.json / train_spider.json identical to yuchen/Spider's copies (per item: db_id, question, query)."""
import argparse
import hashlib
import json
import os

EXPECT = {"train_spider.json": 7000, "train_others.json": 1659, "dev.json": 1034, "test.json": 2147}
FILES = ["train_spider.json", "train_others.json", "dev.json", "tables.json", "test.json", "test_tables.json",
         "dev_gold.sql", "train_gold.sql", "test_gold.sql", "README.txt"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_dbs(root, sub, listing):
    d = os.path.join(root, sub)
    names = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))) if os.path.isdir(d) else []
    bad, ok = [], 0
    for n in names:
        p = os.path.join(d, n, n + ".sqlite")
        key = f"data/spider/{sub}/{n}/{n}.sqlite"
        if not os.path.isfile(p):
            bad.append((n, "missing .sqlite"))
            continue
        with open(p, "rb") as f:
            head = f.read(16)
        if head != b"SQLite format 3\x00":
            bad.append((n, f"bad header {head!r}"))
        elif key in listing and os.path.getsize(p) != listing[key]:
            bad.append((n, f"size {os.path.getsize(p)} != zip {listing[key]}"))
        else:
            ok += 1
    expected = sorted({k.split("/")[3] for k in listing if k.startswith(f"data/spider/{sub}/") and k.endswith(".sqlite")})
    return {"dirs": len(names), "ok": ok, "bad": bad, "missing_vs_zip": sorted(set(expected) - set(names))}, set(names)


def compare(a, b):
    ka = [(x["db_id"], x["question"], x["query"]) for x in a]
    kb = [(x["db_id"], x["question"], x["query"]) for x in b]
    diffs = [i for i, (x, y) in enumerate(zip(ka, kb)) if x != y]
    return {"len_a": len(ka), "len_b": len(kb), "identical_items": len(ka) == len(kb) and not diffs,
            "n_diff_positions": len(diffs), "first_diffs": [{"i": i, "omnisql": ka[i], "yuchen": kb[i]} for i in diffs[:3]],
            "same_multiset": sorted(ka) == sorted(kb)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--yuchen")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    listing = {m[0]: m[2] for m in json.load(open(a.listing))["members"]}
    rep = {"root": a.root, "files": {}, "json_counts": {}}
    for f in FILES:
        p = os.path.join(a.root, f)
        if os.path.isfile(p):
            rep["files"][f] = {"size": os.path.getsize(p), "zip_size": listing.get("data/spider/" + f),
                               "sha256": sha256(p)}
        else:
            rep["files"][f] = None
    data = {}
    for f, n in EXPECT.items():
        p = os.path.join(a.root, f)
        if os.path.isfile(p):
            data[f] = json.load(open(p, encoding="utf-8"))
            rep["json_counts"][f] = {"rows": len(data[f]), "expected": n, "match": len(data[f]) == n,
                                     "n_db": len({x["db_id"] for x in data[f]})}
    for f in ("tables.json", "test_tables.json"):
        p = os.path.join(a.root, f)
        if os.path.isfile(p):
            rep["json_counts"][f] = {"schemas": len(json.load(open(p, encoding="utf-8")))}
    rep["database"], dbs = check_dbs(a.root, "database", listing)
    rep["test_database"], tdbs = check_dbs(a.root, "test_database", listing)
    refs = {}
    for f, pool in (("train_spider.json", dbs), ("train_others.json", dbs), ("dev.json", dbs), ("test.json", tdbs)):
        if f in data:
            refs[f] = sorted({x["db_id"] for x in data[f]} - pool)
    rep["referenced_db_missing"] = refs
    tr = {x["db_id"] for f in ("train_spider.json", "train_others.json") if f in data for x in data[f]}
    dv = {x["db_id"] for x in data.get("dev.json", [])}
    te = {x["db_id"] for x in data.get("test.json", [])}
    rep["db_overlap"] = {"train&dev": len(tr & dv), "train&test": len(tr & te), "dev&test": len(dv & te),
                         "train_dbs": len(tr), "dev_dbs": len(dv), "test_dbs": len(te),
                         "database_dir_minus_train_dev": sorted(dbs - tr - dv)}
    if a.yuchen:
        rep["vs_yuchen"] = {}
        for f in ("dev.json", "train_spider.json"):
            p = os.path.join(a.yuchen, f)
            if os.path.isfile(p) and f in data:
                y = json.load(open(p, encoding="utf-8"))
                rep["vs_yuchen"][f] = compare(data[f], y) | {"sha256_omnisql": rep["files"][f]["sha256"],
                                                            "sha256_yuchen": sha256(p)}
            else:
                rep["vs_yuchen"][f] = "missing"
    with open(a.out, "w") as fo:
        json.dump(rep, fo, ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
