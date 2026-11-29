#!/usr/bin/env python3
"""Clean Spider for multi-turn Text-to-SQL RL (stdlib + sqlite3 only).

Steps (each counted in the report):
  1. locate train_spider.json / train_others.json / dev.json / tables.json / database/
  2. check every referenced database file exists and opens read-only (PRAGMA quick_check)
  3. train = train_spider (+ train_others unless --no-train-others); dedup on
     (db_id, normalised question), keep first occurrence, log conflicting gold SQL
  4. execute every gold SQL on a read-only connection with timeout and row cap;
     train: drop exec errors / timeouts / results larger than --max-rows;
     dev:   keep everything (official set), only annotate
     test:  (if test.json + test_database/ exist) same as dev, against test_database/; final eval only
  5. validation split held out from train by DATABASE (db-disjoint), stratified by the
     number of questions per database; only train_spider databases are candidates
  6. write jsonl (slime format: prompt / label / metadata), sidecar gold results,
     databases.json, CLEAN_REPORT.md + clean_report.json

Usage (on the machine):
  python3 prep_spider.py --spider-dir /root/autodl-tmp/arl/data/spider_raw/omnisql/data/spider \
      --out-dir /root/autodl-tmp/arl/data/spider_clean
Outputs train/val/dev(/test).jsonl + *_nonempty.jsonl; each record's metadata.db_path is absolute
(test records point into test_database/), so eval needs no --db-root.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spider_exec as sx  # noqa: E402

INLINE_MAX_ROWS = 50
INLINE_MAX_BYTES = 8192


# --------------------------------------------------------------------------- locate inputs
def find_spider_root(path: str) -> str:
    """Return the directory that contains tables.json and database/ (search <= 4 levels)."""
    path = os.path.abspath(path)
    for root, dirs, files in os.walk(path):
        depth = root[len(path):].count(os.sep)
        if depth > 4:
            dirs[:] = []
            continue
        if "tables.json" in files and "database" in dirs and "dev.json" in files:
            return root
    raise FileNotFoundError(f"no dir with tables.json + dev.json + database/ under {path}")


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def norm_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


def norm_sql_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().rstrip(";").strip().lower())


# --------------------------------------------------------------------------- core
def check_databases(db_dir: str, db_ids, timeout_s: float):
    info, bad = {}, {}
    for db_id in sorted(db_ids):
        p = os.path.join(db_dir, db_id, db_id + ".sqlite")
        if not os.path.isfile(p):
            bad[db_id] = "missing_file"
            continue
        try:
            conn = sx.open_ro(p)
            r = sx.execute(conn, "PRAGMA quick_check", timeout_s=max(timeout_s, 30))
            if not r.ok or not r.rows or r.rows[0][0] != "ok":
                bad[db_id] = f"quick_check: {r.error or r.rows[:3]}"
                conn.close()
                continue
            ddl = sx.get_schema_ddl(conn)
            ntab = conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
            total_rows = 0
            for (t,) in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
                rr = sx.execute(conn, f'SELECT count(*) FROM "{t}"', timeout_s=timeout_s)
                total_rows += rr.rows[0][0] if rr.ok else 0
            conn.close()
            info[db_id] = {"db_id": db_id, "db_path": p, "size_bytes": os.path.getsize(p),
                           "num_tables": ntab, "total_rows": total_rows, "schema_ddl": ddl}
        except Exception as e:  # noqa: BLE001
            bad[db_id] = f"open_error: {type(e).__name__}: {e}"
    return info, bad


def execute_gold(items, dbinfo, timeout_s, max_rows):
    conns = {}
    out = []
    for k, it in enumerate(items):
        db_id = it["db_id"]
        if db_id not in conns:
            conns[db_id] = sx.open_ro(dbinfo[db_id]["db_path"])
        r = sx.execute(conns[db_id], it["query"], timeout_s=timeout_s, max_rows=max_rows)
        out.append(r)
        if (k + 1) % 1000 == 0:
            print(f"  executed {k + 1}/{len(items)}", flush=True)
    for c in conns.values():
        c.close()
    return out


def make_record(it, split, res: sx.ExecResult, dbinfo, spider_root):
    db = dbinfo[it["db_id"]]
    order_m = sx.gold_order_matters(it["query"], "canonical")
    rows_json = sx.rows_to_json(res.rows) if res.ok else None
    inline = None
    if rows_json is not None and len(rows_json) <= INLINE_MAX_ROWS:
        s = json.dumps(rows_json, ensure_ascii=False)
        if len(s.encode()) <= INLINE_MAX_BYTES:
            inline = rows_json
    meta = {
        "id": it["_id"], "split": split, "source": it["_source"],
        "db_id": it["db_id"], "db_path": db["db_path"],
        "db_relpath": os.path.relpath(db["db_path"], spider_root),
        "question": it["question"], "gold_sql": it["query"],
        "schema_ddl": db["schema_ddl"],
        "has_order_by": order_m,
        "order_matters_strict": sx.gold_order_matters(it["query"], "strict"),
        "gold_exec_ok": res.ok, "gold_exec_error": res.error,
        "gold_columns": res.columns, "gold_num_cols": len(res.columns),
        "gold_row_count": len(res.rows) if res.ok else None,
        "gold_is_empty": (len(res.rows) == 0) if res.ok else None,
        "gold_result_hash": sx.result_hash(res.rows, order_m) if res.ok else None,
        "gold_result": inline, "gold_result_inline": inline is not None,
        "gold_exec_ms": round(res.elapsed_s * 1000, 2),
    }
    return {"id": it["_id"], "prompt": it["question"], "label": it["query"], "metadata": meta}, rows_json


def split_by_db(train_items, val_frac, seed, candidate_sources=("train_spider",),
                empty_frac=None, max_empty_frac=None):
    """DB-disjoint holdout, stratified by per-db question count (4 quantile buckets).
    D7: a db whose share of empty gold results exceeds max_empty_frac is not a val candidate
    (it stays in the training pool). Returns (val_dbs, non_candidate_source_dbs, excluded_by_empty)."""
    cnt = collections.Counter(it["db_id"] for it in train_items)
    cand_db = sorted({it["db_id"] for it in train_items if it["_source"] in candidate_sources})
    other_db = set(cnt) - set(cand_db)
    # a db used by both sources is never a candidate (keeps train_others intact)
    cand_db = [d for d in cand_db if d not in {it["db_id"] for it in train_items
                                               if it["_source"] not in candidate_sources}]
    excluded = []
    if empty_frac is not None and max_empty_frac is not None:
        excluded = sorted(d for d in cand_db if empty_frac.get(d, 0.0) > max_empty_frac)
        cand_db = [d for d in cand_db if d not in set(excluded)]
    total_cand_q = sum(cnt[d] for d in cand_db)
    target = val_frac * total_cand_q
    ordered = sorted(cand_db, key=lambda d: (cnt[d], d))
    nb = 4
    buckets = [ordered[i * len(ordered) // nb:(i + 1) * len(ordered) // nb] for i in range(nb)]
    rng = random.Random(seed)
    for b in buckets:
        rng.shuffle(b)
    val_db, got = [], 0
    # round-robin across buckets so each size stratum contributes
    while got < target and any(buckets):
        for b in buckets:
            if not b or got >= target:
                continue
            d = b.pop()
            val_db.append(d)
            got += cnt[d]
    return sorted(val_db), sorted(other_db), excluded


def write_jsonl(path, records):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spider-dir", required=True, help="dir containing (somewhere below) tables.json, dev.json, database/")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--timeout", type=float, default=sx.DEFAULT_TIMEOUT_S)
    ap.add_argument("--max-rows", type=int, default=sx.DEFAULT_MAX_ROWS)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--val-max-empty-frac", type=float, default=0.3,
                    help="D7: dbs whose empty-gold share exceeds this are not val candidates (stay in train)")
    ap.add_argument("--no-train-others", action="store_true", help="drop train_others.json (6 legacy DBs)")
    ap.add_argument("--no-test", action="store_true",
                    help="skip test.json + test_database/ + test_tables.json even if present")
    args = ap.parse_args(argv)

    t_start = time.time()
    root = find_spider_root(args.spider_dir)
    db_dir = os.path.join(root, "database")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "gold_results"), exist_ok=True)
    rep = collections.OrderedDict(spider_root=root, args=vars(args), steps=collections.OrderedDict())
    dropped = []

    # 1. load
    sources = []
    for name in ["train_spider.json"] + ([] if args.no_train_others else ["train_others.json"]):
        p = os.path.join(root, name)
        if os.path.isfile(p):
            sources.append((name[:-5], load_json(p)))
        else:
            rep["steps"].setdefault("missing_files", []).append(name)
    dev_raw = load_json(os.path.join(root, "dev.json"))
    train_raw = []
    for src, data in sources:
        for i, it in enumerate(data):
            it = dict(it)
            it["_source"], it["_id"] = src, f"{src}-{i:05d}"
            train_raw.append(it)
    dev = []
    for i, it in enumerate(dev_raw):
        it = dict(it)
        it["_source"], it["_id"] = "dev", f"dev-{i:04d}"
        dev.append(it)
    test = []
    test_json = os.path.join(root, "test.json")
    test_db_dir = os.path.join(root, "test_database")
    has_test = (not args.no_test) and os.path.isfile(test_json) and os.path.isdir(test_db_dir)
    if has_test:
        for i, it in enumerate(load_json(test_json)):
            it = dict(it)
            it["_source"], it["_id"] = "test", f"test-{i:04d}"
            test.append(it)
    elif not args.no_test and (os.path.isfile(test_json) or os.path.isdir(test_db_dir)):
        rep["steps"].setdefault("missing_files", []).append("test.json and test_database/ must both exist")
    rep["steps"]["1_loaded"] = {src: len(d) for src, d in sources} | {"dev": len(dev)} | \
        ({"test": len(test)} if has_test else {})

    # 2. databases
    all_db = {it["db_id"] for it in train_raw} | {it["db_id"] for it in dev}
    dbinfo, bad_db = check_databases(db_dir, all_db, args.timeout)
    on_disk = {d for d in os.listdir(db_dir) if os.path.isdir(os.path.join(db_dir, d))}
    rep["steps"]["2_databases"] = {"referenced": len(all_db), "ok": len(dbinfo), "bad": bad_db,
                                   "on_disk_total": len(on_disk),
                                   "on_disk_unreferenced": sorted(on_disk - all_db)}
    overlap = {it["db_id"] for it in train_raw} & {it["db_id"] for it in dev}
    rep["steps"]["2_train_dev_db_overlap"] = sorted(overlap)
    # test uses its own database dir (test_database/), which may reuse db_ids of database/
    tdbinfo, tbad = {}, {}
    if has_test:
        tdbinfo, tbad = check_databases(test_db_dir, {it["db_id"] for it in test}, args.timeout)
        t_on_disk = {d for d in os.listdir(test_db_dir) if os.path.isdir(os.path.join(test_db_dir, d))}
        test_ids = {it["db_id"] for it in test}
        rep["steps"]["2_test_databases"] = {"referenced": len(test_ids), "ok": len(tdbinfo), "bad": tbad,
                                            "on_disk_total": len(t_on_disk)}
        rep["steps"]["2_test_db_overlap"] = {
            "with_train": sorted(test_ids & {it["db_id"] for it in train_raw}),
            "with_dev": sorted(test_ids & {it["db_id"] for it in dev})}

    def drop(it, reason, extra=None):
        dropped.append({"id": it["_id"], "db_id": it["db_id"], "question": it["question"],
                        "gold_sql": it["query"], "reason": reason, "detail": extra})

    train1 = []
    for it in train_raw:
        if it["db_id"] in bad_db:
            drop(it, "bad_database", bad_db[it["db_id"]])
        else:
            train1.append(it)
    rep["steps"]["2_drop_bad_database_train"] = len(train_raw) - len(train1)

    # 3. dedup
    seen, train2, conflicts = {}, [], 0
    for it in train1:
        key = (it["db_id"], norm_question(it["question"]))
        if key in seen:
            first = seen[key]
            same = norm_sql_text(first["query"]) == norm_sql_text(it["query"])
            conflicts += 0 if same else 1
            drop(it, "duplicate_question" if same else "duplicate_question_conflicting_sql",
                 {"kept_id": first["_id"], "kept_sql": first["query"]})
            continue
        seen[key] = it
        train2.append(it)
    rep["steps"]["3_dedup"] = {"before": len(train1), "after": len(train2),
                               "dropped": len(train1) - len(train2), "of_which_conflicting_sql": conflicts}

    # 4. execute
    print(f"executing {len(train2)} train gold SQL ...", flush=True)
    res_train = execute_gold(train2, dbinfo, args.timeout, args.max_rows)
    train3, kept_res = [], []
    reasons = collections.Counter()
    for it, r in zip(train2, res_train):
        if not r.ok:
            reason = "gold_timeout" if r.timed_out else "gold_exec_error"
            reasons[reason] += 1
            drop(it, reason, r.error)
        elif r.truncated:
            reasons["gold_result_too_large"] += 1
            drop(it, "gold_result_too_large", f">{args.max_rows} rows")
        else:
            train3.append(it)
            kept_res.append(r)
    rep["steps"]["4_exec_train"] = {"before": len(train2), "after": len(train3), "dropped": dict(reasons)}

    print(f"executing {len(dev)} dev gold SQL ...", flush=True)
    dev_ok = [it for it in dev if it["db_id"] in dbinfo]
    res_dev = execute_gold(dev_ok, dbinfo, args.timeout, args.max_rows)
    rep["steps"]["4_exec_dev"] = {
        "total": len(dev), "db_missing": len(dev) - len(dev_ok),
        "exec_error": sum(1 for r in res_dev if not r.ok and not r.timed_out),
        "timeout": sum(1 for r in res_dev if r.timed_out),
        "truncated": sum(1 for r in res_dev if r.truncated),
        "note": "dev kept as-is (no drops); problems only annotated"}

    test_ok, res_test = [], []
    if has_test:
        print(f"executing {len(test)} test gold SQL ...", flush=True)
        test_ok = [it for it in test if it["db_id"] in tdbinfo]
        res_test = execute_gold(test_ok, tdbinfo, args.timeout, args.max_rows)
        rep["steps"]["4_exec_test"] = {
            "total": len(test), "db_missing": len(test) - len(test_ok),
            "exec_error": sum(1 for r in res_test if not r.ok and not r.timed_out),
            "timeout": sum(1 for r in res_test if r.timed_out),
            "truncated": sum(1 for r in res_test if r.truncated),
            "note": "test kept as-is (no drops); problems only annotated; final one-shot evaluation only"}

    # 5. split
    n_db, n_empty = collections.Counter(), collections.Counter()
    for it, r in zip(train3, kept_res):
        n_db[it["db_id"]] += 1
        n_empty[it["db_id"]] += (len(r.rows) == 0)
    empty_frac = {d: n_empty[d] / n_db[d] for d in n_db}
    val_db, other_db, excl_db = split_by_db(train3, args.val_frac, args.seed,
                                            empty_frac=empty_frac, max_empty_frac=args.val_max_empty_frac)
    val_set = set(val_db)

    # 6. records
    def build(items, results, split_of, info=dbinfo):
        recs, side = collections.defaultdict(list), collections.defaultdict(list)
        for it, r in zip(items, results):
            sp = split_of(it)
            rec, rows_json = make_record(it, sp, r, info, root)
            recs[sp].append(rec)
            side[sp].append({"id": it["_id"], "columns": r.columns, "rows": rows_json,
                             "order_matters": rec["metadata"]["has_order_by"]})
        return recs, side

    recs, side = build(train3, kept_res, lambda it: "val" if it["db_id"] in val_set else "train")
    drecs, dside = build(dev_ok, res_dev, lambda it: "dev")
    recs.update(drecs)
    side.update(dside)
    splits = ["train", "val", "dev"]
    if has_test:
        trecs, tside = build(test_ok, res_test, lambda it: "test", tdbinfo)
        recs.update(trecs)
        side.update(tside)
        splits.append("test")

    for sp in splits:
        write_jsonl(os.path.join(args.out_dir, f"{sp}.jsonl"), recs.get(sp, []))
        write_jsonl(os.path.join(args.out_dir, "gold_results", f"{sp}.jsonl"), side.get(sp, []))
        # *_nonempty: gold executed fine and returned >= 1 row (dev/test: a reporting subset, not a drop)
        write_jsonl(os.path.join(args.out_dir, f"{sp}_nonempty.jsonl"),
                    [r for r in recs.get(sp, []) if r["metadata"]["gold_is_empty"] is False])
    write_jsonl(os.path.join(args.out_dir, "dropped.jsonl"), dropped)
    with open(os.path.join(args.out_dir, "databases.json"), "w", encoding="utf-8") as f:
        json.dump(dbinfo, f, ensure_ascii=False, indent=1)
    if has_test:
        with open(os.path.join(args.out_dir, "test_databases.json"), "w", encoding="utf-8") as f:
            json.dump(tdbinfo, f, ensure_ascii=False, indent=1)
    for extra in ("tables.json", "test_tables.json"):
        if os.path.isfile(os.path.join(root, extra)) and (extra == "tables.json" or has_test):
            shutil.copy2(os.path.join(root, extra), os.path.join(args.out_dir, extra))

    def stats(rs):
        md = [r["metadata"] for r in rs]
        return {"n": len(md), "n_db": len({m["db_id"] for m in md}),
                "empty_gold": sum(1 for m in md if m["gold_is_empty"]),
                "order_by": sum(1 for m in md if m["has_order_by"]),
                "gold_exec_failed": sum(1 for m in md if not m["gold_exec_ok"]),
                "max_rows": max((m["gold_row_count"] or 0 for m in md), default=0),
                "by_source": dict(collections.Counter(m["source"] for m in md))}

    rep["steps"]["5_split"] = {"method": "db-disjoint, stratified by per-db question count (4 buckets), "
                                         "candidates = train_spider DBs only", "seed": args.seed,
                               "val_frac_target": args.val_frac, "val_dbs": val_db,
                               "val_max_empty_frac": args.val_max_empty_frac,
                               "excluded_from_val_by_empty_frac": {d: round(empty_frac[d], 3) for d in excl_db},
                               "val_db_empty_frac": {d: round(empty_frac[d], 3) for d in val_db},
                               "train_only_dbs(train_others)": other_db}
    rep["final"] = {sp: stats(recs.get(sp, [])) for sp in splits}
    empty_by_db = collections.Counter(r["metadata"]["db_id"] for r in recs.get("train", [])
                                      if r["metadata"]["gold_is_empty"])
    rep["train_empty_gold_by_db_top10"] = empty_by_db.most_common(10)
    rep["dropped_total"] = len(dropped)
    rep["dropped_by_reason"] = dict(collections.Counter(d["reason"] for d in dropped))
    rep["elapsed_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(args.out_dir, "clean_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    write_md_report(os.path.join(args.out_dir, "CLEAN_REPORT.md"), rep)
    print(json.dumps(rep["final"], indent=1))
    print("dropped:", rep["dropped_by_reason"])
    return rep


def write_md_report(path, rep):
    s = rep["steps"]
    L = ["# Spider 清洗报告（prep_spider.py 自动生成）", "",
         f"- Spider 根目录：`{rep['spider_root']}`", f"- 参数：`{json.dumps(rep['args'], ensure_ascii=False)}`",
         f"- 用时：{rep['elapsed_s']} s", "", "## 各步", ""]
    for k, v in s.items():
        L.append(f"- **{k}**：`{json.dumps(v, ensure_ascii=False)}`")
    L += ["", "## 最终集合", "", "| 集合 | 条数 | 数据库数 | 标准结果为空 | 含 ORDER BY | 标准 SQL 执行失败 | 最大结果行数 | 来源 |",
          "|---|---|---|---|---|---|---|---|"]
    for sp, st in rep["final"].items():
        L.append(f"| {sp} | {st['n']} | {st['n_db']} | {st['empty_gold']} | {st['order_by']} | "
                 f"{st['gold_exec_failed']} | {st['max_rows']} | {json.dumps(st['by_source'])} |")
    L += ["", f"- 剔除合计：{rep['dropped_total']}，按原因：`{json.dumps(rep['dropped_by_reason'], ensure_ascii=False)}`",
          f"- train 中标准结果为空最多的库（前 10）：`{rep['train_empty_gold_by_db_top10']}`",
          "- 明细：`dropped.jsonl`；标准结果全量：`gold_results/<split>.jsonl`；库信息：`databases.json`", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
