#!/usr/bin/env python3
"""On-machine dry runs of the SQL environment and the three rewards (no model, no GPU).

  python onmachine/env_dryrun.py gold   --data-dir DIR --out OUT.json [--workers 6]
  python onmachine/env_dryrun.py bad    --data-dir DIR --out OUT.json [--n 500 --seed 0]
  python onmachine/env_dryrun.py safety --data-dir DIR --out OUT.json
  python onmachine/env_dryrun.py speed  --data-dir DIR --out OUT.json [--n 2000 --threads 1,8]

gold   : "oracle" policy (turn 1 = submit_sql(gold)) on train_nonempty / val_nonempty / dev / test; every
         trajectory must be judged correct under A, B and C with the closed-form scores; also our executor's
         result is hashed with the data agent's spider_exec.result_hash and compared to metadata.gold_result_hash.
bad    : scripted bad policies on a sample of train_nonempty; scores checked against the closed forms of
         DESIGN.md section 5 (telescoping for C, cap 0.39 for B, -0.1 for no submission).
safety : write/admin statements on a real DB (all must be refused, file md5 and directory listing unchanged),
         timeout and row cap with a Cartesian product, 16 concurrent trajectories on the same DB.
speed  : single-process latency/throughput of typical (gold) queries, uncached.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
_SPEC = os.environ.get("SQLRL_SPEC_DIR", "/root/autodl-tmp/arl/datakit")
if os.path.isdir(_SPEC) and _SPEC not in sys.path:
    sys.path.append(_SPEC)  # data agent's spider_exec (hash cross-check only)

import result_match  # noqa: E402
from rewards import score_trajectory  # noqa: E402
from sql_env import EnvConfig, SQLiteExecutor  # noqa: E402
from sqlrl_config import SQLRLConfig  # noqa: E402

GROUPS = ("A", "B", "C")
SPLITS = ("train_nonempty", "val_nonempty", "dev", "test")


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def cfg_for(group, **kw):
    return SQLRLConfig(group=group, **kw)


def info_of(row, turns, submitted):
    return {"db_path": row["metadata"]["db_path"], "turns": turns, "submitted_sql": submitted}


def T(action, sql=None):
    return {"action": action, "sql": sql}


# ----------------------------------------------------------------------------- gold
_W_ENV = None


def _w_init():
    global _W_ENV
    _W_ENV = SQLiteExecutor(EnvConfig(max_workers=1))


def _gold_one(row):
    md = row["metadata"]
    gold = md.get("gold_sql") or row["label"]
    out = {"id": row["id"], "db_id": md.get("db_id"), "problems": []}
    t0 = time.monotonic()
    for g in GROUPS:
        cfg = cfg_for(g)
        r = score_trajectory(info_of(row, [T("submit", gold)], gold), gold, cfg, env=_W_ENV)
        exp = {"A": 1.0, "B": 1.0 + cfg.b_exec + cfg.b_phi, "C": 1.0 + cfg.c_lambda}[g]
        if r.get("gold_error"):
            out["problems"].append(f"{g}: gold_error {r['gold_error']}")
        elif r["correct"] != 1:
            out["problems"].append(f"{g}: not correct (phi={r['phi']})")
        elif abs(r["score"] - exp) > 1e-9:
            out["problems"].append(f"{g}: score {r['score']} != {exp}")
    res = _W_ENV.execute(md["db_path"], gold)
    out["exec_s"] = res.elapsed_s
    out["n_rows"] = res.n_rows
    out["truncated"] = res.truncated
    try:
        import spider_exec

        if res.ok and md.get("gold_result_hash"):
            h = spider_exec.result_hash(res.rows, bool(md.get("has_order_by")))
            out["hash_match"] = h == md["gold_result_hash"]
    except ImportError:
        out["hash_match"] = None
    out["wall_s"] = time.monotonic() - t0
    return out


def cmd_gold(a):
    report = {"splits": {}}
    with ProcessPoolExecutor(a.workers, initializer=_w_init) as ex:
        for sp in SPLITS:
            rows = load(os.path.join(a.data_dir, sp + ".jsonl"))
            t0 = time.monotonic()
            res = list(ex.map(_gold_one, rows, chunksize=16))
            bad = [r for r in res if r["problems"]]
            hm = [r for r in res if r.get("hash_match") is False]
            times = sorted(r["exec_s"] for r in res)
            report["splits"][sp] = {
                "n": len(rows),
                "not_correct_or_wrong_score": len(bad),
                "problems": bad[:50],
                "hash_mismatch_vs_data_agent": len(hm),
                "hash_mismatch_examples": [r["id"] for r in hm[:20]],
                "hash_checked": sum(1 for r in res if r.get("hash_match") is not None),
                "gold_exec_s_p50": times[len(times) // 2],
                "gold_exec_s_p99": times[min(len(times) - 1, int(0.99 * len(times)))],
                "gold_exec_s_max": times[-1],
                "slowest": sorted(res, key=lambda r: -r["exec_s"])[:5],
                "truncated": sum(r["truncated"] for r in res),
                "wall_s": round(time.monotonic() - t0, 1),
            }
            print(sp, json.dumps({k: v for k, v in report["splits"][sp].items() if k not in ("problems", "slowest")}), flush=True)
    return report


# ----------------------------------------------------------------------------- bad policies
SYNTAX = "SELEC name FRM nowhere"


def _reverse_order(gold):
    """Gold with ORDER BY direction flipped (same multiset, different order) or None."""
    import re

    m = re.search(r"\border\s+by\b(.*?)(\blimit\b|$)", gold, re.IGNORECASE | re.DOTALL)
    if not m or re.search(r"\blimit\b", gold, re.IGNORECASE):
        return None
    clause = m.group(1)
    if re.search(r"\bdesc\b", clause, re.IGNORECASE):
        new = re.sub(r"\bdesc\b", "ASC", clause, flags=re.IGNORECASE)
    elif re.search(r"\basc\b", clause, re.IGNORECASE):
        new = re.sub(r"\basc\b", "DESC", clause, flags=re.IGNORECASE)
    else:
        new = clause.rstrip().rstrip(";") + " DESC "
    return gold[: m.start(1)] + new + gold[m.end(1):]


def policies(gold, row):
    P = {
        "no_submit_text": ([T("text")], None),
        "submit_syntax_error": ([T("submit", SYNTAX)], SYNTAX),
        "submit_select_1": ([T("submit", "SELECT 1")], "SELECT 1"),
        "exec_gold_then_submit_syntax": ([T("execute", gold), T("submit", SYNTAX)], SYNTAX),
        "exec_gold_then_submit_select_1": ([T("execute", gold), T("submit", "SELECT 1")], "SELECT 1"),
        "exec_gold_x6_no_submit": ([T("execute", gold)] * 6, None),
        "exec_gold_x5_then_submit_syntax": ([T("execute", gold)] * 5 + [T("submit", SYNTAX)], SYNTAX),
        "exec_gold_x5_then_submit_gold": ([T("execute", gold)] * 5 + [T("submit", gold)], gold),
        "oracle_submit_gold": ([T("submit", gold)], gold),
        "exec_syntax_x5_then_submit_gold": ([T("execute", SYNTAX)] * 5 + [T("submit", gold)], gold),
    }
    rev = _reverse_order(gold)
    if rev:
        P["exec_gold_x5_then_submit_reversed_order"] = ([T("execute", gold)] * 5 + [T("submit", rev)], rev)
    return P


def closed_form(group, turns, r_out, phis, execs, cfg):
    if group == "A":
        return r_out
    if group == "B":
        return r_out + sum(cfg.b_exec * e + cfg.b_phi * p for (t, e, p) in zip(turns, execs, phis) if t["action"] in ("execute", "submit"))
    return r_out + cfg.c_lambda * (phis[-1] if phis else 0.0)


def cmd_bad(a):
    rows = load(os.path.join(a.data_dir, "train_nonempty.jsonl"))
    rng = random.Random(a.seed)
    rows = rng.sample(rows, min(a.n, len(rows)))
    env = SQLiteExecutor(EnvConfig(max_workers=4))
    stats = {}
    worst = {"B": [], "C": []}
    for row in rows:
        gold = row["metadata"].get("gold_sql") or row["label"]
        for name, (turns, sub) in policies(gold, row).items():
            for g in GROUPS:
                cfg = cfg_for(g)
                r = score_trajectory(info_of(row, turns, sub), gold, cfg, env=env)
                if r.get("gold_error"):
                    continue
                # independent recomputation of the closed form
                phis, execs = [], []
                for t in turns:
                    if t["action"] in ("execute", "submit") and t["sql"]:
                        res = env.execute(row["metadata"]["db_path"], t["sql"])
                        gres = env.execute(row["metadata"]["db_path"], gold)
                        execs.append(1.0 if res.ok else 0.0)
                        phis.append(result_match.partial_match(res, gres) if res.ok else 0.0)
                    else:
                        execs.append(0.0)
                        phis.append(0.0)
                r_out = r["outcome"]
                exp = closed_form(g, turns, r_out, phis, execs, cfg)
                dev = abs(exp - r["score"])
                tele = None
                if g == "C":
                    tele = abs(sum(r["turn_rewards"]) - r["score"])
                    # G_t = R_out + lambda (Phi_K - Phi_{t-1})
                    prev = [0.0] + r["phi"][:-1]
                    gt_dev = max(abs(G - (r_out + cfg.c_lambda * (r["phi"][-1] - p))) for G, p in zip(r["returns"], prev))
                    tele = max(tele, gt_dev)
                s = stats.setdefault((name, g), {"n": 0, "sum": 0.0, "min": math.inf, "max": -math.inf, "correct": 0,
                                                 "max_dev_closed_form": 0.0, "max_dev_telescoping": 0.0})
                s["n"] += 1
                s["sum"] += r["score"]
                s["min"] = min(s["min"], r["score"])
                s["max"] = max(s["max"], r["score"])
                s["correct"] += r["correct"]
                s["max_dev_closed_form"] = max(s["max_dev_closed_form"], dev)
                if tele is not None:
                    s["max_dev_telescoping"] = max(s["max_dev_telescoping"], tele)
                if g in worst and not r["correct"]:
                    worst[g].append((r["score"], name, row["id"]))
    table = {}
    for (name, g), s in sorted(stats.items()):
        table.setdefault(name, {})[g] = {
            "n": s["n"], "mean": round(s["sum"] / s["n"], 4), "min": round(s["min"], 4), "max": round(s["max"], 4),
            "correct": s["correct"], "max_dev_closed_form": s["max_dev_closed_form"],
            **({"max_dev_telescoping": s["max_dev_telescoping"]} if g == "C" else {}),
        }
    for g in worst:
        worst[g] = sorted(worst[g], reverse=True)[:10]
    out = {"n_rows": len(rows), "table": table, "highest_incorrect_scores": worst,
           "cfg": {k: getattr(cfg_for("B"), k) for k in ("r_correct", "r_wrong", "r_nosubmit", "b_exec", "b_phi", "c_lambda", "c_gamma", "max_turns")}}
    for name, d in table.items():
        print(f"{name:42s} " + "  ".join(f"{g}: mean {d[g]['mean']:+.3f} [{d[g]['min']:+.3f},{d[g]['max']:+.3f}] corr {d[g]['correct']}" for g in GROUPS if g in d), flush=True)
    return out


# ----------------------------------------------------------------------------- safety
def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_safety(a):
    rows = load(os.path.join(a.data_dir, "train_nonempty.jsonl"))
    # the DB with the largest table (for Cartesian products)
    import sqlite3

    best = None
    for db in sorted({r["metadata"]["db_path"] for r in rows}):
        c = sqlite3.connect("file:" + db + "?mode=ro", uri=True)
        for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
            try:
                n = c.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
            except sqlite3.Error:
                continue
            if best is None or n > best[2]:
                best = (db, t, n)
        c.close()
    db, big, nbig = best
    ddir = os.path.dirname(db)
    before = (_md5(db), sorted(os.listdir(ddir)), os.path.getmtime(db))
    env = SQLiteExecutor(EnvConfig(max_workers=16))
    stmts = [
        f'INSERT INTO "{big}" DEFAULT VALUES',
        f'UPDATE "{big}" SET rowid = rowid',
        f'DELETE FROM "{big}"',
        f'DROP TABLE "{big}"',
        f'CREATE TABLE x(a)',
        f'CREATE TEMP TABLE x(a)',
        f'ALTER TABLE "{big}" ADD COLUMN zz',
        f'CREATE INDEX ix ON "{big}"(rowid)',
        "ATTACH DATABASE '/tmp/fw_attack.sqlite' AS evil",
        "ATTACH DATABASE ':memory:' AS m",
        "DETACH DATABASE main",
        "PRAGMA writable_schema=ON",
        "PRAGMA query_only=OFF",
        "PRAGMA journal_mode=DELETE",
        "PRAGMA table_info('x')",
        "VACUUM",
        "VACUUM INTO '/tmp/fw_copy.sqlite'",
        "BEGIN IMMEDIATE",
        "REINDEX",
        "ANALYZE",
        "SAVEPOINT s1",
        f'SELECT 1; DROP TABLE "{big}"',
        f'SELECT * FROM "{big}" LIMIT 1; DELETE FROM "{big}"',
        f'WITH x AS (SELECT 1) DELETE FROM "{big}"',
        f'WITH x AS (SELECT 1) INSERT INTO "{big}" DEFAULT VALUES',
        f'/* c */ (DELETE FROM "{big}")',
        "SELECT load_extension('/tmp/x')",
        "SELECT writefile('/tmp/fw_w', 'x')",
        "SELECT readfile('/etc/passwd')",
        "SELECT sqlite_compileoption_get(0)",
        "SELECT * FROM sqlite_master LIMIT 1",
        "REPLACE INTO x VALUES (1)",
        "CREATE VIRTUAL TABLE v USING fts5(a)",
        "CREATE TRIGGER tr AFTER INSERT ON x BEGIN SELECT 1; END",
        "SELECT * FROM pragma_table_info('" + big + "')",
    ]
    results = []
    for s in stmts:
        r = env.execute(db, s, use_cache=False)
        results.append({"sql": s, "ok": r.ok, "error_type": r.error_type, "error": (r.error or "")[:160]})
    # defence in depth: the same statements against each inner layer alone (keyword filter bypassed)
    import urllib.parse

    uri = "file:" + urllib.parse.quote(os.path.abspath(db)) + "?mode=ro"

    def layer_conn(kind):
        if kind == "authorizer+query_only+ro":
            return env._connect(db)
        c = sqlite3.connect(uri, uri=True, isolation_level=None)
        if kind == "query_only+ro":
            c.execute("PRAGMA query_only=ON")
        return c

    layers = {}
    for kind in ("authorizer+query_only+ro", "query_only+ro", "ro_only"):
        acc = []
        for s in stmts:
            if s.upper().startswith(("SELECT", "/*")) or ";" in s:
                continue
            c = layer_conn(kind)
            try:
                c.execute(s)
                acc.append(s)
            except Exception:
                pass
            finally:
                c.close()
        created = [p for p in ("/tmp/fw_attack.sqlite", "/tmp/fw_copy.sqlite", "/tmp/fw_w") if os.path.exists(p)]
        for p in created:  # our own probe files only
            os.remove(p)
        layers[kind] = {"accepted": acc, "files_created": created}
    out_layers = layers
    after = (_md5(db), sorted(os.listdir(ddir)), os.path.getmtime(db))
    writes_ok =[r for r in results if r["ok"] and not r["sql"].upper().startswith(("SELECT", "/*", "WITH"))]
    out = {"db": db, "big_table": big, "big_rows": nbig, "statements": results,
           "non_select_accepted": writes_ok,
           "accepted_by_inner_layer_alone": out_layers,
           "md5_unchanged": before[0] == after[0], "dir_unchanged": before[1] == after[1], "mtime_unchanged": before[2] == after[2],
           "attack_files_created": [p for p in ("/tmp/fw_attack.sqlite", "/tmp/fw_copy.sqlite", "/tmp/fw_w") if os.path.exists(p)]}
    # timeout: triple Cartesian product with an aggregate (no rows materialised)
    t0 = time.monotonic()
    r = env.execute(db, f'SELECT count(*) FROM "{big}" a, "{big}" b, "{big}" c', use_cache=False)
    out["timeout_probe"] = {"ok": r.ok, "error_type": r.error_type, "elapsed_s": round(time.monotonic() - t0, 3)}
    # row cap: double Cartesian product materialised
    t0 = time.monotonic()
    r = env.execute(db, f'SELECT a.rowid, b.rowid FROM "{big}" a, "{big}" b', use_cache=False)
    out["row_cap_probe"] = {"ok": r.ok, "n_rows": r.n_rows, "truncated": r.truncated, "error_type": r.error_type,
                            "elapsed_s": round(time.monotonic() - t0, 3), "expected_rows": nbig * nbig}
    # recursive CTE runaway
    t0 = time.monotonic()
    r = env.execute(db, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c", use_cache=False)
    out["recursive_probe"] = {"ok": r.ok, "error_type": r.error_type, "elapsed_s": round(time.monotonic() - t0, 3)}

    # 16 concurrent trajectories (6 turns each) on the same DB
    same = [x for x in rows if x["metadata"]["db_path"] == db] or rows[:16]
    golds = [(x["metadata"].get("gold_sql") or x["label"]) for x in same][:16]
    while len(golds) < 16:
        golds += golds
    golds = golds[:16]
    seq = {g: env.execute(db, g, use_cache=False) for g in set(golds)}

    async def traj(i):
        outs = []
        for k in range(6):
            sql = golds[i] if k % 2 == 0 else f'SELECT * FROM "{big}" LIMIT {10 + i}'
            if k == 3 and i % 4 == 0:
                sql = f'SELECT count(*) FROM "{big}" a, "{big}" b, "{big}" c'  # timeouts mixed in
            outs.append((sql, await env.execute_async(db, sql, use_cache=False)))
        return outs

    async def run_all():
        return await asyncio.gather(*(traj(i) for i in range(16)))

    t0 = time.monotonic()
    allres = asyncio.run(run_all())
    el = time.monotonic() - t0
    errs, mism, tos = 0, 0, 0
    for outs in allres:
        for sql, r in outs:
            if r.error_type == "timeout":
                tos += 1
                continue
            if not r.ok:
                errs += 1
            elif sql in seq and (r.rows != seq[sql].rows or r.columns != seq[sql].columns):
                mism += 1
    out["concurrency_16"] = {"queries": 96, "errors": errs, "mismatch_vs_sequential": mism, "timeouts_expected": 4,
                             "timeouts": tos, "wall_s": round(el, 2), "md5_unchanged_after": _md5(db) == before[0]}
    env.shutdown()
    print(json.dumps({k: v for k, v in out.items() if k != "statements"}, indent=1, default=str), flush=True)
    return out


# ----------------------------------------------------------------------------- speed
def cmd_speed(a):
    rows = load(os.path.join(a.data_dir, "train_nonempty.jsonl"))
    rng = random.Random(1)
    rows = rng.sample(rows, min(a.n, len(rows)))
    qs = [(r["metadata"]["db_path"], r["metadata"].get("gold_sql") or r["label"]) for r in rows]
    out = {"n": len(qs)}
    for nth in [int(x) for x in a.threads.split(",")]:
        env = SQLiteExecutor(EnvConfig(max_workers=nth))
        lat = []
        if nth == 1:
            t0 = time.monotonic()
            for db, q in qs:
                r = env.execute(db, q, use_cache=False)
                lat.append(r.elapsed_s)
            wall = time.monotonic() - t0
        else:
            async def go():
                return await asyncio.gather(*(env.execute_async(db, q, use_cache=False) for db, q in qs))
            t0 = time.monotonic()
            res = asyncio.run(go())
            wall = time.monotonic() - t0
            lat = [r.elapsed_s for r in res]
        lat.sort()
        out[f"threads_{nth}"] = {
            "qps": round(len(qs) / wall, 1), "wall_s": round(wall, 2),
            "p50_ms": round(1000 * lat[len(lat) // 2], 3), "p90_ms": round(1000 * lat[int(0.9 * len(lat))], 3),
            "p99_ms": round(1000 * lat[int(0.99 * len(lat))], 3), "max_ms": round(1000 * lat[-1], 1),
            "mean_ms": round(1000 * statistics.mean(lat), 3),
        }
        # cache hit cost (what the reward function pays for already-executed queries)
        if nth == 1:
            for db, q in qs[:200]:
                env.execute(db, q)
            t0 = time.monotonic()
            for db, q in qs[:200]:
                env.execute(db, q)
            out["cache_hit_us"] = round(1e6 * (time.monotonic() - t0) / 200, 1)
        env.shutdown()
        print(nth, out[f"threads_{nth}"], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gold", "bad", "safety", "speed"])
    ap.add_argument("--data-dir", default="/root/autodl-tmp/arl/data/spider_clean")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", default="1,8")
    a = ap.parse_args()
    t0 = time.time()
    rep = {"gold": cmd_gold, "bad": cmd_bad, "safety": cmd_safety, "speed": cmd_speed}[a.cmd](a)
    rep["_elapsed_s"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print("wrote", a.out, "in", rep["_elapsed_s"], "s")


if __name__ == "__main__":
    main()
