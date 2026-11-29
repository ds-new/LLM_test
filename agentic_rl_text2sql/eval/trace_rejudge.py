#!/usr/bin/env python3
"""Diagnostic (D13): how many TRAINING rewards were misjudged because of load (arl_eval). CPU only,
reads training artefacts only.

For every trajectory in <run-dir>/trace/trace.jsonl (written by rewards.write_trace during training:
rollout_id, id, correct, actions, submitted_sql, ...), re-execute the submitted SQL and the gold SQL
SERIALLY (fresh connection, no cache, --timeout s, as SPIDER_EVAL_SPEC) and re-judge with the reward's
own comparator (result_match.results_equal, canonical, order rule of the gold SQL). Compare with the
online 'correct' that the reward used.

Steps re-run after a resume appear twice in the trace; only the latest run of a rollout_id is kept.
NOT possible from the trace: per-turn execute_sql text / error_type (write_trace stores only the action
names), so the execute_sql timeout rate during training cannot be measured; reported as a proxy instead:
serial run time of the submitted and gold queries (how many are slow enough to be at risk under load).

  python trace_rejudge.py --run-dir ckpt/sqlrl_A_s1234 --data data/spider_clean/train_nonempty.jsonl \
      --out state/eval/trace_rejudge_A.json [--max-rollout N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict


def load_trace(path, max_rollout=None):
    """Latest run of each rollout_id (a resume re-runs steps after the last checkpoint)."""
    runs = defaultdict(list)
    last = None
    for line in open(path, errors="replace"):
        try:
            r = json.loads(line)
        except Exception:
            continue  # torn last line while training writes
        rid = int(r["rollout_id"])
        if max_rollout is not None and rid > max_rollout:
            continue
        if rid != last and rid in runs:
            runs[rid] = []
        last = rid
        runs[rid].append(r)
    return runs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data", required=True, help="the training jsonl (id -> db_path, gold_sql)")
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--slow", type=float, default=1.0, help="serial seconds above which a query is 'at risk'")
    p.add_argument("--max-rollout", type=int, default=None)
    p.add_argument("--complete-only", type=int, default=1, help="drop the newest rollout (may be half written)")
    a = p.parse_args(argv)
    import result_match
    import sql_env
    from sqlrl_config import resolve_db_path

    meta = {}
    for line in open(a.data):
        if line.strip():
            r = json.loads(line)
            md = r.get("metadata") or {}
            meta[r["id"]] = (resolve_db_path(md, None), md.get("gold_sql") or r["label"], md.get("db_id"))
    runs = load_trace(os.path.join(a.run_dir, "trace", "trace.jsonl"), a.max_rollout)
    rids = sorted(runs)
    if a.complete_only and len(rids) > 1:
        rids = rids[:-1]
    env = sql_env.SQLiteExecutor(sql_env.EnvConfig(timeout_s=a.timeout, max_workers=1))
    gold_cache, pred_cache = {}, {}

    def run(db, sql, cache):
        k = (db, sql)
        if k not in cache:
            res = env.execute(db, sql, use_cache=False)
            cache[k] = res
        return cache[k]

    t0 = time.monotonic()
    n = n_sub = 0
    o0r1, o1r0 = [], []
    by_db = Counter()
    gold_fail, pred_timeout, missing_id = [], 0, 0
    slow_gold, slow_pred = set(), set()
    per_rollout = {}
    for rid in rids:
        k_n = k_bad = 0
        for t in runs[rid]:
            if t.get("id") not in meta:
                missing_id += 1
                continue
            db, gold_sql, db_id = meta[t["id"]]
            n += 1
            k_n += 1
            online = int(t.get("correct") or 0)
            sub = t.get("submitted_sql")
            re_c = 0
            if sub is not None:
                n_sub += 1
                gold = run(db, gold_sql, gold_cache)
                if gold.elapsed_s > a.slow:
                    slow_gold.add((db_id, gold_sql))
                if not gold.ok or gold.truncated:
                    gold_fail.append({"id": t["id"], "db": db_id, "error": gold.error})
                else:
                    pred = run(db, sub, pred_cache)
                    if pred.elapsed_s > a.slow:
                        slow_pred.add((db_id, sub))
                    pred_timeout += int(pred.error_type == "timeout")
                    if pred.ok and not pred.truncated:
                        re_c = int(bool(result_match.results_equal(pred, gold, result_match.order_matters_for(gold_sql))))
            if online != re_c:
                k_bad += 1
                rec = {"rollout_id": rid, "id": t["id"], "db": db_id, "online": online, "rejudged": re_c,
                       "status": t.get("status"), "actions": t.get("actions"), "submitted_sql": (sub or "")[:300]}
                (o0r1 if re_c else o1r0).append(rec)
                by_db[db_id] += 1
        per_rollout[rid] = {"n": k_n, "mismatch": k_bad}
    env.shutdown()
    out = {
        "run_dir": a.run_dir, "rollouts": [rids[0], rids[-1]] if rids else None, "n_rollouts": len(rids),
        "trajectories": n, "submitted": n_sub, "missing_ids": missing_id,
        "online_wrong_rejudged_right": len(o0r1), "online_right_rejudged_wrong": len(o1r0),
        "mismatch_rate": (len(o0r1) + len(o1r0)) / n if n else None,
        "mismatch_rate_of_submitted": (len(o0r1) + len(o1r0)) / n_sub if n_sub else None,
        "top_dbs": by_db.most_common(10), "gold_fail_serial": gold_fail[:20], "n_gold_fail_serial": len(gold_fail),
        "pred_timeouts_serial": pred_timeout,
        "proxy_slow_queries": {"threshold_s": a.slow, "distinct_slow_gold": len(slow_gold),
                               "distinct_slow_pred": len(slow_pred),
                               "slow_gold_dbs": Counter(d for d, _ in slow_gold).most_common(10)},
        "examples_online_wrong_rejudged_right": o0r1[:10], "examples_online_right_rejudged_wrong": o1r0[:10],
        "per_rollout": per_rollout, "timeout_s": a.timeout, "seconds": round(time.monotonic() - t0, 1),
        "cannot_measure": "execute_sql timeout rate during training: trace.jsonl has no per-turn SQL/error_type",
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("n_rollouts", "rollouts", "trajectories", "submitted",
                                          "online_wrong_rejudged_right", "online_right_rejudged_wrong",
                                          "mismatch_rate", "top_dbs", "n_gold_fail_serial", "pred_timeouts_serial",
                                          "proxy_slow_queries", "seconds")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
