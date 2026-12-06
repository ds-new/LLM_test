#!/usr/bin/env python3
"""Build multi-question session records (one episode = K questions on the same database).

  python sessions.py --in train_nonempty.jsonl --out train_sess3.jsonl --k 3 --seed 20261129

Input: cleaned records in the v1 data format ({"id", "prompt", "label", "metadata": {db_id, db_path,
question, gold_sql, [evidence]}}). Output: one record per session:
  {"id": "sess-<db>-<n>", "prompt": "<questions joined>", "label": "<json list of gold SQL>",
   "metadata": {"db_id", "db_path", "questions": [{"id", "question", "gold_sql", "evidence"}...],
                "session_k": K}}
Rules: questions of one database are shuffled with a fixed seed and cut into consecutive groups of K;
two questions with the same normalised gold SQL never share a session (Spider has paraphrase pairs);
the remainder (< K questions) of each database is dropped and counted in the report.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys


def _norm(sql: str) -> str:
    return re.sub(r"\s+", " ", (sql or "").strip().rstrip(";")).lower()


def build_sessions(records: list[dict], k: int, seed: int = 20261129) -> tuple[list[dict], dict]:
    by_db: dict[str, list[dict]] = {}
    for r in records:
        md = r.get("metadata") or {}
        by_db.setdefault(md.get("db_id") or md.get("db_path"), []).append(r)
    rng = random.Random(seed)
    out, dropped = [], 0
    for db in sorted(by_db, key=str):
        pool = list(by_db[db])
        rng.shuffle(pool)
        n = 0
        while len(pool) >= k:
            group, rest, seen = [], [], set()
            for r in pool:
                g = _norm((r.get("metadata") or {}).get("gold_sql") or r.get("label"))
                if len(group) < k and g not in seen:
                    group.append(r)
                    seen.add(g)
                else:
                    rest.append(r)
            if len(group) < k:
                break
            pool = rest
            md0 = group[0]["metadata"]
            qs = [{"id": r.get("id"), "question": r["metadata"].get("question") or r.get("prompt"),
                   "gold_sql": r["metadata"].get("gold_sql") or r.get("label"),
                   "evidence": r["metadata"].get("evidence")} for r in group]
            meta = {"db_id": md0.get("db_id"), "db_path": md0.get("db_path"), "db_relpath": md0.get("db_relpath"),
                    "questions": qs, "session_k": k}
            out.append({"id": f"sess-{db}-{n}", "prompt": "\n".join(q["question"] for q in qs),
                        "label": json.dumps([q["gold_sql"] for q in qs], ensure_ascii=False), "metadata": meta})
            n += 1
        dropped += len(pool)
    return out, {"sessions": len(out), "questions_used": len(out) * k, "questions_dropped": dropped,
                 "databases": len(by_db)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261129)
    a = p.parse_args(argv)
    with open(a.inp) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    sess, rep = build_sessions(recs, a.k, a.seed)
    with open(a.out, "w") as f:
        for s in sess:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(json.dumps(rep), file=sys.stderr)
    return rep


if __name__ == "__main__":
    main()
