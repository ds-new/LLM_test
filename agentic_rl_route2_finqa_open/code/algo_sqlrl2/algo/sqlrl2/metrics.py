"""Capability metrics for v2 (DESIGN_V2.md section 5): exact definitions live here.

Task features (per question, computed from the gold SQL and the database, never shown to the model)
  gold_tables(q)   = user tables read by the gold SQL (authorizer SQLITE_READ events, sql_env.tables_read)
  literals(q)      = string literals in the gold SQL ('...' and "..." that are not identifiers of the db),
                     with LIKE wildcards stripped
  lookup(q)        = literals with >= 2 characters, not purely numeric, that do NOT occur verbatim
                     (case-sensitive) in the question or its evidence -> their stored form must be found
Reference shortest path ("L*", a heuristic, not a proven lower bound)
  single question:  L* = 1 (list_tables) + |gold_tables| (one describe_table or sample_rows per table)
                         + |lookup| (one search_values or sample_rows per literal) + 1 (submit_sql)
  session of K:     L* = 1 + |union of gold_tables| + sum_q |lookup(q)| + K
  reference mode:   L* = |lookup| + K   (schema given)
  Why heuristic: a model may guess table names (skip list_tables), one sample_rows may reveal two literals,
  one execute_sql may replace describe + sample. Report n_calls - L* as "excess", and also n_calls / L*.
Per-trajectory behaviour (from the episode log)
  dup_rate           duplicate calls / calls
  invalid_rate       invalid calls / calls (bad JSON, unknown tool, bad arguments, re-answer)
  error_rate         tool calls whose execution failed (SQL error, unknown table, ...) / calls
  irrelevant_view    describe_table + sample_rows calls on tables outside the gold tables / such calls
  coverage           |gold tables looked at (describe / sample / execute) before the first submission| / |gold|
  budget_use         calls / budget;  unsubmitted = not all questions answered;  blind_submit (episode.py)
"""

from __future__ import annotations

import random
import re

import sql_tools as T

_LIT_RE = re.compile(r"'((?:[^']|'')*)'|\"((?:[^\"]|\"\")*)\"")


def gold_tables(env, db_path: str, gold_sql: str) -> frozenset:
    r = env.execute(db_path, gold_sql)
    return r.tables_read if r.ok else frozenset()


def literals(gold_sql: str, catalog: T.Catalog | None = None) -> list[str]:
    idents = set()
    if catalog is not None:
        for t in catalog.tables.values():
            idents.add(t.name.lower())
            idents.update(str(c[0]).lower() for c in t.columns)
    out = []
    for m in _LIT_RE.finditer(gold_sql):
        if m.group(1) is not None:
            v = m.group(1).replace("''", "'")
        else:
            v = m.group(2).replace('""', '"')
            if v.lower() in idents:
                continue  # a quoted identifier, not a string
        v = v.strip("%").strip()
        if v:
            out.append(v)
    return out


def needs_lookup(lits: list[str], question: str, evidence: str | None = None) -> list[str]:
    text = question + "\n" + (evidence or "")
    out = []
    for v in lits:
        if len(v) < 2 or re.fullmatch(r"[-+]?\d+(\.\d+)?", v):
            continue
        if v not in text and v not in out:
            out.append(v)
    return out


def question_features(env, db_path: str, question: str, gold_sql: str, evidence: str | None = None) -> dict:
    cat = T.get_catalog(db_path)
    g = gold_tables(env, db_path, gold_sql)
    lits = literals(gold_sql, cat)
    lk = needs_lookup(lits, question, evidence)
    return {"gold_tables": sorted(g), "n_gold_tables": len(g), "literals": lits, "lookup": lk,
            "n_lookup": len(lk), "db_tables": len(cat.tables)}


def shortest_path(features: list[dict], mode: str = "explore") -> int:
    k = len(features)
    lookups = sum(f["n_lookup"] for f in features)
    if mode == "reference":
        return lookups + k
    union = set()
    for f in features:
        union.update(f["gold_tables"])
    return 1 + len(union) + lookups + k


def trajectory_behaviour(info: dict, features: list[dict]) -> dict:
    turns = info["turns"]
    summ = info["summary"]
    calls = [t for t in turns if t["action"] in ("tool", "submit", "invalid", "duplicate", "unavailable")]
    n = len(calls)
    gold = set()
    for f in features:
        gold.update(f["gold_tables"])
    views = [t for t in turns if t["action"] == "tool" and t["tool"] in ("describe_table", "sample_rows") and t["ok"]]
    irrelevant = [t for t in views if not set(t.get("tables") or ()) & gold]
    first_sub = next((i for i, t in enumerate(turns) if t["action"] == "submit"), len(turns))
    looked = set()
    for t in turns[:first_sub]:
        if t["action"] == "tool" and t["tool"] in ("describe_table", "sample_rows", "execute_sql") and t["ok"]:
            looked.update(t.get("tables") or ())
    L = shortest_path(features, info.get("mode", "explore"))
    counts = summ.get("tool_counts", {})
    return {
        "n_calls": summ["n_calls"],
        "L_star": L,
        "excess": summ["n_calls"] - L,
        "ratio": summ["n_calls"] / L if L else None,
        "dup_rate": summ["n_duplicate"] / n if n else 0.0,
        "invalid_rate": summ["n_invalid"] / n if n else 0.0,
        "error_rate": summ["n_tool_errors"] / n if n else 0.0,
        "irrelevant_view": (len(irrelevant) / len(views)) if views else None,
        "coverage": (len(looked & gold) / len(gold)) if gold else None,
        "budget_use": summ["budget_use"],
        "unsubmitted": not summ["submitted"],
        "blind_submit": summ["blind_submit"],
        "used_search": counts.get("search_values", 0) > 0,
        "tool_counts": counts,
        "needs_lookup": any(f["n_lookup"] for f in features),
        "n_gold_tables": len(gold),
    }


# ----------------------------------------------------------------------------- aggregation
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def aggregate(rows: list[dict]) -> dict:
    """rows: one per episode with keys correct (0..1), db_id, behaviour (trajectory_behaviour output)."""
    rows = [r for r in rows if not r.get("gold_error")]
    if not rows:
        return {"n": 0}
    b = [r["behaviour"] for r in rows]
    out = {
        "n": len(rows),
        "acc": _mean([r["correct"] for r in rows]),
        "n_calls": _mean([x["n_calls"] for x in b]),
        "L_star": _mean([x["L_star"] for x in b]),
        "excess": _mean([x["excess"] for x in b]),
        "ratio": _mean([x["ratio"] for x in b]),
        "dup_rate": _mean([x["dup_rate"] for x in b]),
        "invalid_rate": _mean([x["invalid_rate"] for x in b]),
        "error_rate": _mean([x["error_rate"] for x in b]),
        "irrelevant_view": _mean([x["irrelevant_view"] for x in b]),
        "coverage": _mean([x["coverage"] for x in b]),
        "budget_use": _mean([x["budget_use"] for x in b]),
        "unsubmitted": _mean([float(x["unsubmitted"]) for x in b]),
        "blind_submit": _mean([float(x["blind_submit"]) for x in b]),
    }
    # accuracy vs required steps (decay curve)
    buckets = {}
    for r, x in zip(rows, b):
        buckets.setdefault(x["L_star"], []).append(r["correct"])
    out["acc_by_L_star"] = {str(k): {"n": len(v), "acc": sum(v) / len(v)} for k, v in sorted(buckets.items())}
    # tool selection conditional on task features
    lk = [x for x in b if x["needs_lookup"]]
    nlk = [x for x in b if not x["needs_lookup"]]
    out["search_rate_lookup"] = _mean([float(x["used_search"]) for x in lk])
    out["search_rate_no_lookup"] = _mean([float(x["used_search"]) for x in nlk])
    if out["search_rate_lookup"] is not None and out["search_rate_no_lookup"] is not None:
        out["search_selectivity"] = out["search_rate_lookup"] - out["search_rate_no_lookup"]
    tools = ("list_tables", "describe_table", "sample_rows", "search_values", "execute_sql", "submit_sql")
    out["calls_per_episode"] = {t: _mean([float(x["tool_counts"].get(t, 0)) for x in b]) for t in tools}
    return out


def paired_delta(rows_a: list[dict], rows_b: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """acc(a) - acc(b) over the items present in both (matched by 'id'), with a database-cluster bootstrap
    95% interval (resample databases with replacement). Used for tool ablation (a = full, b = ablated)."""
    A = {r["id"]: r for r in rows_a if not r.get("gold_error")}
    B = {r["id"]: r for r in rows_b if not r.get("gold_error")}
    ids = sorted(set(A) & set(B))
    if not ids:
        return {"n": 0}
    by_db = {}
    for i in ids:
        by_db.setdefault(A[i].get("db_id"), []).append(A[i]["correct"] - B[i]["correct"])
    d = sum(sum(v) for v in by_db.values()) / len(ids)
    rng = random.Random(seed)
    dbs = list(by_db)
    boots = []
    for _ in range(n_boot):
        pick = [by_db[rng.choice(dbs)] for _ in dbs]
        m = sum(len(v) for v in pick)
        boots.append(sum(sum(v) for v in pick) / m)
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    return {"n": len(ids), "n_db": len(dbs), "delta": d, "ci95": [lo, hi],
            "a_only": sum(1 for i in ids if A[i]["correct"] > B[i]["correct"]),
            "b_only": sum(1 for i in ids if B[i]["correct"] > A[i]["correct"])}
