"""Shared Spider SQL execution + result comparison (stdlib only).

Used by prep_spider.py (cleaning), and meant to be imported by the framework agent
(reward) and the eval agent (evaluation) so that all three agree on what "same result"
means. The rules are specified in SPIDER_EVAL_SPEC.md; keep the two in sync.

Two comparison modes:
  * "strict"    -- a deterministic re-implementation of test-suite-sql-eval's result_eq
                   (taoyds/test-suite-sql-eval exec_eval.py): raw Python values, bag
                   semantics, column permutation allowed, row order compared iff the gold
                   SQL contains "order by".
  * "canonical" -- same structure, but every cell is normalised first (int/float unify,
                   floats rounded to FLOAT_SIG significant digits, bytes -> hex). Intended
                   for the RL reward; eval reports both.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence
from urllib.parse import quote

FLOAT_SIG = 10            # significant digits kept for non-integral floats (canonical mode)
DEFAULT_TIMEOUT_S = 10.0  # per-query wall clock limit
DEFAULT_MAX_ROWS = 100_000
_PROGRESS_EVERY = 10_000  # sqlite VM instructions between timeout checks

_ORDER_BY_RE = re.compile(r"\border\s+by\b", re.IGNORECASE)


# --------------------------------------------------------------------------- execution
_DENY = {getattr(sqlite3, n) for n in (
    "SQLITE_ATTACH", "SQLITE_DETACH", "SQLITE_INSERT", "SQLITE_UPDATE", "SQLITE_DELETE",
    "SQLITE_CREATE_TABLE", "SQLITE_CREATE_INDEX", "SQLITE_CREATE_VIEW", "SQLITE_CREATE_TRIGGER",
    "SQLITE_CREATE_TEMP_TABLE", "SQLITE_CREATE_TEMP_VIEW", "SQLITE_CREATE_TEMP_INDEX",
    "SQLITE_CREATE_TEMP_TRIGGER", "SQLITE_CREATE_VTABLE", "SQLITE_DROP_TABLE", "SQLITE_DROP_INDEX",
    "SQLITE_DROP_VIEW", "SQLITE_DROP_TRIGGER", "SQLITE_DROP_TEMP_TABLE", "SQLITE_DROP_TEMP_VIEW",
    "SQLITE_DROP_TEMP_INDEX", "SQLITE_DROP_TEMP_TRIGGER", "SQLITE_DROP_VTABLE", "SQLITE_ALTER_TABLE",
    "SQLITE_REINDEX", "SQLITE_ANALYZE") if hasattr(sqlite3, n)}
# read-only PRAGMAs that are allowed (anything else, e.g. PRAGMA query_only=OFF, is denied)
_PRAGMA_NOARG_OK = {"quick_check", "integrity_check", "database_list", "table_list"}
_PRAGMA_TABLE_OK = {"table_info", "table_xinfo", "index_list", "index_info", "foreign_key_list"}


def _authorizer(action, arg1, arg2, dbname, source):
    if action in _DENY:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_PRAGMA:
        name = (arg1 or "").lower()
        if (name in _PRAGMA_NOARG_OK and arg2 is None) or name in _PRAGMA_TABLE_OK:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def open_ro(db_path: str) -> sqlite3.Connection:
    """Open an SQLite file strictly read-only (URI mode=ro + PRAGMA query_only)."""
    if not os.path.isfile(db_path):
        raise FileNotFoundError(db_path)
    uri = "file:" + quote(os.path.abspath(db_path)) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only=ON")
    conn.set_authorizer(_authorizer)
    # Spider has a few non-UTF-8 TEXT cells; test-suite decodes with errors="ignore".
    conn.text_factory = lambda b: b.decode("utf-8", errors="ignore")
    return conn


@dataclass
class ExecResult:
    ok: bool
    rows: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    error: str | None = None
    timed_out: bool = False
    truncated: bool = False   # more than max_rows rows existed
    elapsed_s: float = 0.0


def execute(conn: sqlite3.Connection, sql: str, timeout_s: float = DEFAULT_TIMEOUT_S,
            max_rows: int | None = DEFAULT_MAX_ROWS) -> ExecResult:
    """Run one statement with a wall-clock timeout and a row cap. Never raises for SQL errors."""
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    state = {"timed_out": False}

    def _progress():
        if time.monotonic() > deadline:
            state["timed_out"] = True
            return 1  # non-zero -> sqlite interrupts the statement
        return 0

    conn.set_progress_handler(_progress, _PROGRESS_EVERY)
    cur = None
    try:
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in (cur.description or [])]
        rows: list = []
        truncated = False
        while True:
            batch = cur.fetchmany(1000)
            if not batch:
                break
            rows.extend(batch)
            if max_rows is not None and len(rows) > max_rows:
                rows = rows[:max_rows]
                truncated = True
                break
        return ExecResult(True, [tuple(r) for r in rows], cols, None, False, truncated,
                          time.monotonic() - t0)
    except Exception as e:  # sqlite3.Error, ProgrammingError (multi statement), Warning ...
        timed_out = state["timed_out"]
        msg = "timeout" if timed_out else f"{type(e).__name__}: {e}"
        return ExecResult(False, [], [], msg, timed_out, False, time.monotonic() - t0)
    finally:
        if cur is not None:
            try:
                cur.close()
            except Exception:
                pass
        conn.set_progress_handler(None, 0)


def get_schema_ddl(conn: sqlite3.Connection) -> str:
    """CREATE statements of all user tables and views, in sqlite_master order."""
    cur = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type IN ('table','view') AND sql IS NOT NULL "
        "AND name NOT LIKE 'sqlite_%' ORDER BY rowid")
    return ";\n\n".join(r[0].strip().rstrip(";") for r in cur.fetchall()) + ";"


# --------------------------------------------------------------------------- normalisation
def gold_order_matters(gold_sql: str, mode: str = "canonical") -> bool:
    """test-suite: 'order by' in g_str.lower() (anywhere, also in subqueries).
    canonical additionally tolerates arbitrary whitespace between ORDER and BY."""
    if mode == "strict":
        return "order by" in gold_sql.lower()
    return bool(_ORDER_BY_RE.search(gold_sql))


def norm_cell(v: Any) -> Any:
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return "__NaN__"
        if math.isinf(v):
            return "__+Inf__" if v > 0 else "__-Inf__"
        if v == int(v) and abs(v) < 2 ** 53:
            return int(v)
        r = float(f"{v:.{FLOAT_SIG}g}")
        return int(r) if r == int(r) and abs(r) < 2 ** 53 else r
    if isinstance(v, (bytes, bytearray, memoryview)):
        return "__0x" + bytes(v).hex() + "__"
    return str(v)


def norm_rows(rows: Iterable[Sequence]) -> list[tuple]:
    return [tuple(norm_cell(c) for c in r) for r in rows]


def _sort_key(x: Any) -> str:
    return str(x) + str(type(x))


def _unorder_row(row: tuple) -> tuple:
    return tuple(sorted(row, key=_sort_key))


# --------------------------------------------------------------------------- comparison
def _candidate_perms(gold: list[tuple], pred: list[tuple], max_perms: int):
    """Yield perm with pred_perm_row[i] = pred_row[perm[i]] (as in test-suite permute_tuple).
    Prune: pred column j can map to gold column i only if every value of pred column j
    occurs in gold column i (test-suite samples 20 random rows for this; we use all rows,
    which is deterministic and prunes only impossible permutations)."""
    n = len(gold[0])
    gold_sets = [{r[i] for r in gold} for i in range(n)]
    pred_cols = [{r[j] for r in pred} for j in range(n)]
    cand = [[j for j in range(n) if pred_cols[j] <= gold_sets[i]] for i in range(n)]
    perm: list[int] = []
    used = [False] * n
    count = 0

    def bt(i):
        nonlocal count
        if count >= max_perms:
            return
        if i == n:
            count += 1
            yield tuple(perm)
            return
        for j in cand[i]:
            if not used[j]:
                used[j] = True
                perm.append(j)
                yield from bt(i + 1)
                perm.pop()
                used[j] = False

    yield from bt(0)


def result_eq(gold_rows: Sequence[Sequence], pred_rows: Sequence[Sequence], order_matters: bool,
              mode: str = "canonical", max_perms: int = 5040) -> bool:
    """True iff some column permutation of pred equals gold (as a bag, or as a list when
    order_matters). Both empty -> True regardless of columns (test-suite behaviour)."""
    if mode == "canonical":
        gold = norm_rows(gold_rows)
        pred = norm_rows(pred_rows)
    elif mode == "strict":
        gold = [tuple(r) for r in gold_rows]
        pred = [tuple(r) for r in pred_rows]
    else:
        raise ValueError(mode)
    if len(gold) == 0 and len(pred) == 0:
        return True
    if len(gold) != len(pred):
        return False
    n = len(gold[0])
    if len(pred[0]) != n or any(len(r) != n for r in pred) or any(len(r) != n for r in gold):
        return False
    # quick reject (necessary condition), same as test-suite quick_rej
    ug = [_unorder_row(r) for r in gold]
    up = [_unorder_row(r) for r in pred]
    if order_matters:
        if ug != up:
            return False
    elif Counter(ug) != Counter(up):  # bag of unordered rows (test-suite uses set here)
        return False
    gold_counter = None if order_matters else Counter(gold)
    for perm in _candidate_perms(gold, pred, max_perms):
        p = pred if perm == tuple(range(n)) else [tuple(r[k] for k in perm) for r in pred]
        if order_matters:
            if p == gold:
                return True
        elif Counter(p) == gold_counter:
            return True
    return False


def result_hash(rows: Sequence[Sequence], order_matters: bool) -> str:
    """sha256 of the canonical form (column order as returned; row order kept only when
    order_matters). Equal hash => canonical-equal; unequal hash does NOT imply unequal
    (column permutations), so use result_eq on stored rows for the decision."""
    canon = norm_rows(rows)
    items = [json.dumps(list(r), ensure_ascii=False, separators=(",", ":")) for r in canon]
    if not order_matters:
        items.sort()
    h = hashlib.sha256()
    h.update(("ordered\n" if order_matters else "bag\n").encode())
    for it in items:
        h.update(it.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def rows_to_json(rows: Sequence[Sequence]) -> list[list]:
    """JSON-safe representation (canonical cells) for storing gold results."""
    return [list(r) for r in norm_rows(rows)]
