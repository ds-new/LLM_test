"""Read-only SQLite execution environment for multi-turn Text-to-SQL RL (v2).

v2 changes vs v1 (work/sqlrl/sql_env.py, otherwise identical):
  * the authorizer also DENIES reads of SQLite's catalog tables (sqlite_master / sqlite_schema /
    sqlite_temp_master): without this ``execute_sql`` could dump the whole DDL in one call and would
    dominate list_tables / describe_table (the schema is hidden in v2). PRAGMA table-valued functions
    (pragma_table_info(...)) were already denied in v1 (they raise SQLITE_PRAGMA, checked in tests).
  * every result records ``tables_read`` (user tables the statement read, from the authorizer's
    SQLITE_READ events). Used for (a) detecting constant SQL (reads no table), (b) the
    "irrelevant table" metric and the gold-table set of the minimal-path heuristic.
  * ``format_result_for_model`` limits are config fields (v2 defaults are smaller, see sql_tools.py).

Safety layers (each one alone blocks writes; together they are defence in depth):
  1. URI ``file:...?mode=ro``        -> the OS-level handle is read-only.
  2. ``PRAGMA query_only=ON``        -> SQLite refuses any statement that writes.
  3. ``set_authorizer``              -> only SELECT/READ/FUNCTION/RECURSIVE actions are allowed;
                                        PRAGMA, ATTACH, DETACH, CREATE*, DROP*, INSERT, UPDATE, DELETE,
                                        ALTER, TRANSACTION, SAVEPOINT, ANALYZE, REINDEX, VTABLE are denied.
  4. ``setlimit(SQLITE_LIMIT_ATTACHED, 0)`` -> ATTACH impossible even if the authorizer were bypassed.
  5. Leading keyword must be SELECT / WITH / VALUES (comments and "(" skipped).
  6. Python's ``sqlite3`` refuses to run more than one statement per ``execute`` call.
Resource limits: wall-clock timeout via ``set_progress_handler`` (covers prepare, step and fetch),
row cap and character cap on what is materialised, SQL text length cap.

Concurrency: every query opens a fresh connection (cheap for SQLite, no shared state) inside a
``ThreadPoolExecutor``; ``execute_async`` is safe to call from many asyncio tasks at once.
The sqlite3 module releases the GIL while SQLite runs, so the pool gives real parallelism.

Results are cached in a process-wide LRU keyed by (db_path, sql) so the reward function can reuse
what the generate function already executed (both run in slime's rollout process).
"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import threading
import time
import urllib.parse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

# Authorizer action codes that a pure read query needs.
_LEADING_RE = re.compile(r"^(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/|\()*", re.DOTALL)
_ALLOWED_LEADING = ("select", "with", "values")

# Catalog tables hidden from the model (lower-case). sqlite_schema is reported as sqlite_master.
META_TABLES = frozenset({"sqlite_master", "sqlite_schema", "sqlite_temp_master", "sqlite_temp_schema"})

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


@dataclass
class ExecResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    # True when more rows (or more characters) existed than we materialised.
    truncated: bool = False
    error: str | None = None
    # "timeout" | "not_select" | "not_authorized" | "multi_statement" | "syntax_or_runtime" | "too_long" | "empty" | None
    error_type: str | None = None
    elapsed_s: float = 0.0
    # user tables read by the statement (lower-case names); empty for constant SQL
    tables_read: frozenset = frozenset()

    @property
    def n_rows(self) -> int:
        return len(self.rows)


@dataclass
class EnvConfig:
    timeout_s: float = 5.0
    # Rows/chars materialised for scoring (reward). Results beyond this are flagged truncated.
    score_max_rows: int = 100_000  # = SPIDER_EVAL_SPEC v1 DEFAULT_MAX_ROWS
    score_max_chars: int = 20_000_000
    # What the model sees.
    view_max_rows: int = 30
    view_max_chars: int = 2000
    view_max_cell_chars: int = 100
    error_max_chars: int = 500
    max_sql_chars: int = 8000
    # 16 threads: measured on the machine (state/fw/speed2.log) a pool does not raise throughput (GIL), it only
    # keeps one slow/timeout query from blocking the others; 16 halves the slowest-1% wall time vs 1 thread.
    max_workers: int = 16
    # Python progress callback every 1e5 VM ops (~1 ms): timeout precision 1.001 s measured; 2000 ops woke the
    # GIL 50x more often (single-thread 1115 -> 1219 q/s, 8 threads 664 -> 760 q/s).
    progress_every_n_ops: int = 100_000
    cache_max_entries: int = 8192
    cache_max_rows: int = 2_000_000
    # v2: hide the catalog from execute/submit (schema must be explored with the tools)
    deny_meta: bool = True


class _LRU:
    """Thread-safe LRU with a total-rows budget (results can be large)."""

    def __init__(self, max_entries: int, max_rows: int):
        self.max_entries = max_entries
        self.max_rows = max_rows
        self._d: OrderedDict[Any, ExecResult] = OrderedDict()
        self._rows = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        with self._lock:
            v = self._d.get(key)
            if v is None:
                self.misses += 1
                return None
            self._d.move_to_end(key)
            self.hits += 1
            return v

    def put(self, key, value: ExecResult):
        w = value.n_rows
        if w > self.max_rows:
            return
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._rows -= old.n_rows
            self._d[key] = value
            self._rows += w
            while self._d and (len(self._d) > self.max_entries or self._rows > self.max_rows):
                _, ev = self._d.popitem(last=False)
                self._rows -= ev.n_rows

    def clear(self):
        with self._lock:
            self._d.clear()
            self._rows = 0


_META_MARK = "\x00meta"  # marker put in `reads` when a catalog read was denied
META_ERROR = "Error: reading the SQLite catalog (sqlite_master / pragma) is disabled; use the schema tools"


def _make_authorizer(reads: set, deny_meta: bool):
    def _authorizer(action, arg1, arg2, dbname, source):
        if action not in _ALLOWED_ACTIONS:
            if action == sqlite3.SQLITE_PRAGMA:
                reads.add(_META_MARK)
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and arg1:
            t = arg1.lower()
            if t in META_TABLES:
                if deny_meta:
                    reads.add(_META_MARK)
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            reads.add(t)
        return sqlite3.SQLITE_OK

    return _authorizer


def _cell_chars(v) -> int:
    if v is None:
        return 4
    if isinstance(v, (bytes, bytearray)):
        return 2 * len(v)
    return len(str(v))


class SQLiteExecutor:
    def __init__(self, config: EnvConfig | None = None):
        self.cfg = config or EnvConfig()
        self._pool = ThreadPoolExecutor(max_workers=self.cfg.max_workers, thread_name_prefix="sqlrl-sql")
        self.cache = _LRU(self.cfg.cache_max_entries, self.cfg.cache_max_rows)
        self._schema_cache: dict[str, str] = {}
        self._schema_lock = threading.Lock()

    # ------------------------------------------------------------------ connection
    def _connect(self, db_path: str, reads: set | None = None) -> sqlite3.Connection:
        if not os.path.isfile(db_path):
            raise FileNotFoundError(f"database not found: {db_path}")
        uri = "file:" + urllib.parse.quote(os.path.abspath(db_path)) + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=1.0, check_same_thread=False, isolation_level=None)
        conn.execute("PRAGMA query_only=ON")
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, max(1000, self.cfg.max_sql_chars * 4))
        conn.set_authorizer(_make_authorizer(reads if reads is not None else set(), self.cfg.deny_meta))
        # Bytes that are not valid UTF-8 must not crash fetches.
        conn.text_factory = lambda b: b.decode("utf-8", errors="ignore")  # = SPIDER_EVAL_SPEC v1 / test-suite
        return conn

    # ------------------------------------------------------------------ execution
    def execute(self, db_path: str, sql: str, *, use_cache: bool = True) -> ExecResult:
        key = (db_path, sql)
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        res = self._execute_uncached(db_path, sql)
        if use_cache:
            self.cache.put(key, res)
        return res

    async def execute_async(self, db_path: str, sql: str, *, use_cache: bool = True) -> ExecResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, lambda: self.execute(db_path, sql, use_cache=use_cache))

    def _execute_uncached(self, db_path: str, sql: str) -> ExecResult:
        t0 = time.monotonic()
        cfg = self.cfg
        if sql is None or not str(sql).strip():
            return ExecResult(ok=False, error="Error: empty SQL", error_type="empty")
        sql = str(sql)
        if len(sql) > cfg.max_sql_chars:
            return ExecResult(ok=False, error=f"Error: SQL longer than {cfg.max_sql_chars} characters", error_type="too_long")

        head = _LEADING_RE.sub("", sql, count=1)[:6].lower()
        if not head.startswith(_ALLOWED_LEADING):
            return ExecResult(
                ok=False, error="Error: only read-only SELECT / WITH queries are allowed", error_type="not_select"
            )

        deadline = t0 + cfg.timeout_s
        timed_out = {"v": False}

        def _progress():
            if time.monotonic() > deadline:
                timed_out["v"] = True
                return 1  # non-zero -> SQLite interrupts the statement
            return 0

        conn = None
        reads: set = set()
        try:
            conn = self._connect(db_path, reads)
            conn.set_progress_handler(_progress, cfg.progress_every_n_ops)
            cur = conn.execute(sql)
            columns = [d[0] for d in (cur.description or [])]
            rows: list[tuple] = []
            chars = 0
            truncated = False
            while True:
                batch = cur.fetchmany(256)
                if not batch:
                    break
                for r in batch:
                    if len(rows) >= cfg.score_max_rows or chars > cfg.score_max_chars:
                        truncated = True
                        break
                    rows.append(tuple(r))
                    chars += sum(_cell_chars(v) for v in r)
                if truncated:
                    break
            return ExecResult(
                ok=True, columns=columns, rows=rows, truncated=truncated, elapsed_s=time.monotonic() - t0,
                tables_read=frozenset(reads),
            )
        except sqlite3.Warning as e:  # python raises Warning/ProgrammingError for multi statements
            return self._err(e, t0, "multi_statement" if "one statement" in str(e) else "syntax_or_runtime")
        except sqlite3.ProgrammingError as e:
            return self._err(e, t0, "multi_statement" if "one statement" in str(e) else "syntax_or_runtime")
        except sqlite3.DatabaseError as e:
            msg = str(e)
            if timed_out["v"] or msg == "interrupted":
                return ExecResult(
                    ok=False,
                    error=f"Error: query timed out after {cfg.timeout_s:g}s and was interrupted",
                    error_type="timeout",
                    elapsed_s=time.monotonic() - t0,
                )
            etype = (
                "not_authorized"
                if any(k in msg for k in ("not authorized", "authorization denied", "readonly", "read-only"))
                else "syntax_or_runtime"
            )
            if _META_MARK in reads:
                return ExecResult(ok=False, error=META_ERROR, error_type="meta_denied",
                                  elapsed_s=time.monotonic() - t0)
            return self._err(e, t0, etype)
        except (FileNotFoundError, ValueError, OverflowError, MemoryError) as e:
            return self._err(e, t0, "syntax_or_runtime")
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _err(self, e: Exception, t0: float, etype: str) -> ExecResult:
        msg = f"Error: {e}"
        if len(msg) > self.cfg.error_max_chars:
            msg = msg[: self.cfg.error_max_chars] + " ...[truncated]"
        return ExecResult(ok=False, error=msg, error_type=etype, elapsed_s=time.monotonic() - t0)

    # ------------------------------------------------------------------ schema
    def get_schema(self, db_path: str) -> str:
        """CREATE statements of all user tables and views (read via the same read-only path)."""
        with self._schema_lock:
            if db_path in self._schema_cache:
                return self._schema_cache[db_path]
        # environment-side read (reference mode / tools): bypasses the catalog denial, still read-only
        conn = open_catalog_connection(db_path)
        try:
            rows = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type IN ('table','view') AND sql IS NOT NULL "
                "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            ).fetchall()
        finally:
            conn.close()
        # same format as the data agent's spider_exec.get_schema_ddl (metadata.schema_ddl)
        text = ";\n\n".join(r[0].strip().rstrip(";") for r in rows) + ";"
        with self._schema_lock:
            self._schema_cache[db_path] = text
        return text

    def shutdown(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------- catalog connection
_CATALOG_PRAGMAS = {"table_info", "foreign_key_list", "table_xinfo"}


def _catalog_authorizer(action, arg1, arg2, dbname, source):
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    # the three introspection pragmas are read-only whatever their argument
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in _CATALOG_PRAGMAS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def open_catalog_connection(db_path: str) -> sqlite3.Connection:
    """Read-only connection used by the ENVIRONMENT (tool implementations), never by model SQL:
    may read sqlite_master and run the three introspection pragmas; everything else as in _connect."""
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"database not found: {db_path}")
    uri = "file:" + urllib.parse.quote(os.path.abspath(db_path)) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=1.0, check_same_thread=False, isolation_level=None)
    conn.execute("PRAGMA query_only=ON")
    conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    conn.set_authorizer(_catalog_authorizer)
    conn.text_factory = lambda b: b.decode("utf-8", errors="ignore")
    return conn


# ---------------------------------------------------------------------- formatting
def _fmt_cell(v, max_chars: int) -> str:
    if v is None:
        s = "NULL"
    elif isinstance(v, (bytes, bytearray)):
        s = "x'" + bytes(v).hex() + "'"
    elif isinstance(v, float):
        s = repr(v)
    else:
        s = str(v)
    s = s.replace("\n", "\\n").replace("|", "\\|")
    if len(s) > max_chars:
        s = s[:max_chars] + "..."
    return s


def format_result_for_model(res: ExecResult, cfg: EnvConfig) -> str:
    """Text shown to the model inside <tool_response>. Never contains anything but the model's own result."""
    if not res.ok:
        return res.error or "Error: unknown error"
    n = res.n_rows
    more = "+" if res.truncated else ""
    if not res.columns:
        return "Query executed. It returned no columns."
    lines = ["Columns: " + " | ".join(_fmt_cell(c, cfg.view_max_cell_chars) for c in res.columns)]
    if n == 0:
        lines.append("Rows: 0 (empty result)")
        return "\n".join(lines)
    shown = min(n, cfg.view_max_rows)
    lines.append(f"Rows: {n}{more} total" + (f", showing first {shown}" if shown < n or res.truncated else ""))
    body_budget = cfg.view_max_chars - sum(len(l) + 1 for l in lines)
    cut = False
    for r in res.rows[:shown]:
        line = " | ".join(_fmt_cell(v, cfg.view_max_cell_chars) for v in r)
        if len(line) + 1 > body_budget:
            cut = True
            break
        lines.append(line)
        body_budget -= len(line) + 1
    if cut:
        lines.append("...[output truncated: character limit]")
    elif shown < n or res.truncated:
        lines.append("...[more rows not shown]")
    return "\n".join(lines)


_DEFAULT: SQLiteExecutor | None = None
_DEFAULT_LOCK = threading.Lock()


def get_executor(config: EnvConfig | None = None) -> SQLiteExecutor:
    """Process-wide executor (shared by generate and reward so the result cache is shared)."""
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = SQLiteExecutor(config)
        return _DEFAULT


def reset_executor(config: EnvConfig | None = None) -> SQLiteExecutor:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is not None:
            _DEFAULT.shutdown()
        _DEFAULT = SQLiteExecutor(config)
        return _DEFAULT
