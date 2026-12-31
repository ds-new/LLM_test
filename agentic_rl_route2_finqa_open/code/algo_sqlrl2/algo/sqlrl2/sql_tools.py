"""v2 tool set: schema is hidden, the model explores with 6 tools of different information / cost.

  list_tables()                          table names + row counts                       cheap
  describe_table(table)                  columns, types, PK, FKs (out + in) [+ BIRD descriptions]
  sample_rows(table, n=3, columns=None)  first n rows (<=5), cells cut to 40 chars       cheap
  search_values(keyword, table=None)     which table.column holds text values containing keyword  expensive
  execute_sql(sql)                       run a read-only SELECT, first 20 rows          medium
  submit_sql(sql[, question])            final answer (ends the episode / the question) free

Every return text has a hard character cap (see ToolLimits); truncation is always marked.
All model SQL goes through sql_env.SQLiteExecutor (read-only, catalog hidden). Environment-side
introspection (list/describe/search) uses sql_env.open_catalog_connection (read-only).

Duplicate detection: ``canonical_key(name, args)`` normalises arguments (identifier case, whitespace,
trailing ';', default values) so that "the same call" is recognised; the episode returns a short
"duplicate" notice instead of the result and still charges the cost (see episode.py).
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from sql_env import ExecResult, SQLiteExecutor, _fmt_cell, open_catalog_connection

EXPLORE_TOOLS = ("list_tables", "describe_table", "sample_rows", "search_values", "execute_sql", "submit_sql")
REFERENCE_TOOLS = ("execute_sql", "submit_sql")  # v1-style reference mode (schema in the prompt)

# Default per-call costs (reward units; outcome reward 1.0). See DESIGN_V2.md section 2 for the rationale
# and the calibration procedure. "invalid" = malformed call / unknown tool / bad arguments.
DEFAULT_COSTS = {
    "list_tables": 0.01,
    "describe_table": 0.01,
    "sample_rows": 0.01,
    "search_values": 0.03,
    "execute_sql": 0.015,
    "submit_sql": 0.0,
    "invalid": 0.02,
}


@dataclass
class ToolLimits:
    list_max_tables: int = 100
    list_max_chars: int = 1500
    describe_max_cols: int = 60
    describe_max_chars: int = 1500
    describe_desc_chars: int = 80
    sample_default_n: int = 3
    sample_max_n: int = 5
    sample_max_cols: int = 12
    sample_cell_chars: int = 40
    sample_max_chars: int = 1200
    search_max_hits: int = 8
    search_values_per_col: int = 3
    search_cell_chars: int = 60
    search_max_chars: int = 800
    search_min_len: int = 2
    search_max_len: int = 100
    search_time_budget_s: float = 3.0
    exec_view_rows: int = 20
    exec_view_chars: int = 1500
    exec_cell_chars: int = 80


# ----------------------------------------------------------------------------------------- specs
def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": required}}}


def tool_specs(names, *, session_k: int = 1, limits: ToolLimits | None = None) -> list[dict]:
    """OpenAI/Qwen tool definitions for the given tool names (order kept). No strategy hints in here."""
    L = limits or ToolLimits()
    sub_props = {"sql": {"type": "string", "description": "The final SQLite query."}}
    sub_req = ["sql"]
    sub_desc = "Submit the final SQLite query that answers the question. Ends the episode."
    if session_k > 1:
        sub_props["question"] = {"type": "integer", "description": f"Question number (1-{session_k})."}
        sub_req = ["question", "sql"]
        sub_desc = ("Submit the final SQLite query for one question. Each question can be answered once; "
                    "the episode ends when every question has been answered.")
    all_specs = {
        "list_tables": _fn("list_tables", "List the tables of the database with their row counts.", {}, []),
        "describe_table": _fn(
            "describe_table",
            "Show the columns of one table: name, type, primary key, and foreign keys from and to other tables.",
            {"table": {"type": "string", "description": "Table name."}}, ["table"]),
        "sample_rows": _fn(
            "sample_rows",
            f"Show the first rows of one table (default {L.sample_default_n}, at most {L.sample_max_n}); "
            f"long values are cut to {L.sample_cell_chars} characters.",
            {"table": {"type": "string", "description": "Table name."},
             "n": {"type": "integer", "description": f"Number of rows (1-{L.sample_max_n})."},
             "columns": {"type": "array", "items": {"type": "string"},
                         "description": "Optional subset of columns to show."}},
            ["table"]),
        "search_values": _fn(
            "search_values",
            "Find which table columns contain text values that include the keyword (case-insensitive). "
            f"Returns up to {L.search_max_hits} matching columns with example values.",
            {"keyword": {"type": "string", "description": "Text to look for."},
             "table": {"type": "string", "description": "Optional: search only this table."}},
            ["keyword"]),
        "execute_sql": _fn(
            "execute_sql",
            f"Execute a read-only SQLite query and return its first {L.exec_view_rows} rows.",
            {"sql": {"type": "string", "description": "A single SQLite SELECT query."}}, ["sql"]),
        "submit_sql": _fn("submit_sql", sub_desc, sub_props, sub_req),
    }
    return [all_specs[n] for n in names]


# ----------------------------------------------------------------------------------------- catalog
@dataclass
class TableInfo:
    name: str
    n_rows: int
    columns: list  # [(name, type, pk_index, notnull)]
    fks_out: list = field(default_factory=list)  # [(from_col, to_table, to_col)]
    fks_in: list = field(default_factory=list)  # [(from_table, from_col, to_col)]


@dataclass
class Catalog:
    tables: "OrderedDict[str, TableInfo]"  # key: lower-case name

    def resolve(self, name) -> TableInfo | None:
        if not isinstance(name, str):
            return None
        n = name.strip().strip('`"[]').strip()
        if "." in n and n.lower() not in self.tables:  # "main.singer"
            n = n.split(".")[-1].strip('`"[]')
        return self.tables.get(n.lower())


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def build_catalog(db_path: str) -> Catalog:
    conn = open_catalog_connection(db_path)
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
        tables: OrderedDict[str, TableInfo] = OrderedDict()
        for n in names:
            cols = [(r[1], r[2] or "", int(r[5] or 0), bool(r[3])) for r in conn.execute(f"PRAGMA table_info({_q(n)})")]
            try:
                cnt = int(conn.execute(f"SELECT count(*) FROM {_q(n)}").fetchone()[0])
            except sqlite3.DatabaseError:
                cnt = -1
            fks = []
            for r in conn.execute(f"PRAGMA foreign_key_list({_q(n)})"):
                # (id, seq, table, from, to, on_update, on_delete, match); "to" may be NULL (= referenced PK)
                fks.append((r[3], r[2], r[4]))
            tables[n.lower()] = TableInfo(n, cnt, cols, fks)
        for t in tables.values():
            for frm, to_t, to_c in t.fks_out:
                tgt = tables.get(str(to_t).lower())
                if tgt is not None:
                    if to_c is None:
                        pks = [c[0] for c in sorted(tgt.columns, key=lambda c: c[2]) if c[2] > 0]
                        to_c = pks[0] if pks else "?"
                    tgt.fks_in.append((t.name, frm, to_c))
        return Catalog(tables)
    finally:
        conn.close()


class CatalogCache:
    def __init__(self, max_entries: int = 512):
        self._d: OrderedDict[str, Catalog] = OrderedDict()
        self._lock = threading.Lock()
        self.max_entries = max_entries

    def get(self, db_path: str) -> Catalog:
        with self._lock:
            c = self._d.get(db_path)
            if c is not None:
                self._d.move_to_end(db_path)
                return c
        c = build_catalog(db_path)
        with self._lock:
            self._d[db_path] = c
            while len(self._d) > self.max_entries:
                self._d.popitem(last=False)
        return c


_CATALOGS = CatalogCache()


def get_catalog(db_path: str) -> Catalog:
    return _CATALOGS.get(db_path)


# ----------------------------------------------------------------------------------------- results
@dataclass
class ToolResult:
    text: str
    ok: bool
    error_type: str | None = None
    tables: tuple = ()  # tables this call looked at (lower-case)
    truncated: bool = False
    exec: ExecResult | None = None  # execute/submit only
    extra: dict = field(default_factory=dict)


def _cap(lines: list[str], max_chars: int, note: str = "...[output truncated: character limit]") -> tuple[str, bool]:
    """Join lines; if longer than max_chars keep whole leading lines and append `note` (total <= max_chars)."""
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text, False
    out, used, budget = [], 0, max_chars - len(note) - 1
    for l in lines:
        if used + len(l) + 1 > budget:
            if not out:  # a single over-long first line: cut it
                out.append(l[: max(0, budget - 1)])
            break
        out.append(l)
        used += len(l) + 1
    out.append(note)
    return "\n".join(out), True


def _err(msg, etype="bad_args") -> ToolResult:
    return ToolResult(msg, False, etype)


def tool_list_tables(cat: Catalog, L: ToolLimits) -> ToolResult:
    ts = list(cat.tables.values())
    lines = [f"Tables ({len(ts)}):"]
    for t in ts[: L.list_max_tables]:
        lines.append(f"{t.name} ({t.n_rows} rows)" if t.n_rows >= 0 else t.name)
    more = len(ts) - L.list_max_tables
    if more > 0:
        lines.append(f"...and {more} more tables not shown")
    text, cut = _cap(lines, L.list_max_chars)
    return ToolResult(text, True, None, (), cut or more > 0)


def tool_describe_table(cat: Catalog, table, L: ToolLimits, descriptions: dict | None = None) -> ToolResult:
    t = cat.resolve(table)
    if t is None:
        return _err(f"Error: no table named {table!r}. Use list_tables to see the table names.", "unknown_table")
    descs = {}
    if descriptions:
        d = descriptions.get(t.name) or descriptions.get(t.name.lower()) or {}
        descs = {str(k).lower(): v for k, v in d.items()}
    lines = [f"Table {t.name} ({t.n_rows} rows)", f"Columns ({len(t.columns)}):"]
    for name, typ, pk, _nn in t.columns[: L.describe_max_cols]:
        s = f"- {name} {typ or 'ANY'}"
        if pk:
            s += ", primary key"
        dsc = descs.get(str(name).lower())
        if dsc:
            dsc = str(dsc).replace("\n", " ")
            s += " -- " + (dsc[: L.describe_desc_chars] + "..." if len(dsc) > L.describe_desc_chars else dsc)
        lines.append(s)
    if len(t.columns) > L.describe_max_cols:
        lines.append(f"...and {len(t.columns) - L.describe_max_cols} more columns not shown")
    if t.fks_out or t.fks_in:
        lines.append("Foreign keys:")
        for frm, to_t, to_c in t.fks_out:
            lines.append(f"- {t.name}.{frm} -> {to_t}.{to_c if to_c is not None else '(primary key)'}")
        for frm_t, frm_c, to_c in t.fks_in:
            lines.append(f"- {frm_t}.{frm_c} -> {t.name}.{to_c}")
    text, cut = _cap(lines, L.describe_max_chars)
    return ToolResult(text, True, None, (t.name.lower(),), cut or len(t.columns) > L.describe_max_cols)


def tool_sample_rows(env: SQLiteExecutor, db_path: str, cat: Catalog, args: dict, L: ToolLimits) -> ToolResult:
    t = cat.resolve(args.get("table"))
    if t is None:
        return _err(f"Error: no table named {args.get('table')!r}. Use list_tables to see the table names.",
                    "unknown_table")
    n = args.get("n", L.sample_default_n)
    colnames = [c[0] for c in t.columns]
    cols = args.get("columns")
    if cols:
        lower = {c.lower(): c for c in colnames}
        bad = [c for c in cols if str(c).strip().strip('`"[]').lower() not in lower]
        if bad:
            return _err(f"Error: table {t.name} has no column(s) {', '.join(map(repr, bad))}.", "unknown_column")
        sel = [lower[str(c).strip().strip('`"[]').lower()] for c in cols]
    else:
        sel = colnames
    hidden = max(0, len(sel) - L.sample_max_cols)
    sel = sel[: L.sample_max_cols]
    sql = f"SELECT {', '.join(_q(c) for c in sel)} FROM {_q(t.name)} LIMIT {int(n)}"
    res = env.execute(db_path, sql)
    if not res.ok:
        return ToolResult(res.error or "Error", False, res.error_type or "exec_error", (t.name.lower(),))
    lines = [f"Table {t.name}: first {len(res.rows)} of {t.n_rows} rows", " | ".join(sel)]
    for r in res.rows:
        lines.append(" | ".join(_fmt_cell(v, L.sample_cell_chars) for v in r))
    if hidden:
        lines.append(f"({hidden} more columns not shown; use the columns argument or describe_table)")
    text, cut = _cap(lines, L.sample_max_chars)
    return ToolResult(text, True, None, (t.name.lower(),), cut or bool(hidden))


_TEXTY = re.compile(r"char|clob|text|string|varchar", re.I)


def _is_text_col(typ: str) -> bool:
    return (not typ) or bool(_TEXTY.search(typ))


def _like_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


_SEARCH_CACHE: OrderedDict = OrderedDict()
_SEARCH_LOCK = threading.Lock()


def tool_search_values(db_path: str, cat: Catalog, args: dict, L: ToolLimits) -> ToolResult:
    kw = args["keyword"]
    scope = None
    if args.get("table"):
        t = cat.resolve(args["table"])
        if t is None:
            return _err(f"Error: no table named {args['table']!r}. Use list_tables to see the table names.",
                        "unknown_table")
        scope = [t]
    key = (db_path, kw.lower(), scope[0].name.lower() if scope else None)
    with _SEARCH_LOCK:
        hit = _SEARCH_CACHE.get(key)
    if hit is not None:
        return hit
    tables = scope or list(cat.tables.values())
    pat = "%" + _like_escape(kw) + "%"
    deadline = time.monotonic() + L.search_time_budget_s
    hits = []  # (exact, table, column, [values], more)
    partial = False
    conn = open_catalog_connection(db_path)
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 100_000)
    try:
        for t in tables:
            for name, typ, _pk, _nn in t.columns:
                if not _is_text_col(typ):
                    continue
                if time.monotonic() > deadline:
                    partial = True
                    break
                try:
                    vals = [r[0] for r in conn.execute(
                        f"SELECT DISTINCT {_q(name)} FROM {_q(t.name)} WHERE {_q(name)} LIKE ? ESCAPE '\\' "
                        f"LIMIT {L.search_values_per_col + 1}", (pat,))]
                except sqlite3.DatabaseError:
                    partial = partial or time.monotonic() > deadline
                    continue
                vals = [v for v in vals if v is not None]
                if vals:
                    exact = any(str(v).lower() == kw.lower() for v in vals)
                    hits.append((exact, t.name, name, vals[: L.search_values_per_col],
                                 len(vals) > L.search_values_per_col))
            if partial:
                break
    finally:
        conn.close()
    hits.sort(key=lambda h: (not h[0],))  # exact matches first, otherwise catalog order (stable)
    if not hits:
        lines = [f"No text values containing {kw!r} were found" + (f" in table {scope[0].name}." if scope else ".")]
    else:
        lines = [f"Columns with values containing {kw!r} ({len(hits)} found):"]
        for exact, tn, cn, vals, more in hits[: L.search_max_hits]:
            vs = ", ".join("'" + _fmt_cell(v, L.search_cell_chars) + "'" for v in vals)
            lines.append(f"- {tn}.{cn}: {vs}" + (" (more)" if more else ""))
        if len(hits) > L.search_max_hits:
            lines.append(f"...and {len(hits) - L.search_max_hits} more columns not shown")
    if partial:
        lines.append("(search stopped at the time limit; results may be incomplete)")
    text, cut = _cap(lines, L.search_max_chars)
    res = ToolResult(text, True, None, tuple(sorted({h[1].lower() for h in hits})), cut or partial,
                     extra={"n_hits": len(hits), "partial": partial})
    with _SEARCH_LOCK:
        _SEARCH_CACHE[key] = res
        while len(_SEARCH_CACHE) > 4096:
            _SEARCH_CACHE.popitem(last=False)
    return res


class _ViewCfg:
    def __init__(self, L: ToolLimits):
        self.view_max_rows = L.exec_view_rows
        self.view_max_chars = L.exec_view_chars
        self.view_max_cell_chars = L.exec_cell_chars


def format_exec(res: ExecResult, L: ToolLimits) -> str:
    from sql_env import format_result_for_model

    return format_result_for_model(res, _ViewCfg(L))


# ----------------------------------------------------------------------------------------- arguments
def _norm_ident(x) -> str:
    return str(x).strip().strip('`"[]').strip().lower()


def _norm_sql(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip())
    while s.endswith(";"):
        s = s[:-1].rstrip()
    return s


def validate_args(name: str, args, L: ToolLimits, session_k: int = 1) -> tuple[dict | None, str | None]:
    """Return (clean_args, None) or (None, error message shown to the model)."""
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None, "Error: arguments must be a JSON object"
    if name == "list_tables":
        return {}, None
    if name in ("describe_table", "sample_rows"):
        t = args.get("table")
        if not isinstance(t, str) or not t.strip():
            return None, "Error: missing string argument 'table'"
        out = {"table": t}
        if name == "sample_rows":
            n = args.get("n", L.sample_default_n)
            try:
                n = int(n)
            except (TypeError, ValueError):
                return None, "Error: 'n' must be an integer"
            out["n"] = max(1, min(L.sample_max_n, n))
            cols = args.get("columns")
            if cols not in (None, [], ""):
                if isinstance(cols, str):
                    cols = [c for c in re.split(r"\s*,\s*", cols) if c]
                if not isinstance(cols, list) or not all(isinstance(c, str) and c.strip() for c in cols):
                    return None, "Error: 'columns' must be a list of column names"
                out["columns"] = cols
        return out, None
    if name == "search_values":
        kw = args.get("keyword")
        if not isinstance(kw, str):
            return None, "Error: missing string argument 'keyword'"
        kw = kw.strip().strip("'\"%").strip()
        if not (L.search_min_len <= len(kw) <= L.search_max_len):
            return None, f"Error: 'keyword' must have {L.search_min_len}-{L.search_max_len} characters"
        out = {"keyword": kw}
        if isinstance(args.get("table"), str) and args["table"].strip():
            out["table"] = args["table"]
        return out, None
    if name in ("execute_sql", "submit_sql"):
        sql = args.get("sql")
        if not isinstance(sql, str) or not sql.strip():
            return None, "Error: missing string argument 'sql'"
        out = {"sql": sql}
        if name == "submit_sql" and session_k > 1:
            q = args.get("question")
            try:
                q = int(q)
            except (TypeError, ValueError):
                return None, f"Error: 'question' must be an integer between 1 and {session_k}"
            if not 1 <= q <= session_k:
                return None, f"Error: 'question' must be an integer between 1 and {session_k}"
            out["question"] = q
        return out, None
    return None, f"Error: unknown tool {name!r}"


def canonical_key(name: str, args: dict) -> tuple:
    """Identity of a call for duplicate detection (same tool + same normalised arguments)."""
    if name == "list_tables":
        return (name,)
    if name == "describe_table":
        return (name, _norm_ident(args["table"]))
    if name == "sample_rows":
        cols = tuple(_norm_ident(c) for c in args.get("columns") or ())
        return (name, _norm_ident(args["table"]), int(args.get("n", 3)), cols)
    if name == "search_values":
        return (name, args["keyword"].lower(), _norm_ident(args["table"]) if args.get("table") else None)
    if name == "execute_sql":
        return (name, _norm_sql(args["sql"]))
    if name == "submit_sql":
        return (name, args.get("question", 1), _norm_sql(args["sql"]))
    return (name, repr(sorted(args.items())))


def log_args(name: str, args: dict | None, max_sql: int = 2000) -> dict | None:
    """Arguments as stored in the trajectory log (SQL cut to max_sql characters)."""
    if args is None:
        return None
    out = dict(args)
    if isinstance(out.get("sql"), str) and len(out["sql"]) > max_sql:
        out["sql"] = out["sql"][:max_sql] + "...[cut]"
    return out
