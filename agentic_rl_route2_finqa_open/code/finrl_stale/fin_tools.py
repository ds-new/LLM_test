"""The six FinQA-Open tools (DESIGN_R2.md section 3).

  search_filings(query, year=None)        locate: top-5 passages / table rows of this company's filings;
                                          numbers in text snippets and ALL table values are hidden      cost 2
  read_page(page_id, start=0, n=8)        up to n non-trivial sentences of a page; the table is a placeholder  1
  table_schema(page_id)                   row labels and column headers (no values)                       0.5
  lookup_table(page_id, rows, cols=None)  cell values of <= 3 rows                                        1
  calculate(expression)                   safe arithmetic (fin_calc)                                       0.5
  submit_answer(question, answer)         final answer for one question                                    0
  (invalid call: malformed / unknown tool / bad arguments)                                                 2
Cost units are multiplied by cost_unit (calibrated on the base model, section 6.3; default 0.005).

Every tool returns a ToolResult; obs lists what the call revealed, in the form the potential tracker
(fin_potential) consumes:
  ("cell", page_id, row, col, label_norm, value, numbers)   lookup_table (and table_schema for header row 0)
  ("sent", page_id, i, sent_norm, numbers)         read_page
  ("calc", node_values)                            calculate
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import fin_calc
from fin_corpus import Corpus
from fin_data import is_trivial
from fin_num import norm_label, norm_sent, numbers_in, parse_cell

TOOLS = ("search_filings", "read_page", "table_schema", "lookup_table", "calculate", "submit_answer")
COST_UNITS = {"search_filings": 2.0, "read_page": 1.0, "table_schema": 0.5, "lookup_table": 1.0, "calculate": 0.5,
              "submit_answer": 0.0, "invalid": 2.0}
DEFAULT_COST_UNIT = 0.005
_YEAR = re.compile(r"^(19[89]\d|20[0-3]\d)$")
_NUM = re.compile(r"\d[\d,]*\.?\d*")


@dataclass
class Limits:
    search_k: int = 5
    search_chars: int = 900
    snippet_chars: int = 160
    row_line_chars: int = 220
    read_max_n: int = 8
    read_chars: int = 1400
    read_sent_chars: int = 400
    schema_chars: int = 900
    schema_label_chars: int = 80
    lookup_max_rows: int = 3
    lookup_chars: int = 900
    answer_chars: int = 60


@dataclass
class ToolResult:
    text: str
    ok: bool
    error_type: str | None = None
    obs: list = field(default_factory=list)
    pages: tuple = ()
    extra: dict = field(default_factory=dict)


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": required}}}


def tool_specs(names=TOOLS, k: int = 1, L: Limits | None = None) -> list:
    L = L or Limits()
    sub_props = {"answer": {"type": "string", "description": "A number (percentages may be written like 12.5%) or yes/no."}}
    sub_req = ["answer"]
    if k > 1:
        sub_props = {"question": {"type": "integer", "description": f"Question number (1-{k})."}, **sub_props}
        sub_req = ["question", "answer"]
    specs = {
        "search_filings": _fn(
            "search_filings",
            f"Search this company's annual-report pages. Returns up to {L.search_k} matching text passages or table "
            "rows with their page_id. Numbers in passages and all table values are hidden in the results.",
            {"query": {"type": "string", "description": "Search words."},
             "year": {"type": "string", "description": "Optional: only pages of this report year, e.g. \"2010\"."}},
            ["query"]),
        "read_page": _fn(
            "read_page",
            f"Read the text of a page: up to {L.read_max_n} sentences starting at sentence `start`. "
            "A table on the page is shown only as a placeholder.",
            {"page_id": {"type": "string", "description": "Page id from search results."},
             "start": {"type": "integer", "description": "First sentence number (default 0)."},
             "n": {"type": "integer", "description": f"Number of sentences (1-{L.read_max_n}, default {L.read_max_n})."}},
            ["page_id"]),
        "table_schema": _fn(
            "table_schema", "Show the row labels and column headers of the table on a page (no values).",
            {"page_id": {"type": "string", "description": "Page id."}}, ["page_id"]),
        "lookup_table": _fn(
            "lookup_table",
            f"Show the cell values of up to {L.lookup_max_rows} rows of the table on a page. Rows and columns can be "
            "given by number or by label.",
            {"page_id": {"type": "string", "description": "Page id."},
             "rows": {"type": "array", "items": {"type": ["integer", "string"]},
                      "description": f"Row numbers or row labels (at most {L.lookup_max_rows})."},
             "cols": {"type": "array", "items": {"type": ["integer", "string"]},
                      "description": "Optional: column numbers or headers to show (default: all)."}},
            ["page_id", "rows"]),
        "calculate": _fn(
            "calculate",
            "Evaluate an arithmetic expression: numbers, + - * / ** ( ), 12% = 0.12, and the functions abs, round, "
            "min, max, sum, avg. Do not use thousands separators.",
            {"expression": {"type": "string", "description": "For example (5829 - 5735) / 5735 * 100"}},
            ["expression"]),
        "submit_answer": _fn(
            "submit_answer",
            "Submit the final answer" + (" to one question. Each question can be answered once; the episode ends "
                                         "when all are answered." if k > 1 else ". Ends the episode."),
            sub_props, sub_req),
    }
    return [specs[n] for n in names]


# ----------------------------------------------------------------------------------------- validation
def _int(v, lo, hi):
    if isinstance(v, bool):
        return None
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        v = int(v.strip())
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, int) and lo <= v <= hi:
        return v
    return None


def validate_args(name: str, args, k: int, L: Limits) -> tuple:
    """-> (clean_args, None) or (None, error message)."""
    if not isinstance(args, dict):
        return None, "Error: arguments must be a JSON object"
    a = dict(args)
    if name == "search_filings":
        q = a.get("query")
        if not isinstance(q, str) or not (3 <= len(q.strip()) <= 200):
            return None, "Error: query must be a string of 3-200 characters"
        y = a.get("year")
        if y in (None, "", "null"):
            y = None
        else:
            y = str(y).strip()
            if not _YEAR.match(y):
                return None, "Error: year must look like \"2010\""
        return {"query": q.strip(), "year": y}, None
    if name in ("read_page", "table_schema", "lookup_table"):
        pid = a.get("page_id")
        if not isinstance(pid, str) or not pid.strip():
            return None, "Error: page_id must be a string from the search results"
        out = {"page_id": pid.strip().strip("[]").removesuffix(".pdf")}
        if name == "read_page":
            st = 0 if a.get("start") is None else _int(a.get("start"), 0, 10_000)
            n = L.read_max_n if a.get("n") is None else _int(a.get("n"), 1, L.read_max_n)
            if st is None or n is None:
                return None, f"Error: start must be an integer >= 0 and n an integer 1-{L.read_max_n}"
            out.update(start=st, n=n)
        if name == "lookup_table":
            rows = a.get("rows")
            if isinstance(rows, (int, str)):
                rows = [rows]
            if not isinstance(rows, list) or not 1 <= len(rows) <= L.lookup_max_rows or \
                    not all(isinstance(r, (int, str)) and not isinstance(r, bool) for r in rows):
                return None, f"Error: rows must be a list of 1-{L.lookup_max_rows} row numbers or labels"
            cols = a.get("cols")
            if cols in (None, [], ""):
                cols = None
            elif isinstance(cols, (int, str)):
                cols = [cols]
            if cols is not None and (not isinstance(cols, list) or len(cols) > 20 or
                                     not all(isinstance(c, (int, str)) and not isinstance(c, bool) for c in cols)):
                return None, "Error: cols must be a list of column numbers or headers"
            out.update(rows=rows, cols=cols)
        return out, None
    if name == "calculate":
        e = a.get("expression")
        if isinstance(e, (int, float)) and not isinstance(e, bool):
            e = str(e)
        if not isinstance(e, str) or not e.strip():
            return None, "Error: expression must be a non-empty string"
        return {"expression": e.strip()}, None
    if name == "submit_answer":
        ans = a.get("answer")
        if isinstance(ans, (int, float)) and not isinstance(ans, bool):
            ans = repr(ans) if isinstance(ans, float) else str(ans)
        if not isinstance(ans, str) or not ans.strip() or len(ans) > L.answer_chars:
            return None, f"Error: answer must be a non-empty string of at most {L.answer_chars} characters"
        q = 1
        if k > 1:
            q = _int(a.get("question"), 1, k)
            if q is None:
                return None, f"Error: question must be an integer 1-{k}"
        return {"question": q, "answer": ans.strip()}, None
    return None, f"Error: unknown tool {name!r}"


def canonical_key(name: str, a: dict) -> str:
    if name == "search_filings":
        return f"search|{' '.join(a['query'].lower().split())}|{a.get('year') or ''}"
    if name == "read_page":
        return f"read|{a['page_id'].lower()}|{a['start']}|{a['n']}"
    if name == "table_schema":
        return f"schema|{a['page_id'].lower()}"
    if name == "lookup_table":
        rows = ",".join(sorted(str(r).strip().lower() for r in a["rows"]))
        cols = ",".join(sorted(str(c).strip().lower() for c in (a.get("cols") or [])))
        return f"lookup|{a['page_id'].lower()}|{rows}|{cols}"
    if name == "calculate":
        return "calc|" + "".join(a["expression"].split())
    return f"{name}|{a}"


# ----------------------------------------------------------------------------------------- helpers
def _cap(lines: list, max_chars: int, note: str = "...[truncated]") -> tuple:
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text, False
    out, used = [], 0
    budget = max_chars - len(note) - 1
    for l in lines:
        if used + len(l) + 1 > budget:
            if not out:
                out.append(l[: max(0, budget - 1)])
            break
        out.append(l)
        used += len(l) + 1
    out.append(note)
    return "\n".join(out), True


def _mask_numbers(s: str) -> str:
    """Hide numbers in a search snippet; 4-digit years stay visible (they help to tell reports apart)."""
    return _NUM.sub(lambda m: m.group(0) if _YEAR.match(m.group(0).rstrip(".")) else "#", s)


def _clip(s: str, n: int) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + chr(0x2026)


class PageAccess:
    """What one episode may see: pages of company visible from split."""

    def __init__(self, corpus: Corpus, company: str, split: str):
        self.corpus = corpus
        self.company = company
        self.split = split
        self.allowed = set(corpus.visible_pages(company, split))

    def get(self, pid: str):
        if pid in self.allowed:
            return self.corpus.pages[pid]
        low = {p.lower(): p for p in self.allowed}
        q = pid.lower()
        if q in low:
            return self.corpus.pages[low[q]]
        return None


def _unknown_page(pid):
    return ToolResult(f"Error: unknown page_id {pid!r}. Use page ids exactly as shown by search_filings.", False,
                      "unknown_page")


# ----------------------------------------------------------------------------------------- tools
def tool_search(acc: PageAccess, a: dict, L: Limits) -> ToolResult:
    hits = acc.corpus.search(acc.company, acc.split, a["query"], a.get("year"), L.search_k)
    if not hits:
        y = f" for year {a['year']}" if a.get("year") else ""
        return ToolResult(f"No matching passages{y}.", True, None)
    lines = [f"Results for \"{_clip(a['query'], 80)}\":"]
    pages = []
    for n, u in enumerate(hits, 1):
        pg = acc.corpus.pages[u["page_id"]]
        pages.append(u["page_id"])
        if u["kind"] == "text":
            snip = _clip(_mask_numbers(u["text"]), L.snippet_chars)
            lines.append(f"{n}. [{u['page_id']}] ({pg['year']} report) text, sentences {u['start']}-{u['end']}: {snip}")
        else:
            head = "; ".join(_clip(c, 40) or f"col {j}" for j, c in enumerate(pg["table"][0][1:], 1)) if pg["table"] else ""
            line = (f"{n}. [{u['page_id']}] ({pg['year']} report) table row {u['row']}: {_clip(u['label'], 90)} "
                    f"| columns: {head} (values hidden: use lookup_table)")
            lines.append(_clip(line, L.row_line_chars))
    text, cut = _cap(lines, L.search_chars)
    return ToolResult(text, True, None, [], tuple(pages), {"hit_pages": pages, "truncated": cut})


def read_shown(pg: dict, start: int, n: int, L: Limits) -> list:
    """Sentence indices read_page(start, n) displays: up to n non-trivial sentences from start, stopping early when
    the character budget would be exceeded (at least one sentence is always shown)."""
    sents = pg["sents"]
    used = len(f"Page {pg['page_id']} ({pg['year']} report), {len(sents)} sentences:")
    out = []
    for i in [i for i, s in enumerate(sents) if not is_trivial(s) and i >= start][:n]:
        line = f"[{i}] {_clip(sents[i], L.read_sent_chars)}"
        if used + len(line) + 1 > L.read_chars - 60 and out:
            break
        out.append(i)
        used += len(line) + 1
    return out


def tool_read(acc: PageAccess, a: dict, L: Limits) -> ToolResult:
    pg = acc.get(a["page_id"])
    if pg is None:
        return _unknown_page(a["page_id"])
    pid = pg["page_id"]
    sents = pg["sents"]
    nontriv = [i for i, s in enumerate(sents) if not is_trivial(s)]
    if a["start"] >= len(sents) and sents:
        return ToolResult(f"Error: start {a['start']} is beyond the last sentence ({len(sents) - 1}).", False, "bad_args")
    shown = [i for i in nontriv if i >= a["start"]][: a["n"]]
    lines = [f"Page {pid} ({pg['year']} report), {len(sents)} sentences:"]
    obs = []
    has_table = bool(pg["table"])
    placed = not has_table or a["start"] > pg["tpos"]
    last = None
    for i in read_shown(pg, a["start"], a["n"], L):
        if not placed and i >= pg["tpos"]:
            lines.append(f"[TABLE: {len(pg['table'])} rows x {max(len(r) for r in pg['table'])} cols - use "
                         "table_schema / lookup_table]")
            placed = True
        lines.append(f"[{i}] {_clip(sents[i], L.read_sent_chars)}")
        obs.append(("sent", pid, i, norm_sent(sents[i]), numbers_in(sents[i])))
        last = i
    if not placed and last is not None and last == nontriv[-1]:
        lines.append(f"[TABLE: {len(pg['table'])} rows - use table_schema / lookup_table]")
    rest = [i for i in nontriv if last is not None and i > last]
    if not shown:
        lines.append("(no more text on this page)")
    lines.append(f"(next start={rest[0]})" if rest else "(end of page text)")
    return ToolResult("\n".join(lines), True, None, obs, (pid,))


def _table_or_err(acc, pid):
    pg = acc.get(pid)
    if pg is None:
        return None, _unknown_page(pid)
    if not pg["table"] or len(pg["table"]) < 2:
        return None, ToolResult(f"Page {pg['page_id']} has no table.", False, "no_table", pages=(pg["page_id"],))
    return pg, None


def tool_schema(acc: PageAccess, a: dict, L: Limits) -> ToolResult:
    pg, err = _table_or_err(acc, a["page_id"])
    if err:
        return err
    t = pg["table"]
    ncol = max(len(r) for r in t)
    lines = [f"Table on page {pg['page_id']} ({pg['year']} report): {len(t) - 1} rows x {ncol - 1} value columns",
             "Columns: " + " | ".join(f"[{j}] {_clip(c, 60) or '(no header)'}" for j, c in enumerate(t[0][1:], 1)),
             "Rows:"]
    for r in range(1, len(t)):
        lines.append(f"[{r}] {_clip(t[r][0] if t[r] else '', L.schema_label_chars) or '(no label)'}")
    text, cut = _cap(lines, L.schema_chars)
    hdr = t[0]
    obs = [("cell", pg["page_id"], 0, j, norm_label(hdr[0] if hdr else ""), parse_cell(c), numbers_in(str(c)))
           for j, c in enumerate(hdr[1:], 1)]  # header cells (row 0) are shown by the schema
    return ToolResult(text, True, None, obs, (pg["page_id"],), {"truncated": cut})


def _match(items: list, want, kind: str):
    """items: [(index, label)]; want: int index or label. -> index | None, suggestions"""
    if isinstance(want, int) or (isinstance(want, str) and want.strip().isdigit() and
                                 not any(norm_label(l) == want.strip() for _, l in items)):
        i = int(want)
        return (i if any(i == j for j, _ in items) else None), []
    w = norm_label(want)
    for j, l in items:
        if norm_label(l) == w:
            return j, []
    sub = [j for j, l in items if w and (w in norm_label(l) or norm_label(l) in w) and norm_label(l)]
    if len(sub) == 1:
        return sub[0], []
    wt = set(w.split())
    scored = sorted(((len(wt & set(norm_label(l).split())) / max(1, len(wt | set(norm_label(l).split()))), j, l)
                     for j, l in items), reverse=True)
    if scored and scored[0][0] >= 0.6 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
        return scored[0][1], []
    return None, [f"[{j}] {_clip(l, 60)}" for _, j, l in scored[:3]]


def tool_lookup(acc: PageAccess, a: dict, L: Limits) -> ToolResult:
    pg, err = _table_or_err(acc, a["page_id"])
    if err:
        return err
    t = pg["table"]
    pid = pg["page_id"]
    rows_items = [(r, str(t[r][0]) if t[r] else "") for r in range(1, len(t))]
    col_items = [(j, str(c)) for j, c in enumerate(t[0][1:], 1)]
    ncol = max(len(r) for r in t)
    if len(col_items) < ncol - 1:
        col_items += [(j, "") for j in range(len(col_items) + 1, ncol)]
    rows = []
    for w in a["rows"]:
        r, sug = _match(rows_items, w, "row")
        if r is None:
            return ToolResult(f"Error: no row {w!r}. Closest rows: " + "; ".join(sug) if sug else f"Error: no row {w!r}.",
                              False, "unknown_row", pages=(pid,))
        rows.append(r)
    cols = [j for j, _ in col_items]
    if a.get("cols"):
        cols = []
        for w in a["cols"]:
            j, sug = _match(col_items, w, "col")
            if j is None:
                return ToolResult(f"Error: no column {w!r}. Closest columns: " + "; ".join(sug), False, "unknown_col",
                                  pages=(pid,))
            cols.append(j)
    lines = [f"Table on page {pid} ({pg['year']} report):"]
    obs = []
    for r in dict.fromkeys(rows):
        row = t[r]
        cells = []
        for j in cols:
            v = row[j] if j < len(row) else ""
            h = t[0][j] if j < len(t[0]) else ""
            cells.append(f"[{j}] {_clip(h, 50) or 'col ' + str(j)} = {_clip(v, 40) or '(empty)'}")
            obs.append(("cell", pid, r, j, norm_label(row[0] if row else ""), parse_cell(v), numbers_in(str(v))))
        lines.append(f"row [{r}] {_clip(row[0] if row else '', 80)}: " + " | ".join(cells))
    text, cut = _cap(lines, L.lookup_chars)
    return ToolResult(text, True, None, obs, (pid,), {"truncated": cut})


def tool_calculate(a: dict) -> ToolResult:
    r = fin_calc.calculate(a["expression"])
    if not r.ok:
        return ToolResult(f"Error: {r.error}", False, "calc_error")
    return ToolResult(f"{_clip(a['expression'], 120)} = {fin_calc.fmt(r.value)}", True, None,
                      [("calc", r.node_values)], extra={"value": r.value})


def run_tool(acc: PageAccess, name: str, a: dict, L: Limits) -> ToolResult:
    if name == "search_filings":
        return tool_search(acc, a, L)
    if name == "read_page":
        return tool_read(acc, a, L)
    if name == "table_schema":
        return tool_schema(acc, a, L)
    if name == "lookup_table":
        return tool_lookup(acc, a, L)
    if name == "calculate":
        return tool_calculate(a)
    raise ValueError(name)
