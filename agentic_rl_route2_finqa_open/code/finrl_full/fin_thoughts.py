"""Explained ("full") reasoning for the oracle demonstrations (H-r2-23) and the hard leak check.

fin_demos.run_oracle(..., thought_style="full") asks a FullThinker for every turn's thought instead of the short
template sentence. Each thought says WHY the step is taken:
  search     which company / year / quantity the question needs, hence what to search for
  read       why this page (the search result line that pointed to it: page id, report year, text vs table)
  schema     why this table (the search hit row and its label)
  lookup     which rows / column the question needs, from the schema just shown
  (facts)    the next thought first restates what the last tool returned: row label, column header, value
             (cells) or the figure and its sentence (text)
  calculate  the formula with every operand named after an obtained value; multi-step programs name the
             intermediate quantities (letters, no numbers: they are not computed before the calculator runs)
  submit     the calculator's result and one sentence checking units / percent / sign / yes-no
Wording varies deterministically (choice keyed on sha1 of sid, question, step kind; no random numbers).

Leak check (thought_leaks): every number in a thought must already appear in the context the model has seen
before that turn (the user message and all earlier tool returns, calculate results included; numbers are compared
by value, thousands commas ignored), and every double-quoted phrase must appear there too (case and whitespace
insensitive). Constants of formulas are written as words ("one hundred"). A demonstration whose thought fails the
check is rejected by run_oracle with reason "thought_leak".
"""

from __future__ import annotations

import hashlib
import re

_NUM = re.compile(r"(?<![A-Za-z_\d])\d+(?:,\d{3})*(?:\.\d+)?|(?<![A-Za-z_\d])\.\d+")
_QUOTE = re.compile(r"\"([^\"]+)\"")
CONST_WORDS = {1.0: "one", 2.0: "two", 3.0: "three", 4.0: "four", 5.0: "five", 6.0: "six", 7.0: "seven",
               8.0: "eight", 9.0: "nine", 10.0: "ten", 12.0: "twelve", 100.0: "one hundred", 1000.0: "one thousand",
               1000000.0: "one million", -1.0: "minus one"}
OP_SYM = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "**", "greater": "-"}
OP_SEM = {"add": "the total", "subtract": "the difference", "multiply": "the product", "divide": "the ratio",
          "exp": "the power", "greater": "the comparison"}


def _norm(s: str) -> str:
    return " ".join(str(s).lower().replace(chr(0x2026), " ").split())


def numbers(text: str) -> list:
    out = []
    for m in _NUM.finditer(text):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    return out


def thought_leaks(thought: str, context: list) -> list:
    """-> list of offending items ("num:<value>" / "quote:<phrase>"); [] = clean."""
    seen = set()
    for c in context:
        seen.update(numbers(c))
    ctx = _norm(" \n ".join(context))
    bad = []
    for v in numbers(thought):
        if not any(v == s or abs(v - s) <= 1e-9 * max(1.0, abs(s)) for s in seen):
            bad.append(f"num:{v:g}")
    for q in _QUOTE.findall(thought):
        if _norm(q) and _norm(q) not in ctx:
            bad.append("quote:" + q[:60])
    if "<tool_call>" in thought or "</tool_call>" in thought or "<|im_" in thought:
        bad.append("markup")
    return bad


def _cut(s: str, n: int = 40) -> str:
    s = " ".join(str(s).split()).rstrip("?").strip()
    if len(s) <= n:
        return s
    w = s[:n].rsplit(" ", 1)[0]
    return w if len(w) >= 8 else s[:n]


class FullThinker:
    """One per episode. run_oracle calls note_result() after every tool call and the *_thought() methods before."""

    def __init__(self, task):
        self.task = task
        self.k = task.k
        self.pending: list[str] = []  # facts from the last tool return, restated in the next thought
        self.hit_line: dict | None = None
        self.schema_rows: dict = {}
        self.calc_value: str | None = None

    # ------------------------------------------------------------------ helpers
    def _pick(self, key: str, options: list) -> str:
        h = int(hashlib.sha1(f"{self.task.sid}|{key}".encode()).hexdigest(), 16)
        return options[h % len(options)]

    def _qname(self, qi: int) -> str:
        return "The question" if self.k == 1 else f"Question {qi}"

    def _facts_prefix(self, key: str) -> str:
        if not self.pending:
            return ""
        lead = self._pick(key + "|facts", ["From that result: ", "What I got: ", "So far I have: "])
        s = lead + "; ".join(self.pending) + ". "
        self.pending = []
        return s

    # ------------------------------------------------------------------ observations
    def note_search(self, pid: str, content: str):
        self.hit_line = None
        for line in content.splitlines():
            m = re.match(r"(\d+)\. \[([^\]]+)\] \((\d{4}) report\) (text, sentences (\d+)-(\d+)|table row (\d+): (.*?) \|)", line)
            if m and m.group(2) == pid:
                self.hit_line = {"n": m.group(1), "pid": pid, "year": m.group(3),
                                 "kind": "text" if m.group(4).startswith("text") else "table",
                                 "s0": m.group(5), "s1": m.group(6), "row": m.group(7), "label": m.group(8)}
                break

    def note_schema(self, content: str):
        self.schema_rows = {}
        for line in content.splitlines():
            m = re.match(r"\[(\d+)\] (.*)$", line.strip())
            if m:
                self.schema_rows[int(m.group(1))] = m.group(2)

    def note_cells(self, page: dict, cells: list):
        for c in cells:
            hdr = page["table"][0][c["col"]] if page["table"] and c["col"] < len(page["table"][0]) else ""
            lab = page["table"][c["row"]][0]
            col = f'"{_cut(hdr)}"' if _cut(hdr) else f"column {c['col']}"
            self.pending.append(f'"{_cut(lab)}" under {col} is {" ".join(str(c["text"]).split())}')

    def note_sentences(self, operands: list, shown: list):
        for od in operands:
            if od["kind"] == "sent" and od["i"] in shown:
                self.pending.append(f"sentence [{od['i']}] gives {od['raw']}")

    def note_calc(self, content: str):
        first = content.splitlines()[0] if content else ""
        self.calc_value = first.rsplit(" = ", 1)[-1].strip() if " = " in first else None

    # ------------------------------------------------------------------ thoughts
    def search_thought(self, qi: int, q: dict, retry: bool, hit_pids: list | None = None) -> str:
        key = f"{qi}|search|{int(retry)}"
        pre = self._facts_prefix(key)
        if retry:
            shown = ", ".join(hit_pids[:3]) if hit_pids else "none"
            return pre + self._pick(key, [
                f"The results ({shown}) do not include the page I need for this question. I will search again with "
                f"more specific wording taken from the line item the question is about.",
                f"None of these hits ({shown}) looks like the right page, so I will rephrase the search with more "
                f"specific terms and keep the year filter.",
            ])
        qt = _cut(q["question"], 90)
        y = q.get("year")
        return pre + self._pick(key, [
            f"{self._qname(qi)} asks \"{qt}\". It is about {self.task.company} in {y}, so the figures should be in the "
            f"{y} annual report; I will search with the key terms of the question and restrict the search to {y}.",
            f"Next: \"{qt}\". I need {self.task.company}'s numbers for {y}. The {y} report is where they are, so I "
            f"search for the question's wording with the year set to {y}.",
            f"Now {self._qname(qi).lower()}: \"{qt}\". This needs a figure of {self.task.company} for {y}; I will look "
            f"for the page of the {y} report that covers it by searching the question terms for {y}.",
        ])

    def _why_page(self, pid: str) -> str:
        h = self.hit_line
        if h is None:
            return f"Page {pid} is the page from the search results that covers this question"
        if h["kind"] == "text":
            return (f"Result {h['n']} is a text passage on page {pid} of the {h['year']} report (sentences "
                    f"{h['s0']}-{h['s1']}) and it is about what the question asks")
        return (f"Result {h['n']} is row {h['row']} \"{_cut(h['label'])}\" of the table on page {pid} "
                f"({h['year']} report), which is the line item the question is about")

    def read_thought(self, qi: int, pid: str, start: int, first: bool) -> str:
        key = f"{qi}|read|{start}"
        pre = self._facts_prefix(key)
        if first:  # no sentence number: only the hit's range is in the context
            return pre + self._why_page(pid) + ". " + self._pick(key, [
                "The figure I need is in the text, so I will read the page around those sentences.",
                "I will read its text where the relevant passage is.",
            ])
        return pre + self._pick(key, [
            f"What I have read does not yet contain every figure the question needs; I will continue reading page "
            f"{pid} further on.",
            f"Still missing a figure from the text of page {pid}; reading on.",
        ])

    def schema_thought(self, qi: int, pid: str) -> str:
        key = f"{qi}|schema"
        pre = self._facts_prefix(key)
        return pre + self._why_page(pid) + ". " + self._pick(key, [
            "The values are in that table, so before looking anything up I check its rows and columns.",
            "I will first look at the table layout (row labels and column headers) to pick the right cells.",
        ])

    def lookup_thought(self, qi: int, page: dict, rows: list, cols: list) -> str:
        key = f"{qi}|lookup|{rows[0]}"
        pre = self._facts_prefix(key)
        labs = [f'[{r}] "{_cut(self.schema_rows.get(r, page["table"][r][0]))}"' for r in rows]
        hdrs = sorted({_cut(page["table"][0][j]) for j in cols if page["table"][0][j].strip()})
        col = (" and ".join(f'"{h}"' for h in hdrs) + (" columns match" if len(hdrs) > 1 else " column matches")) if hdrs else "value columns match"
        what = ", ".join(labs)
        return pre + self._pick(key, [
            f"The schema shows row{'s' if len(rows) > 1 else ''} {what}, which the question depends on, and the "
            f"{col} the period asked about. I will look up {'these rows' if len(rows) > 1 else 'this row'}.",
            f"The rows I need are {what}; the {col} the question's period. Looking {'them' if len(rows) > 1 else 'it'} up.",
        ])

    def calc_thought(self, qi: int, q: dict, steps: list, operands: dict, page: dict) -> str:
        key = f"{qi}|calc"
        pre = self._facts_prefix(key)
        letters = iter("ABCDEFGHJKLMN")
        inter = iter("XYZUVW")
        leaf_names, defs, lines, step_names = {}, [], [], []
        for si, (op, args) in enumerate(steps):
            if op.startswith("table_"):
                fn = {"table_sum": "sum", "table_average": "average", "table_max": "maximum", "table_min": "minimum"}[op]
                r = operands.get(("row", si))
                lab = _cut(page["table"][r][0]) if r is not None else "the row"
                expr = f'the {fn} of the values in row "{lab}"'
            else:
                parts = []
                for ai, a in enumerate(args):
                    if a[0] == "ref":
                        parts.append(step_names[a[1]])
                    elif a[0] == "const":
                        parts.append(CONST_WORDS.get(float(a[1]), str(a[1])))
                    elif a[0] == "num":
                        od = operands[(si, ai)]
                        if od["key"] not in leaf_names:
                            nm = next(letters)
                            leaf_names[od["key"]] = nm
                            defs.append(f"{nm} = {od['desc']}")
                        parts.append(leaf_names[od["key"]])
                    else:
                        parts.append("zero")
                expr = f"{parts[0]} {OP_SYM[op]} {parts[1]}" + f" ({OP_SEM[op]})"
            last = si == len(steps) - 1
            nm = "the result" if last else next(inter)
            step_names.append(nm)
            lines.append(f"{nm} = {expr}")
        intro = self._pick(key, ["To answer \"{q}\" I need: ", "The computation for \"{q}\": ",
                                 "For \"{q}\" the formula is built from what I collected: "]).format(q=_cut(q["question"], 60))
        body = ("Let " + "; ".join(defs) + ". " if defs else "") + \
            (("Then " + ", then ".join(lines)) if len(lines) > 1 else lines[0][:1].upper() + lines[0][1:]) + "."
        return pre + intro + body + " " + self._pick(key + "|run", ["I will let the calculator do the arithmetic.",
                                                                     "Now I compute it with the calculator."])

    def submit_thought(self, qi: int, q: dict, kind: str, answer: str) -> str:
        answer_is_pct = answer.endswith("%")
        scaled = False
        if answer_is_pct and self.calc_value is not None:
            try:
                a, c = float(answer[:-1].replace(",", "")), float(self.calc_value.replace(",", ""))
                scaled = c != 0 and abs(a - 100 * c) <= 1e-3 * abs(100 * c) and abs(a - c) > 1e-3 * abs(c)
            except ValueError:
                pass
        key = f"{qi}|submit"
        pre = self._facts_prefix(key)
        if kind == "greater" and self.calc_value is not None:
            v = self.calc_value
            pos = not v.startswith("-")
            return pre + (f"The calculator gives a difference of {v}, which is {'positive' if pos else 'negative or zero'}, "
                          f"so the answer to the yes / no question is {'yes' if pos else 'no'}.")
        if self.calc_value is not None:
            head = self._pick(key, [f"The calculator returned {self.calc_value}. ", f"The result is {self.calc_value}. "])
        else:
            head = self._pick(key, ["That is the figure the question asks for. ",
                                    "The value above answers the question directly. "])
        if scaled:
            chk = ("The question asks for a percentage and this is a fraction, so I multiply it by one hundred and "
                   "write it with a % sign.")
        elif answer_is_pct:
            chk = "The question asks for a percentage and the value is already in percent, so I add a % sign."
        elif self.calc_value is not None and self.calc_value.startswith("-"):
            chk = "The value is negative, and I keep the sign because the question asks for the change as computed."
        else:
            chk = self._pick(key + "|chk", ["It is in the same units as the reported figures, so I submit it as is.",
                                            "Units match the question (same units as the source figures); submitting it."])
        return pre + head + chk


def _context_words(sent: str, *vals, n: int = 6) -> str:
    """Up to n words of the sentence right before the first number equal to one of vals (what the figure is)."""
    for m in _NUM.finditer(sent):
        try:
            v = float(m.group(0).replace(",", ""))
        except ValueError:
            continue
        if any(abs(v - abs(x)) <= 1e-9 * max(1.0, abs(x)) for x in vals):
            words = re.sub(r"[^A-Za-z\s'-]", " ", sent[: m.start()]).split()
            return " ".join(words[-n:])
    return ""


def program_operands(q: dict, page: dict, steps: list) -> dict:
    """(step, arg) -> {"kind": "cell"|"sent", "key", "desc", "raw", "i"/"row"/"col"}; ("row", step) -> table row
    of table_* ops. Uses the same locate_arg as the required-information builder."""
    from fin_data import find_row, locate_arg, row_label_arg

    out = {}
    for si, (op, args) in enumerate(steps):
        if op.startswith("table_"):
            out[("row", si)] = find_row(page["table"], row_label_arg(args))
            continue
        for ai, a in enumerate(args):
            if a[0] != "num":
                continue
            loc = locate_arg(a[2], a[1], page, q.get("gold_rows") or [], q.get("gold_text") or [])
            raw = str(a[4]).replace("$", "").strip()
            if loc is None:
                out[(si, ai)] = {"kind": "none", "key": ("none", si, ai), "desc": raw, "raw": raw}
            elif loc[0] == "cell":
                r, j = loc[1], loc[2]
                hdr = _cut(page["table"][0][j]) if page["table"] and j < len(page["table"][0]) else ""
                lab = _cut(page["table"][r][0])
                txt = " ".join(str(page["table"][r][j]).split())
                desc = f'"{lab}"' + (f' under "{hdr}"' if hdr else "") + f" ({txt})"
                if r == 0:  # a value of the header row: its row label is never shown, only the header itself
                    desc = f'the "{hdr}" column header itself ({txt})' if hdr else txt
                out[(si, ai)] = {"kind": "cell", "key": ("cell", r, j), "desc": desc, "raw": raw, "row": r, "col": j}
            else:
                i = loc[1]
                ctx = _context_words(page["sents"][i], a[2], a[1])
                what = f"{raw} ({ctx} ...)" if ctx else raw
                out[(si, ai)] = {"kind": "sent", "key": ("sent", i, raw), "desc": f"{what} from sentence [{i}]",
                                 "raw": what, "i": i}
    return out
