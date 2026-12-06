"""Answer judging (DESIGN_R2.md section 6.2). Gold = FinQA exe_ans (float, or "yes"/"no").

Submitted answer x (string or number):
  * yes/no gold: correct iff the submission's first word is yes/no and equal.
  * numeric gold g:
      parse x: '$', ',' and spaces ignored; "(5)" -> -5; a '%' sign sets pct.
      candidates C = {x}; if pct or the question has percent intent: C |= {x/100}; if percent intent and not pct:
      C |= {100 x}  (model gave a fraction where the gold is already in percent units, e.g. multiply(#1, const_100)).
      correct iff some c in C satisfies |c - g| <= rel * |g|  (g == 0: |c| <= 1e-6). rel = 1% (main), 0.1% (strict).
      Sign is strict ("ignore_sign" variant reported separately). No x1000 / x1e6 unit conversions.
"""

from __future__ import annotations

import re

from fin_num import parse_cell

_PCT_STRICT = re.compile(r"percent|percentage|%", re.I)


def percent_intent(question: str, answer_field: str | None = None) -> bool:
    """True when the expected answer is naturally written as a percentage. Uses the annotator's answer string
    (training-side information; never shown to the model) and explicit wording in the question."""
    if answer_field and "%" in str(answer_field):
        return True
    return bool(_PCT_STRICT.search(question or ""))


_STRICT_NUM = re.compile(
    r"^[+-]?\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d*)?(?:[eE][+-]?\d+)?\s*%?$")
_STRICT_PAREN = re.compile(r"^\(\s*\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?\s*%?\s*\)$")
_STRICT_YESNO = re.compile(r"^(yes|no)\.?$", re.I)
STRICT_FORMAT_MSG = ("Error: invalid answer format. Submit only a number (digits, optionally with a sign, a decimal "
                     "point, thousands separators, %, $ or parentheses for a negative value; e.g. 12.5, -3.2%, "
                     "$1,234, (56)) or yes / no, without units or words. The question is still unanswered.")


def strict_format_ok(x) -> bool:
    """v1.1 SUBMIT_STRICT: the whole answer is one number in the accepted notation, or yes / no."""
    s = str(x).strip()
    if _STRICT_YESNO.match(s):
        return True
    if not re.search(r"\d", s):
        return False
    t = s.replace(" ", "")
    if t.startswith("-$"):
        t = "$-" + t[2:]
    t2 = t.replace("$-", "-") if t.startswith("$-") else t
    return bool(_STRICT_NUM.match(t2) or _STRICT_PAREN.match(t))


def parse_answer(x):
    """-> ("yesno", "yes"|"no") | ("num", value, pct) | None"""
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return ("num", float(x), False)
    s = str(x).strip()
    if not s:
        return None
    w = re.match(r"\s*(yes|no)\b", s, re.I)
    if w:
        return ("yesno", w.group(1).lower())
    v = parse_cell(s)
    if v is None:
        return None
    return ("num", v, "%" in s)


def judge(x, gold, pct_intent: bool = False, rel: float = 0.01, ignore_sign: bool = False) -> bool:
    p = parse_answer(x)
    if p is None:
        return False
    if isinstance(gold, str):
        return p[0] == "yesno" and p[1] == gold.strip().lower()
    if p[0] != "num":
        return False
    v, pct = p[1], p[2]
    cands = {v}
    if pct or pct_intent:
        cands.add(v / 100.0)
    if pct_intent and not pct:
        cands.add(v * 100.0)
    g = float(gold)
    for c in cands:
        if ignore_sign:
            c, gg = abs(c), abs(g)
        else:
            gg = g
        if gg == 0:
            if abs(c) <= 1e-6:
                return True
        elif abs(c - gg) <= rel * abs(gg):
            return True
    return False


def _decimals(s: str) -> int | None:
    m = re.search(r"\d[\d,]*(?:\.(\d+))?", s)
    if not m:
        return None
    return len(m.group(1) or "")


def _sigdigits(s: str) -> int:
    m = re.search(r"\d[\d,]*(?:\.\d+)?", s)
    d = (m.group(0) if m else "").replace(",", "").replace(".", "").lstrip("0")
    return len(d)


def judge_rounded(x, gold, pct_intent: bool = False) -> bool:
    """Secondary (post-hoc only, D-r2-3): the submission equals the gold rounded to the submission's own number of
    decimal places (also x100 / /100 percent forms as in judge()), and the submission has >= 2 significant digits.
    Never used for the training reward or for checkpoint selection."""
    if judge(x, gold, pct_intent):
        return True
    p = parse_answer(x)
    if p is None or p[0] != "num" or isinstance(gold, str):
        return False
    s = str(x)
    nd = _decimals(s)
    if nd is None or _sigdigits(s) < 2:
        return False
    v, pct = p[1], p[2]
    g = float(gold)
    targets = {g}
    if pct or pct_intent:
        targets.add(100.0 * g)
    if pct_intent and not pct:
        targets.add(g / 100.0)
    return any(abs(round(t, nd) - v) < 0.5 * 10 ** (-nd) * 1e-6 + 1e-12 for t in targets)


def judge_all(x, gold, pct_intent: bool) -> dict:
    """Main + diagnostic variants for one submission."""
    return {"correct": judge(x, gold, pct_intent), "strict": judge(x, gold, pct_intent, rel=0.001),
            "ignore_sign": judge(x, gold, pct_intent, ignore_sign=True)}


def format_gold(gold, answer_field: str | None, pct_intent: bool) -> str:
    """How the demonstration submits the gold answer (always judged correct by judge())."""
    if isinstance(gold, str):
        return gold
    g = float(gold)
    a = parse_cell(answer_field) if answer_field else None
    if answer_field and "%" in str(answer_field):
        if a is not None and abs(a - 100 * g) <= abs(a - g):
            return _sig(100 * g) + "%"
        return _sig(g) + "%"
    return _sig(g)


def _sig(v: float) -> str:
    s = f"{v:.6g}"
    if "e" in s:
        s = f"{v:.6f}".rstrip("0").rstrip(".")
    return s
