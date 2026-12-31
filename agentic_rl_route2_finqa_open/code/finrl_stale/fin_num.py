"""Number parsing shared by data preparation, tools, potential and judge (FinQA conventions).

FinQA cells look like "$ 1033", "-19 ( 19 )", "( 10 ) % (  % )", "22.10% ( 22.10 % )", "$ -23158 ( 23158 )";
answers like "1.6%", "$ 13 million", "-3.2%", "380"; program arguments like "5829", "23.6%", "const_100", "#0".
"""

from __future__ import annotations

import math
import re

_FIRST = re.compile(r"(\(\s*)?(-\s*)?\$?\s*((?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")
_ALLNUM = re.compile(r"\d[\d,]*\.?\d*|\.\d+")


def parse_cell(s) -> float | None:
    """First number of a table cell / answer string, signed: a leading '-' or an opening '(' before the number
    means negative ("(10)" -> -10, "$ -23158 ( 23158 )" -> -23158). '%' is NOT applied (cell "22.10%" -> 22.1)."""
    if s is None:
        return None
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s)
    s = str(s).strip()
    m = _FIRST.search(s)
    if not m:
        return None
    digits = m.group(3).replace(",", "")
    try:
        v = float(digits)
    except ValueError:
        return None
    neg = bool(m.group(2)) or (bool(m.group(1)) and ")" in s[m.end():])
    # "-" directly before "$": "-$ 5"
    pre = s[: m.start()].rstrip()
    if pre.endswith("-") and not neg:
        neg = True
    return -v if neg else v


def numbers_in(text: str) -> list[float]:
    """All unsigned numbers in a text (commas removed)."""
    out = []
    for m in _ALLNUM.finditer(text or ""):
        t = m.group(0).rstrip(".").replace(",", "")
        try:
            out.append(float(t))
        except ValueError:
            pass
    return out


def close(a: float, b: float, rel: float = 1e-4, abs_tol: float = 1e-9) -> bool:
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), abs_tol)


def same_number(v: float, w: float) -> bool:
    """Equality used to locate a program argument among cells / text numbers (sign-insensitive: FinQA writes
    negative cells as '( 19 )' while programs often use the positive value)."""
    return close(abs(v), abs(w), 1e-6, 1e-9)


def norm_label(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\(\s*[a-z0-9]\s*\)", " ", s)  # footnote markers "( a )"
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def norm_sent(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9.%$-]+", " ", (s or "").lower()).split())


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
