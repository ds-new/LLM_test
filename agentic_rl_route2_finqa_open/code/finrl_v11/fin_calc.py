"""Safe arithmetic evaluator for the calculate tool.

The model's text is NEVER handed to eval / exec / compile / ast.parse (ast.parse itself calls compile with
PyCF_ONLY_AST). Instead: a hand-written tokenizer + recursive-descent parser that only knows

  numbers (1, 2.5, .5, 1e3), optional '%' suffix (12% = 0.12), '$' is ignored,
  + - * / ** ^ (^ = power), unary + -, parentheses,
  calls to a fixed whitelist: abs round min max sum avg mean,  list literals [a, b, c] (only as call arguments)

Anything else (letters that are not a whitelisted function name followed by '(', '_', '.', quotes, '=', ...)
is rejected. Limits: <= 200 characters, <= 100 nodes, nesting depth <= 30, |exponent| <= 10,
every intermediate |value| <= 1e15 and finite. No thousands separators (",") inside numbers: a comma always
separates call arguments.

calculate(expr) -> CalcResult(ok, value, error, node_values): node_values are the values of every operation
node (binary op, unary minus, call); the potential tracker uses them to recognise intermediate results.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

MAX_CHARS = 200
MAX_NODES = 100
MAX_DEPTH = 30
MAX_EXP = 10
MAX_ABS = 1e15
FUNCS = {
    "abs": lambda xs: abs(_one(xs)),
    "round": lambda xs: _round(xs),
    "min": lambda xs: min(_flat(xs)),
    "max": lambda xs: max(_flat(xs)),
    "sum": lambda xs: math.fsum(_flat(xs)),
    "avg": lambda xs: _avg(_flat(xs)),
    "mean": lambda xs: _avg(_flat(xs)),
}
_TOKEN = re.compile(r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[A-Za-z]+)|(?P<op>\*\*|[-+*/^()%,\[\]]))")


class CalcError(Exception):
    pass


@dataclass
class CalcResult:
    ok: bool
    value: float | None = None
    error: str | None = None
    node_values: list = field(default_factory=list)
    normalized: str | None = None


def _one(xs):
    if len(xs) != 1 or isinstance(xs[0], list):
        raise CalcError("abs() takes one number")
    return xs[0]


def _flat(xs):
    out = []
    for x in xs:
        out.extend(x if isinstance(x, list) else [x])
    if not out:
        raise CalcError("empty argument list")
    return out


def _avg(xs):
    return math.fsum(xs) / len(xs)


def _round(xs):
    if not 1 <= len(xs) <= 2 or any(isinstance(x, list) for x in xs):
        raise CalcError("round(x) or round(x, digits)")
    nd = 0 if len(xs) == 1 else xs[1]
    if nd != int(nd) or not 0 <= nd <= 10:
        raise CalcError("round digits must be an integer 0-10")
    return round(xs[0], int(nd))


def tokenize(s: str) -> list:
    toks, pos = [], 0
    s = s.replace("$", " ")
    while pos < len(s):
        if s[pos:].strip() == "":
            break
        m = _TOKEN.match(s, pos)
        if not m or m.end() == pos:
            bad = s[pos:].lstrip()[:1]
            raise CalcError(f"character {bad!r} is not allowed")
        if m.group("num") is not None:
            toks.append(("num", float(m.group("num"))))
        elif m.group("name") is not None:
            toks.append(("name", m.group("name").lower()))
        else:
            toks.append(("op", m.group("op")))
        pos = m.end()
    return toks


class _Parser:
    def __init__(self, toks):
        self.t = toks
        self.i = 0
        self.nodes = 0
        self.depth = 0
        self.values: list = []

    # -------------------------------------------------------------- helpers
    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self, kind=None, val=None):
        k, v = self.peek()
        if k is None or (kind and k != kind) or (val is not None and v != val):
            want = val or kind or "token"
            raise CalcError(f"expected {want!r} at token {self.i + 1}")
        self.i += 1
        return v

    def node(self, v):
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise CalcError(f"expression has more than {MAX_NODES} operations")
        if isinstance(v, list):
            return v
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > MAX_ABS:
            raise CalcError("result out of range")
        v = float(v)
        self.values.append(v)
        return v

    def enter(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise CalcError(f"nesting deeper than {MAX_DEPTH}")

    def leave(self):
        self.depth -= 1

    # -------------------------------------------------------------- grammar
    def expr(self):
        self.enter()
        v = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()
            r = self.term()
            v = self.node(self._num(v) + self._num(r) if op == "+" else self._num(v) - self._num(r))
        self.leave()
        return v

    def term(self):
        v = self.unary()
        while self.peek() in (("op", "*"), ("op", "/")):
            op = self.take()
            r = self.unary()
            if op == "*":
                v = self.node(self._num(v) * self._num(r))
            else:
                if self._num(r) == 0:
                    raise CalcError("division by zero")
                v = self.node(self._num(v) / self._num(r))
        return v

    def unary(self):
        if self.peek() in (("op", "-"), ("op", "+")):
            op = self.take()
            self.enter()
            v = self.unary()
            self.leave()
            return self.node(-self._num(v)) if op == "-" else v
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek() in (("op", "**"), ("op", "^")):
            self.take()
            self.enter()
            e = self.unary()
            self.leave()
            b, e = self._num(base), self._num(e)
            if abs(e) > MAX_EXP:
                raise CalcError(f"exponent larger than {MAX_EXP}")
            if b == 0 and e < 0:
                raise CalcError("division by zero")
            if b < 0 and e != int(e):
                raise CalcError("fractional power of a negative number")
            return self.node(b ** e)
        return base

    def atom(self):
        k, v = self.peek()
        if k == "num":
            self.take()
            if self.peek() == ("op", "%"):
                self.take()
                return self.node(v / 100.0)
            if abs(v) > MAX_ABS:
                raise CalcError("number out of range")
            return v
        if (k, v) == ("op", "("):
            self.take()
            r = self.expr()
            self.take("op", ")")
            return r
        if (k, v) == ("op", "["):
            raise CalcError("a list [...] is only allowed as a function argument")
        if k == "name":
            if v not in FUNCS:
                raise CalcError(f"unknown name {v!r}; allowed functions: {', '.join(sorted(FUNCS))}")
            self.take()
            self.take("op", "(")
            args = self.args(")")
            self.take("op", ")")
            try:
                return self.node(FUNCS[v](args))
            except CalcError:
                raise
            except (ValueError, TypeError, OverflowError, ZeroDivisionError) as e:
                raise CalcError(f"{v}(): {e}")
        raise CalcError(f"unexpected token {v!r}" if v is not None else "unexpected end of expression")

    def args(self, close):
        out = []
        if self.peek() == ("op", close):
            return out
        while True:
            if self.peek() == ("op", "["):
                self.take()
                self.enter()
                out.append([self._num(x) for x in self.args("]")])
                self.leave()
                self.take("op", "]")
            else:
                out.append(self.expr())
            if self.peek() == ("op", ","):
                self.take()
                continue
            return out

    @staticmethod
    def _num(v):
        if isinstance(v, list):
            raise CalcError("a list cannot be used in arithmetic")
        return v


def calculate(expr) -> CalcResult:
    if not isinstance(expr, str):
        return CalcResult(False, error="expression must be a string")
    if len(expr) > MAX_CHARS:
        return CalcResult(False, error=f"expression longer than {MAX_CHARS} characters")
    if not expr.strip():
        return CalcResult(False, error="empty expression")
    try:
        toks = tokenize(expr)
        p = _Parser(toks)
        v = p.expr()
        if p.i != len(toks):
            raise CalcError(f"unexpected token {toks[p.i][1]!r}")
        v = p._num(v)
        v = p.node(v) if not p.values or p.values[-1] != v else v
        return CalcResult(True, float(v), None, list(p.values), " ".join(str(t[1]) for t in toks))
    except CalcError as e:
        return CalcResult(False, error=str(e))
    except RecursionError:
        return CalcResult(False, error="expression too deeply nested")


def fmt(v: float) -> str:
    """6 significant digits, no exponent for ordinary magnitudes."""
    if v == 0:
        return "0"
    if 1e-4 <= abs(v) < 1e12:
        s = f"{v:.6g}"
        if "e" in s:
            s = f"{v:.6f}".rstrip("0").rstrip(".")
        return s
    return f"{v:.6g}"
