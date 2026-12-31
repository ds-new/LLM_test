r"""Result-set comparison: exact equality (execution accuracy) and partial overlap (Phi).

Both functions take objects with ``.ok``, ``.columns``, ``.rows`` (list of tuples) and ``.truncated``
(``sql_env.ExecResult``). They are the single point of contact with the data agent's
``SPIDER_EVAL_SPEC.md``: rewards.py loads them through ``sqlrl_results_equal_path`` /
``sqlrl_partial_match_path`` (``module.function``) so a spec-conformant replacement can be dropped in
without touching anything else.

results_equal  -- SPIDER_EVAL_SPEC v1 (arl_data, /home/claude/arl/work/data/SPIDER_EVAL_SPEC.md),
  "canonical" mode, which is the mode the spec prescribes for RL rewards:
  * both results empty -> equal (regardless of columns);
  * different row counts or column counts -> not equal;
  * columns may be permuted; rows compared as a multiset unless the gold SQL matches
    ``\border\s+by\b`` (spec section 2.5, canonical), in which case row order must match exactly;
  * cells canonicalised first (spec section 2.6): int-valued floats -> int, other floats -> 10
    significant digits, bool -> int, NaN/Inf/BLOB -> marker strings; strings untouched.
  * a prediction whose result was truncated at the row cap is never equal (spec section 1).
  Cross-checked against the data agent's spider_exec.result_eq in tests/test_spec_alignment.py.

partial_match (Phi in [0, 1]) -- "column-matched row-multiset F1":
  1. pred not executable, or pred truncated at the scoring cap            -> 0
  2. both empty -> 1;  exactly one of them empty                          -> 0
  3. if results_equal(pred, gold, order_matters=False)                     -> 1
  4. column alignment: sim(j, k) = multiset-F1 between the values of gold column j and pred column k;
     choose the one-to-one assignment maximising total sim (exact DP for <= 12 pred columns,
     greedy otherwise); keep pairs with sim > 0.  c = #kept pairs; if c == 0 -> 0.
     col_F1 = 2c / (m + n)  (m gold columns, n pred columns)
  5. project gold rows onto the matched gold columns and pred rows onto their partners (same order);
     row_F1 = multiset F1 between the two lists of projected tuples
  6. Phi = col_F1 * row_F1       (ORDER BY is ignored for Phi)
  Phi == 1 iff the results are equal up to column permutation and row order.
"""

from __future__ import annotations

import math
import re
from collections import Counter

FLOAT_SIG = 10  # spec v1
CANONICAL = True  # False -> raw Python values (spec "strict" mode / test-suite)
_ORDER_BY_RE = re.compile(r"\border\s+by\b", re.IGNORECASE)


def norm_cell(v):
    """SPIDER_EVAL_SPEC v1 section 2.6 (canonical)."""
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
        if v == int(v) and abs(v) < 2**53:
            return int(v)
        r = float(f"{v:.{FLOAT_SIG}g}")
        return int(r) if r == int(r) and abs(r) < 2**53 else r
    if isinstance(v, (bytes, bytearray, memoryview)):
        return "__0x" + bytes(v).hex() + "__"
    return str(v)


def _rows(res) -> list[tuple]:
    if not CANONICAL:
        return [tuple(r) for r in res.rows]
    return [tuple(norm_cell(v) for v in r) for r in res.rows]


def order_matters_for(gold_sql: str | None) -> bool:
    return bool(gold_sql) and bool(_ORDER_BY_RE.search(gold_sql))


def _multiset_f1(a: Counter, b: Counter) -> float:
    na, nb = sum(a.values()), sum(b.values())
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    inter = sum((a & b).values())
    if inter == 0:
        return 0.0
    p, r = inter / na, inter / nb
    return 2 * p * r / (p + r)


def _candidate_perms(gold_rows, pred_rows, ncol, max_perms=20000):
    """Column permutations perm with pred column perm[j] playing gold column j, pruned by value sets."""
    gold_sets = [{r[j] for r in gold_rows} for j in range(ncol)]
    pred_sets = [{r[k] for r in pred_rows} for k in range(ncol)]
    cands = [[k for k in range(ncol) if pred_sets[k] == gold_sets[j]] for j in range(ncol)]
    out = []

    def rec(j, used, cur):
        if len(out) >= max_perms:
            return
        if j == ncol:
            out.append(tuple(cur))
            return
        for k in cands[j]:
            if k not in used:
                used.add(k)
                cur.append(k)
                rec(j + 1, used, cur)
                cur.pop()
                used.discard(k)

    rec(0, set(), [])
    return out


def results_equal(pred, gold, order_matters: bool) -> bool:
    if not getattr(pred, "ok", False) or not getattr(gold, "ok", False):
        return False
    if getattr(pred, "truncated", False):
        return False
    g, p = _rows(gold), _rows(pred)
    if len(g) == 0 and len(p) == 0:
        return True
    if len(g) != len(p):
        return False
    ncol = len(g[0])
    if len(p[0]) != ncol:
        return False
    # quick rejection on per-row value multisets (column-order invariant)
    if order_matters:
        if any(Counter(a) != Counter(b) for a, b in zip(g, p)):
            return False
    elif Counter(tuple(sorted(Counter(r).items(), key=repr)) for r in g) != Counter(
        tuple(sorted(Counter(r).items(), key=repr)) for r in p
    ):
        return False
    gc = None if order_matters else Counter(g)
    for perm in _candidate_perms(g, p, ncol):
        pp = [tuple(r[k] for k in perm) for r in p] if ncol > 1 else p
        if order_matters:
            if pp == g:
                return True
        elif Counter(pp) == gc:
            return True
    return False


def _assign(sim: list[list[float]]) -> list[tuple[int, int]]:
    """Max-weight one-to-one assignment gold j -> pred k. Exact bitmask DP when n <= 12."""
    m = len(sim)
    n = len(sim[0]) if m else 0
    if m == 0 or n == 0:
        return []
    if n <= 12:
        # dp over gold columns; state = mask of used pred columns
        best = {0: (0.0, ())}
        for j in range(m):
            nxt = {}
            for mask, (score, pairs) in best.items():
                # option: leave gold column j unmatched
                if mask not in nxt or nxt[mask][0] < score:
                    nxt[mask] = (score, pairs)
                for k in range(n):
                    if mask >> k & 1 or sim[j][k] <= 0:
                        continue
                    nm = mask | (1 << k)
                    s = score + sim[j][k]
                    if nm not in nxt or nxt[nm][0] < s:
                        nxt[nm] = (s, pairs + ((j, k),))
            best = nxt
        return list(max(best.values(), key=lambda x: x[0])[1])
    pairs, used_j, used_k = [], set(), set()
    for s, j, k in sorted(((sim[j][k], j, k) for j in range(m) for k in range(n)), reverse=True):
        if s <= 0:
            break
        if j in used_j or k in used_k:
            continue
        pairs.append((j, k))
        used_j.add(j)
        used_k.add(k)
    return pairs


def partial_match(pred, gold) -> float:
    if not getattr(pred, "ok", False) or not getattr(gold, "ok", False):
        return 0.0
    if getattr(pred, "truncated", False):
        return 0.0
    g, p = _rows(gold), _rows(pred)
    if len(g) == 0 and len(p) == 0:
        return 1.0
    if len(g) == 0 or len(p) == 0:
        return 0.0
    if results_equal(pred, gold, order_matters=False):
        return 1.0
    m, n = len(g[0]), len(p[0])
    if m == 0 or n == 0:
        return 0.0
    gcols = [Counter(r[j] for r in g) for j in range(m)]
    pcols = [Counter(r[k] for r in p) for k in range(n)]
    sim = [[_multiset_f1(gcols[j], pcols[k]) for k in range(n)] for j in range(m)]
    pairs = sorted(_assign(sim))
    pairs = [(j, k) for j, k in pairs if sim[j][k] > 0]
    c = len(pairs)
    if c == 0:
        return 0.0
    col_f1 = 2 * c / (m + n)
    gproj = Counter(tuple(r[j] for j, _ in pairs) for r in g)
    pproj = Counter(tuple(r[k] for _, k in pairs) for r in p)
    return float(col_f1 * _multiset_f1(gproj, pproj))


__all__ = ["results_equal", "partial_match", "order_matters_for", "norm_cell"]
