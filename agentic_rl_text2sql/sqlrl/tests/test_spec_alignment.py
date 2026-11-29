"""Our result comparison vs. the data agent's reference implementation (SPIDER_EVAL_SPEC v1)."""

import os
import random
import sys

import pytest

DATA_DIR = os.environ.get("SQLRL_SPEC_DIR", "/home/claude/arl/work/data")
if os.path.isfile(os.path.join(DATA_DIR, "spider_exec.py")) and DATA_DIR not in sys.path:
    sys.path.append(DATA_DIR)
spider_exec = pytest.importorskip("spider_exec")

import result_match  # noqa: E402
from sql_env import ExecResult  # noqa: E402

VALUES = [0, 1, 2, 1.0, 2.0, 0.1 + 0.2, 0.3, 2 / 3, 0.667, None, "a", "A", "1", b"\x01", float("nan"), True]


def _rand_rows(rng, ncol, nrow):
    return [tuple(rng.choice(VALUES) for _ in range(ncol)) for _ in range(nrow)]


def test_results_equal_matches_spider_exec_canonical():
    rng = random.Random(0)
    n_eq = 0
    for _ in range(4000):
        ncol = rng.randint(1, 3)
        g = _rand_rows(rng, ncol, rng.randint(0, 4))
        mode = rng.random()
        if mode < 0.4 and g:  # permuted / reordered copy -> often equal
            perm = list(range(ncol))
            rng.shuffle(perm)
            p = [tuple(r[k] for k in perm) for r in g]
            if rng.random() < 0.5:
                rng.shuffle(p)
        else:
            p = _rand_rows(rng, rng.choice([ncol, rng.randint(1, 3)]), rng.randint(0, 4))
        om = rng.random() < 0.3
        ref = spider_exec.result_eq(g, p, om, mode="canonical")
        mine = result_match.results_equal(ExecResult(True, rows=p), ExecResult(True, rows=g), om)
        assert ref == mine, (g, p, om)
        n_eq += ref
    assert n_eq > 500  # the random cases exercise both outcomes


def test_norm_cell_identical():
    for v in VALUES + [3.0, -0.0, 1e300, float("inf"), float("-inf"), 2**60 * 1.0, 123456789.123456789]:
        a, b = spider_exec.norm_cell(v), result_match.norm_cell(v)
        assert (a == b) or (a != a and b != b), v


def test_order_by_rule():
    for s in ["SELECT a FROM t ORDER BY a", "select a from t order\n  by a", "SELECT border by FROM t", "SELECT a FROM t"]:
        assert result_match.order_matters_for(s) == spider_exec.gold_order_matters(s, "canonical")


def test_spec_adapter(toy_dbs):
    import spec_adapter

    g = ExecResult(True, rows=[(1, "a"), (2, "b")])
    assert spec_adapter.results_equal(ExecResult(True, rows=[("b", 2), ("a", 1.0)]), g, False)
    assert not spec_adapter.results_equal(ExecResult(True, rows=[(1, "a")], truncated=True), g, False)
