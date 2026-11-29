import pytest

from result_match import order_matters_for, partial_match, results_equal
from sql_env import ExecResult


def R(rows, cols=None, ok=True, truncated=False):
    rows = [tuple(r) for r in rows]
    cols = cols or [f"c{i}" for i in range(len(rows[0]) if rows else 1)]
    return ExecResult(ok=ok, columns=cols, rows=rows, truncated=truncated)


GOLD = R([("Joe", 52), ("Justin", 29), ("Tribal", 25)], ["name", "age"])


def test_column_permutation_equal():
    pred = R([(25, "Tribal"), (52, "Joe"), (29, "Justin")], ["age", "name"])
    assert results_equal(pred, GOLD, order_matters=False)
    assert partial_match(pred, GOLD) == 1.0


def test_order_matters_only_with_order_by():
    pred = R([("Tribal", 25), ("Justin", 29), ("Joe", 52)])
    assert results_equal(pred, GOLD, order_matters=False)
    assert not results_equal(pred, GOLD, order_matters=True)
    assert partial_match(pred, GOLD) == 1.0  # Phi ignores order
    assert order_matters_for("SELECT a FROM t ORDER  BY a")
    assert not order_matters_for("SELECT a FROM t")


def test_missing_column():
    pred = R([("Joe",), ("Justin",), ("Tribal",)])
    assert not results_equal(pred, GOLD, False)
    assert partial_match(pred, GOLD) == pytest.approx(2 / 3)  # col_F1 = 2*1/(2+1), row_F1 = 1


def test_extra_rows():
    pred = R([("Joe", 52), ("Timbaland", 32), ("Justin", 29), ("Rose", 41), ("John", 43), ("Tribal", 25)])
    assert partial_match(pred, GOLD) == pytest.approx(2 / 3)  # col_F1 = 1, row P=1/2 R=1


def test_select_star_superset_columns():
    pred = R([(1, "Joe", "France", 52), (3, "Justin", "France", 29), (6, "Tribal", "France", 25)])
    assert partial_match(pred, GOLD) == pytest.approx(2 / 3)  # col_F1 = 2*2/(2+4), row_F1 = 1


def test_multiset_duplicates():
    g = R([(1,), (1,), (2,)])
    p = R([(1,), (2,)])
    assert not results_equal(p, g, False)
    assert partial_match(p, g) == pytest.approx(0.8)  # P=1, R=2/3


def test_disjoint_values():
    assert partial_match(R([("Nobody", 1)]), GOLD) == 0.0


def test_empty_cases():
    e2 = ExecResult(ok=True, columns=["a", "b"], rows=[])
    e1 = ExecResult(ok=True, columns=["x"], rows=[])
    assert results_equal(e1, e2, False) and partial_match(e1, e2) == 1.0  # both empty: equal (Spider rule)
    assert partial_match(e1, GOLD) == 0.0 and not results_equal(e1, GOLD, False)
    assert partial_match(GOLD, e2) == 0.0 and not results_equal(GOLD, e2, False)


def test_errors_and_truncation():
    assert partial_match(ExecResult(ok=False, error="Error: x"), GOLD) == 0.0
    big = R(GOLD.rows, truncated=True)
    assert not results_equal(big, GOLD, False) and partial_match(big, GOLD) == 0.0


def test_int_float_equality():
    assert results_equal(R([(1.0,), (2,)]), R([(1,), (2.0,)]), False)


def test_same_values_in_two_columns():
    g = R([(1, 1), (2, 3)])
    assert results_equal(R([(1, 1), (3, 2)]), g, False)
    assert not results_equal(R([(1, 1), (2, 2)]), g, False)


def test_phi_bounds_random():
    import random

    rng = random.Random(0)
    for _ in range(300):
        m, n = rng.randint(1, 3), rng.randint(1, 4)
        g = R([tuple(rng.randint(0, 3) for _ in range(m)) for _ in range(rng.randint(1, 6))])
        p = R([tuple(rng.randint(0, 3) for _ in range(n)) for _ in range(rng.randint(1, 6))])
        phi = partial_match(p, g)
        assert 0.0 <= phi <= 1.0
        assert (phi == 1.0) == results_equal(p, g, False)
