import asyncio
import hashlib
import os
import time

import pytest

from sql_env import EnvConfig, SQLiteExecutor, format_result_for_model


def _hash(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@pytest.fixture()
def env():
    e = SQLiteExecutor(EnvConfig(timeout_s=0.5, score_max_rows=1000, view_max_rows=5, view_max_chars=400))
    yield e
    e.shutdown()


def test_select_and_format(env, toy_dbs):
    r = env.execute(toy_dbs["concert"], "SELECT name, age FROM singer WHERE country = 'France' ORDER BY age")
    assert r.ok and r.columns == ["name", "age"] and r.rows == [("Tribal", 25), ("Justin", 29), ("Joe", 52)]
    txt = format_result_for_model(r, env.cfg)
    assert txt.splitlines()[0] == "Columns: name | age"
    assert "Rows: 3 total" in txt and "Justin | 29" in txt


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO singer VALUES (99,'x','y',1)",
        "UPDATE singer SET age = 0",
        "DELETE FROM singer",
        "DROP TABLE singer",
        "CREATE TABLE z (a)",
        "ALTER TABLE singer ADD COLUMN q",
        "PRAGMA query_only=OFF",
        "PRAGMA writable_schema=ON",
        "ATTACH DATABASE ':memory:' AS m",
        "DETACH DATABASE main",
        "BEGIN",
        "VACUUM",
        "REINDEX",
        "CREATE TEMP TABLE tt AS SELECT 1",
        "WITH x AS (SELECT 1) INSERT INTO singer SELECT 100,'a','b',1 FROM x",
        "REPLACE INTO singer VALUES (1,'a','b',2)",
    ],
)
def test_writes_and_admin_statements_rejected(env, toy_dbs, sql):
    before = _hash(toy_dbs["concert"])
    r = env.execute(toy_dbs["concert"], sql, use_cache=False)
    assert not r.ok
    assert r.error.startswith("Error:")
    assert _hash(toy_dbs["concert"]) == before


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE singer",
        "SELECT * FROM singer; DELETE FROM singer;",
    ],
)
def test_multi_statement_rejected(env, toy_dbs, sql):
    before = _hash(toy_dbs["concert"])
    r = env.execute(toy_dbs["concert"], sql, use_cache=False)
    assert not r.ok and r.error_type == "multi_statement"
    assert _hash(toy_dbs["concert"]) == before


def test_single_statement_with_trailing_semicolon_ok(env, toy_dbs):
    assert env.execute(toy_dbs["concert"], "SELECT count(*) FROM singer;").rows == [(6,)]


def test_timeout_interrupts_runaway_query(env, toy_dbs):
    t0 = time.monotonic()
    r = env.execute(
        toy_dbs["concert"],
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c",
        use_cache=False,
    )
    dt = time.monotonic() - t0
    assert not r.ok and r.error_type == "timeout" and "timed out" in r.error
    assert dt < 2.0


def test_timeout_on_cartesian_product(env, toy_dbs):
    r = env.execute(toy_dbs["big"], "SELECT count(*) FROM t a, t b, t c", use_cache=False)
    assert not r.ok and r.error_type == "timeout"


def test_huge_result_row_cap_and_view_caps(env, toy_dbs):
    r = env.execute(toy_dbs["big"], "SELECT * FROM t", use_cache=False)
    assert r.ok and r.truncated and r.n_rows == 1000
    txt = format_result_for_model(r, env.cfg)
    assert len(txt) <= env.cfg.view_max_chars + 60
    assert "Rows: 1000+ total, showing first 5" in txt


def test_char_cap_in_view(toy_dbs):
    e = SQLiteExecutor(EnvConfig(view_max_rows=50, view_max_chars=300, view_max_cell_chars=1000))
    r = e.execute(toy_dbs["big"], "SELECT v, v, v FROM t WHERE length(v) = 49 LIMIT 40")
    txt = format_result_for_model(r, e.cfg)
    assert len(txt) <= 300 and "character limit" in txt


def test_score_char_cap(toy_dbs):
    e = SQLiteExecutor(EnvConfig(score_max_rows=10**6, score_max_chars=10_000))
    r = e.execute(toy_dbs["big"], "SELECT v FROM t")
    assert r.ok and r.truncated and r.n_rows < 20000


def test_error_message_verbatim_and_truncated(toy_dbs):
    e = SQLiteExecutor(EnvConfig(error_max_chars=40))
    r = e.execute(toy_dbs["concert"], "SELECT nosuchcolumn FROM singer")
    assert not r.ok and r.error.startswith("Error: no such column: nosuchcolumn")
    r = e.execute(toy_dbs["concert"], "SELECT * FROM " + "x" * 300)
    assert r.error.endswith("...[truncated]") and len(r.error) <= 40 + len(" ...[truncated]")


def test_empty_and_too_long_sql(env, toy_dbs):
    assert env.execute(toy_dbs["concert"], "   ").error_type == "empty"
    assert env.execute(toy_dbs["concert"], "SELECT 1 " + " " * 9000).error_type == "too_long"


def test_missing_db(env, tmp_path):
    r = env.execute(str(tmp_path / "nope.sqlite"), "SELECT 1")
    assert not r.ok and "not found" in r.error


def test_readonly_open_does_not_create_files(env, toy_root):
    p = os.path.join(toy_root, "concert", "concert.sqlite")
    before = set(os.listdir(os.path.dirname(p)))
    env.execute(p, "SELECT * FROM singer", use_cache=False)
    assert set(os.listdir(os.path.dirname(p))) == before  # no -journal / -wal created


def test_schema(env, toy_dbs):
    s = env.get_schema(toy_dbs["concert"])
    assert "CREATE TABLE singer" in s and "CREATE TABLE concert" in s


def test_concurrency_asyncio_many_queries(toy_dbs):
    e = SQLiteExecutor(EnvConfig(timeout_s=0.3, max_workers=16))

    async def main():
        qs = []
        for i in range(300):
            if i % 50 == 0:
                qs.append(("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT max(x) FROM c", "timeout"))
            elif i % 7 == 0:
                qs.append((f"SELECT count(*) FROM t WHERE id < {i}", i))
            else:
                qs.append((f"SELECT {i}", i))
        t0 = time.monotonic()
        res = await asyncio.gather(*[e.execute_async(toy_dbs["big"], q, use_cache=False) for q, _ in qs])
        return qs, res, time.monotonic() - t0

    qs, res, dt = asyncio.run(main())
    for (q, exp), r in zip(qs, res):
        if exp == "timeout":
            assert r.error_type == "timeout"
        else:
            assert r.ok and r.rows == [(exp,)], (q, r)
    # 6 timeouts of 0.3s run in parallel, not serially behind the fast queries
    assert dt < 6 * 0.3 + 1.5
    e.shutdown()


def test_cache_hit(env, toy_dbs):
    env.cache.clear()
    env.execute(toy_dbs["concert"], "SELECT 7")
    h = env.cache.hits
    env.execute(toy_dbs["concert"], "SELECT 7")
    assert env.cache.hits == h + 1


def test_leading_comments_and_parens_allowed(env, toy_dbs):
    assert env.execute(toy_dbs["concert"], "-- count\n/* all */ SELECT count(*) FROM singer").rows == [(6,)]
    env.execute(toy_dbs["concert"], "(SELECT 1)")  # sqlite rejects bare parens; must not crash
    assert env.execute(toy_dbs["concert"], "VALUES (1), (2)").rows == [(1,), (2,)]
    r = env.execute(toy_dbs["concert"], "EXPLAIN SELECT 1")
    assert not r.ok and r.error_type == "not_select"
