import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spider_exec as sx  # noqa: E402
from fixtures import make_db  # noqa: E402


class TestExecute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = os.path.join(cls.tmp.name, "d", "d.sqlite")
        make_db(cls.db, [("CREATE TABLE t (a INTEGER, b TEXT, c REAL)", "t",
                          [(1, "x", 0.5), (2, "y", None), (3, "z", 1.0)])])
        con = sqlite3.connect(cls.db)
        con.execute("CREATE TABLE bin (v BLOB)")
        con.execute("INSERT INTO bin VALUES (?)", (b"\xff\xfe",))
        con.execute("INSERT INTO t VALUES (4, CAST(X'61FF62' AS TEXT), 2.0)")  # invalid utf-8 text
        con.commit()
        con.close()
        cls.conn = sx.open_ro(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls.tmp.cleanup()

    def test_select(self):
        r = sx.execute(self.conn, "SELECT a, b FROM t WHERE a <= 2 ORDER BY a")
        self.assertTrue(r.ok)
        self.assertEqual(r.rows, [(1, "x"), (2, "y")])
        self.assertEqual(r.columns, ["a", "b"])

    def test_invalid_utf8_decoded_with_ignore(self):
        r = sx.execute(self.conn, "SELECT b FROM t WHERE a = 4")
        self.assertEqual(r.rows, [("ab",)])

    def test_writes_rejected_and_db_unchanged(self):
        for q in ["DELETE FROM t", "UPDATE t SET a = 0", "INSERT INTO t VALUES (9,'q',1)",
                  "DROP TABLE t", "CREATE TABLE z (x)", "PRAGMA query_only=OFF",
                  f"ATTACH DATABASE '{self.tmp.name}/evil.sqlite' AS e", "CREATE TEMP TABLE tt (x)"]:
            r = sx.execute(self.conn, q)
            self.assertFalse(r.ok, q)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "evil.sqlite")))
        self.assertEqual(sx.execute(self.conn, "SELECT count(*) FROM t").rows, [(4,)])

    def test_multiple_statements_rejected(self):
        self.assertFalse(sx.execute(self.conn, "SELECT 1; SELECT 2").ok)

    def test_error_message(self):
        r = sx.execute(self.conn, "SELECT nope FROM t")
        self.assertFalse(r.ok)
        self.assertIn("no such column", r.error)

    def test_timeout(self):
        q = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"
        r = sx.execute(self.conn, q, timeout_s=0.3)
        self.assertFalse(r.ok)
        self.assertTrue(r.timed_out)
        self.assertLess(r.elapsed_s, 3)
        # connection still usable afterwards
        self.assertTrue(sx.execute(self.conn, "SELECT 1").ok)

    def test_recursive_cte_allowed(self):
        r = sx.execute(self.conn, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<5) "
                                  "SELECT sum(x) FROM c")
        self.assertEqual(r.rows, [(15,)])

    def test_row_cap(self):
        r = sx.execute(self.conn, "SELECT * FROM t a, t b", max_rows=5)
        self.assertTrue(r.ok and r.truncated)
        self.assertEqual(len(r.rows), 5)

    def test_schema_and_pragmas(self):
        ddl = sx.get_schema_ddl(self.conn)
        self.assertIn("CREATE TABLE t", ddl)
        self.assertIn("CREATE TABLE bin", ddl)
        self.assertTrue(sx.execute(self.conn, "PRAGMA table_info(t)").ok)
        self.assertEqual(sx.execute(self.conn, "PRAGMA quick_check").rows, [("ok",)])

    def test_blob(self):
        r = sx.execute(self.conn, "SELECT v FROM bin")
        self.assertEqual(sx.norm_rows(r.rows), [("__0xfffe__",)])

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            sx.open_ro(os.path.join(self.tmp.name, "nope.sqlite"))


class TestCompare(unittest.TestCase):
    def eq(self, g, p, om=False, mode="canonical"):
        return sx.result_eq(g, p, om, mode)

    def test_bag_semantics(self):
        self.assertTrue(self.eq([(1,), (2,)], [(2,), (1,)]))
        self.assertFalse(self.eq([(1,), (1,), (2,)], [(1,), (2,), (2,)]))   # multiplicity matters
        self.assertFalse(self.eq([(1,), (1,)], [(1,)]))                     # DISTINCT vs not

    def test_order_matters(self):
        self.assertFalse(self.eq([(1,), (2,)], [(2,), (1,)], om=True))
        self.assertTrue(self.eq([(1,), (2,)], [(1,), (2,)], om=True))

    def test_column_permutation(self):
        self.assertTrue(self.eq([(1, "a"), (2, "b")], [("a", 1), ("b", 2)]))
        self.assertTrue(self.eq([(1, "a"), (2, "b")], [("b", 2), ("a", 1)]))
        self.assertFalse(self.eq([(1, "a"), (2, "b")], [("a", 2), ("b", 1)]))
        # 4 columns (test-suite would sample rows to prune; we prune deterministically)
        g = [(1, 2, 3, 4), (5, 6, 7, 8)]
        self.assertTrue(self.eq(g, [(4, 3, 2, 1), (8, 7, 6, 5)]))
        self.assertTrue(self.eq(g, [(4, 3, 2, 1), (8, 7, 6, 5)], mode="strict"))
        self.assertFalse(self.eq(g, [(4, 3, 2, 1), (8, 7, 5, 6)]))

    def test_duplicate_columns(self):
        self.assertTrue(self.eq([(1, 1), (2, 2)], [(1, 1), (2, 2)]))
        self.assertFalse(self.eq([(1, 1)], [(1, 2)]))

    def test_column_count(self):
        self.assertFalse(self.eq([(1, 2)], [(1,)]))
        self.assertFalse(self.eq([(1,)], [(1, 1)]))

    def test_empty(self):
        self.assertTrue(self.eq([], []))
        self.assertFalse(self.eq([], [(None,)]))
        self.assertFalse(self.eq([(None,)], []))

    def test_null(self):
        self.assertTrue(self.eq([(None,)], [(None,)]))
        self.assertFalse(self.eq([(None,)], [(0,)]))
        self.assertFalse(self.eq([(None,)], [("",)]))
        self.assertFalse(self.eq([("None",)], [(None,)]))

    def test_numeric_normalisation(self):
        self.assertTrue(self.eq([(3,)], [(3.0,)]))
        self.assertTrue(self.eq([(3,)], [(3.0,)], mode="strict"))  # python 3 == 3.0, as test-suite
        self.assertTrue(self.eq([(0.1 + 0.2,)], [(0.3,)]))
        self.assertFalse(self.eq([(0.1 + 0.2,)], [(0.3,)], mode="strict"))
        self.assertTrue(self.eq([(2 / 3,)], [(0.6666666666666666,)]))
        self.assertFalse(self.eq([(0.667,)], [(2 / 3,)]))
        self.assertFalse(self.eq([("3",)], [(3,)]))                 # text vs number differ
        self.assertTrue(self.eq([(float("nan"),)], [(float("nan"),)]))

    def test_strings_exact(self):
        self.assertFalse(self.eq([("Abc",)], [("abc",)]))
        self.assertFalse(self.eq([("abc ",)], [("abc",)]))

    def test_order_by_detection(self):
        self.assertTrue(sx.gold_order_matters("select a from t ORDER BY a"))
        self.assertTrue(sx.gold_order_matters("select a from t order\n  by a"))
        self.assertFalse(sx.gold_order_matters("select a from t order\n  by a", "strict"))
        self.assertFalse(sx.gold_order_matters("select border, bye from t"))

    def test_hash(self):
        self.assertEqual(sx.result_hash([(1,), (2,)], False), sx.result_hash([(2,), (1.0,)], False))
        self.assertNotEqual(sx.result_hash([(1,), (2,)], True), sx.result_hash([(2,), (1,)], True))
        self.assertNotEqual(sx.result_hash([(1,)], True), sx.result_hash([(1,)], False))
        self.assertNotEqual(sx.result_hash([(None,)], False), sx.result_hash([("None",)], False))

    def test_norm_idempotent(self):
        rows = [(1, 2.5, None, "x", b"\x00", 1e20, 0.1 + 0.2)]
        once = sx.norm_rows(rows)
        self.assertEqual(once, sx.norm_rows(once))


if __name__ == "__main__":
    unittest.main()
