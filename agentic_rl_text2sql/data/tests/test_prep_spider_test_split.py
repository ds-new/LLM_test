import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import prep_spider  # noqa: E402
import spider_exec as sx  # noqa: E402
from fixtures import build_fake_spider  # noqa: E402

ARGS = ["--timeout", "0.5", "--max-rows", "100", "--val-frac", "0.2"]


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


class TestTestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.spider = build_fake_spider(cls.tmp.name, with_test=True)
        cls.out = os.path.join(cls.tmp.name, "out")
        # point --spider-dir directly at the spider root (like .../omnisql/data/spider)
        cls.rep = prep_spider.main(["--spider-dir", cls.spider, "--out-dir", cls.out] + ARGS)
        cls.test = read_jsonl(os.path.join(cls.out, "test.jsonl"))
        cls.dev = read_jsonl(os.path.join(cls.out, "dev.jsonl"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_kept_as_is_and_annotated(self):
        # 6 test items, 1 has a missing db -> 5 records; dup and exec-error kept (no drops)
        self.assertEqual(self.rep["steps"]["1_loaded"]["test"], 6)
        self.assertEqual(len(self.test), 5)
        self.assertEqual(self.rep["steps"]["4_exec_test"]["db_missing"], 1)
        self.assertEqual(self.rep["steps"]["4_exec_test"]["exec_error"], 1)
        self.assertEqual(sum(1 for r in self.test if r["prompt"] == "count u"), 2)
        bad = [r for r in self.test if r["prompt"] == "bad"][0]["metadata"]
        self.assertFalse(bad["gold_exec_ok"])
        self.assertIsNone(bad["gold_is_empty"])
        dropped = read_jsonl(os.path.join(self.out, "dropped.jsonl"))
        self.assertFalse(any(d["id"].startswith("test-") for d in dropped))

    def test_uses_test_database(self):
        r = [r for r in self.test if r["metadata"]["db_id"] == "dev0"][0]["metadata"]
        self.assertIn(os.sep + "test_database" + os.sep, r["db_path"])
        self.assertEqual(r["db_relpath"], os.path.join("test_database", "dev0", "dev0.sqlite"))
        self.assertEqual(r["gold_result"], [[7]])  # content of the test copy, not database/dev0
        d = [x for x in self.dev if x["metadata"]["db_id"] == "dev0" and x["prompt"] == "all a"][0]["metadata"]
        self.assertEqual(d["gold_result"], [[1], [2]])
        self.assertNotIn("test_database", d["db_path"])

    def test_same_format_as_dev(self):
        self.assertEqual(set(self.test[0]), set(self.dev[0]))
        self.assertEqual(set(self.test[0]["metadata"]), set(self.dev[0]["metadata"]))
        self.assertTrue(all(r["metadata"]["split"] == "test" and r["id"].startswith("test-") for r in self.test))

    def test_nonempty_and_sidecars(self):
        ne = read_jsonl(os.path.join(self.out, "test_nonempty.jsonl"))
        self.assertEqual(sorted(r["prompt"] for r in ne), ["all a", "count u", "count u"])  # no empty, no failed
        self.assertTrue(os.path.isfile(os.path.join(self.out, "dev_nonempty.jsonl")))
        side = read_jsonl(os.path.join(self.out, "gold_results", "test.jsonl"))
        self.assertEqual(len(side), 5)
        for f in ("test_tables.json", "test_databases.json"):
            self.assertTrue(os.path.isfile(os.path.join(self.out, f)), f)
        self.assertEqual(self.rep["final"]["test"]["n"], 5)
        self.assertEqual(self.rep["steps"]["2_test_db_overlap"]["with_dev"], ["dev0"])

    def test_gold_reexec_matches(self):
        for r in self.test:
            m = r["metadata"]
            if not m["gold_exec_ok"]:
                continue
            c = sx.open_ro(m["db_path"])
            rows = sx.execute(c, m["gold_sql"]).rows
            c.close()
            self.assertEqual(sx.result_hash(rows, m["has_order_by"]), m["gold_result_hash"])

    def test_eval_sql_resolves_db(self):
        cfg = os.path.join(HERE, "..", "..", "sqlrl", "sqlrl_config.py")
        if not os.path.isfile(cfg):
            self.skipTest("arl_fw sqlrl_config.py not present")
        sys.path.insert(0, os.path.dirname(cfg))
        from sqlrl_config import resolve_db_path
        for r in self.test:
            self.assertEqual(resolve_db_path(r["metadata"], None), r["metadata"]["db_path"])
        # also works with --db-root <spider>/test_database and no absolute path
        md = dict(self.test[0]["metadata"])
        md.pop("db_path")
        self.assertTrue(resolve_db_path(md, os.path.join(self.spider, "test_database")).endswith("dev0.sqlite"))

    def test_no_test_flag_and_absent_test(self):
        out2 = os.path.join(self.tmp.name, "out_notest")
        rep = prep_spider.main(["--spider-dir", self.spider, "--out-dir", out2, "--no-test"] + ARGS)
        self.assertNotIn("test", rep["final"])
        self.assertFalse(os.path.exists(os.path.join(out2, "test.jsonl")))
        # dev/train outputs identical to the run with test
        strip = lambda rs: [{**r, "metadata": {k: v for k, v in r["metadata"].items() if k != "gold_exec_ms"}} for r in rs]  # noqa: E731
        for sp in ("train", "val", "dev"):
            self.assertEqual(strip(read_jsonl(os.path.join(out2, f"{sp}.jsonl"))),
                             strip(read_jsonl(os.path.join(self.out, f"{sp}.jsonl"))), sp)


if __name__ == "__main__":
    unittest.main()
