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


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


class TestPrepSpider(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        build_fake_spider(cls.tmp.name)
        cls.out = os.path.join(cls.tmp.name, "out")
        cls.rep = prep_spider.main(["--spider-dir", cls.tmp.name, "--out-dir", cls.out,
                                    "--timeout", "0.5", "--max-rows", "100", "--val-frac", "0.2"])
        cls.train = read_jsonl(os.path.join(cls.out, "train.jsonl"))
        cls.val = read_jsonl(os.path.join(cls.out, "val.jsonl"))
        cls.dev = read_jsonl(os.path.join(cls.out, "dev.jsonl"))
        cls.dropped = read_jsonl(os.path.join(cls.out, "dropped.jsonl"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def reasons(self):
        return {d["question"]: d["reason"] for d in self.dropped}

    def test_drop_reasons(self):
        r = self.reasons()
        self.assertEqual(r["Broken query"], "gold_exec_error")
        self.assertEqual(r["Slow query"], "gold_timeout")
        self.assertEqual(r["Huge result"], "gold_result_too_large")
        self.assertEqual(r["Missing db"], "bad_database")
        dups = [d for d in self.dropped if d["reason"].startswith("duplicate")]
        self.assertEqual(sorted(d["reason"] for d in dups),
                         ["duplicate_question", "duplicate_question_conflicting_sql"])

    def test_counts_consistent(self):
        loaded = sum(self.rep["steps"]["1_loaded"][k] for k in ("train_spider", "train_others"))
        self.assertEqual(loaded, len(self.train) + len(self.val) + len(self.dropped))
        self.assertEqual(len(self.dev), 4)  # dev kept as-is, even the broken one

    def test_dev_annotated_not_dropped(self):
        bad = [r for r in self.dev if not r["metadata"]["gold_exec_ok"]]
        self.assertEqual(len(bad), 2)
        self.assertEqual(self.rep["steps"]["4_exec_dev"]["exec_error"], 2)

    def test_db_disjoint_split(self):
        tdb = {r["metadata"]["db_id"] for r in self.train}
        vdb = {r["metadata"]["db_id"] for r in self.val}
        self.assertTrue(vdb)
        self.assertFalse(tdb & vdb)
        self.assertNotIn("legacy", vdb)  # train_others never in val
        self.assertIn("legacy", tdb)
        ddb = {r["metadata"]["db_id"] for r in self.dev}
        self.assertFalse(ddb & (tdb | vdb))

    def test_split_deterministic(self):
        out2 = os.path.join(self.tmp.name, "out2")
        prep_spider.main(["--spider-dir", self.tmp.name, "--out-dir", out2,
                          "--timeout", "0.5", "--max-rows", "100", "--val-frac", "0.2"])
        v2 = read_jsonl(os.path.join(out2, "val.jsonl"))
        self.assertEqual([r["id"] for r in v2], [r["id"] for r in self.val])

    def test_record_fields(self):
        rec = next(r for r in self.train + self.val if r["prompt"] == "Names by age")
        m = rec["metadata"]
        self.assertTrue(m["has_order_by"])
        self.assertEqual(rec["label"], m["gold_sql"])
        self.assertTrue(os.path.isfile(m["db_path"]))
        self.assertIn("CREATE TABLE singer", m["schema_ddl"])
        self.assertEqual(m["gold_columns"], ["name"])
        self.assertTrue(m["gold_result_inline"])
        # stored gold result == fresh execution under the spec
        conn = sx.open_ro(m["db_path"])
        fresh = sx.execute(conn, m["gold_sql"]).rows
        self.assertTrue(sx.result_eq(m["gold_result"], fresh, True))
        self.assertEqual(sx.result_hash(fresh, True), m["gold_result_hash"])
        conn.close()

    def test_empty_flag_and_nonempty_file(self):
        rec = next(r for r in self.train + self.val if r["prompt"] == "Empty result")
        self.assertTrue(rec["metadata"]["gold_is_empty"])
        sp = rec["metadata"]["split"]
        ne = read_jsonl(os.path.join(self.out, f"{sp}_nonempty.jsonl"))
        self.assertNotIn(rec["id"], {r["id"] for r in ne})

    def test_sidecar_matches(self):
        side = {r["id"]: r for r in read_jsonl(os.path.join(self.out, "gold_results", "train.jsonl"))}
        for r in self.train:
            self.assertIn(r["id"], side)
            self.assertEqual(len(side[r["id"]]["rows"]), r["metadata"]["gold_row_count"])

    def test_report_written(self):
        self.assertTrue(os.path.isfile(os.path.join(self.out, "CLEAN_REPORT.md")))
        self.assertTrue(os.path.isfile(os.path.join(self.out, "tables.json")))
        self.assertEqual(self.rep["steps"]["2_train_dev_db_overlap"], [])


if __name__ == "__main__":
    unittest.main()
