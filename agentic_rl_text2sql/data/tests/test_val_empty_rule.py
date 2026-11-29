import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import prep_spider  # noqa: E402
from fixtures import build_fake_spider  # noqa: E402


def items(n_db=12, per=10):
    return [{"db_id": f"d{i:02d}", "_source": "train_spider"} for i in range(n_db) for _ in range(per + i)]


class TestValEmptyRule(unittest.TestCase):
    def test_high_empty_db_never_in_val(self):
        its = items()
        ef = {f"d{i:02d}": 0.0 for i in range(12)}
        ef["d05"], ef["d11"], ef["d03"] = 0.74, 0.31, 0.30  # 0.30 is NOT > 0.30 -> stays a candidate
        for seed in range(30):
            val, _, excl = prep_spider.split_by_db(its, 0.2, seed, empty_frac=ef, max_empty_frac=0.3)
            self.assertEqual(excl, ["d05", "d11"])
            self.assertFalse({"d05", "d11"} & set(val))
        # without the rule d05 is selectable for some seed
        chosen = set()
        for seed in range(30):
            chosen |= set(prep_spider.split_by_db(its, 0.2, seed)[0])
        self.assertIn("d05", chosen)

    def test_rule_is_deterministic(self):
        its = items()
        ef = {f"d{i:02d}": (0.5 if i == 7 else 0.0) for i in range(12)}
        a = prep_spider.split_by_db(its, 0.2, 20261126, empty_frac=ef, max_empty_frac=0.3)
        b = prep_spider.split_by_db(its, 0.2, 20261126, empty_frac=ef, max_empty_frac=0.3)
        self.assertEqual(a, b)

    def test_end_to_end_flag(self):
        with tempfile.TemporaryDirectory() as d:
            build_fake_spider(d)
            out = os.path.join(d, "out")
            # db0 has 1 empty-gold item among its questions -> any threshold below its share excludes it
            rep = prep_spider.main(["--spider-dir", d, "--out-dir", out, "--timeout", "0.5", "--max-rows", "100",
                                    "--val-frac", "0.5", "--val-max-empty-frac", "0.0", "--no-train-others"])
            sp = rep["steps"]["5_split"]
            self.assertIn("db0", sp["excluded_from_val_by_empty_frac"])
            self.assertNotIn("db0", sp["val_dbs"])
            self.assertTrue(all(v <= 0.0 for v in sp["val_db_empty_frac"].values()))
            val = [json.loads(x) for x in open(os.path.join(out, "val.jsonl"))]
            self.assertFalse(any(r["metadata"]["db_id"] == "db0" for r in val))
            train_dbs = {json.loads(x)["metadata"]["db_id"] for x in open(os.path.join(out, "train.jsonl"))}
            self.assertIn("db0", train_dbs)  # excluded db goes back to the training pool
            self.assertNotIn("legacy", train_dbs)  # --no-train-others
            self.assertEqual(rep["args"]["val_max_empty_frac"], 0.0)

    def test_default_is_0_3(self):
        with tempfile.TemporaryDirectory() as d:
            build_fake_spider(d)
            rep = prep_spider.main(["--spider-dir", d, "--out-dir", os.path.join(d, "o"), "--timeout", "0.5",
                                    "--max-rows", "100"])
            self.assertEqual(rep["args"]["val_max_empty_frac"], 0.3)


if __name__ == "__main__":
    unittest.main()
