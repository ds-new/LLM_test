import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("ARL_ROOT", tempfile.mkdtemp(prefix="arl_root_"))
import download  # noqa: E402
import prep_retool as pr  # noqa: E402

PREFIX, SUFFIX = pr.FALLBACK_PREFIX, pr.FALLBACK_SUFFIX


def wjsonl(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def rjsonl(p):
    with open(p) as f:
        return [json.loads(x) for x in f]


class TestPrepRetool(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_openr1_format_and_template(self):
        P = "<<P>>"
        rows = [{"prompt": f"Problem {i}", "solution": str(i),
                 "source_prompt": [{"role": "user", "content": P + f"Problem {i}" + "<<S>>"}],
                 "reward_model": {"ground_truth": str(i), "style": "x"}} for i in range(5)]
        wjsonl(os.path.join(self.d, "src", "all", "train.jsonl"), rows)
        wjsonl(os.path.join(self.d, "src", "en", "train.jsonl"), rows[:3])  # subset -> ignored
        rep = pr.convert_dapo(os.path.join(self.d, "src"), os.path.join(self.d, "o", "dapo.jsonl"))
        self.assertEqual(rep["kind"], "open-r1")
        self.assertEqual(rep["rows_out"], 5)
        self.assertEqual(rep["derived_template"], (P, "<<S>>"))
        out = rjsonl(os.path.join(self.d, "o", "dapo.jsonl"))
        self.assertEqual(out[0], {"prompt": [{"role": "user", "content": P + "Problem 0<<S>>"}], "label": "0"})
        # AIME with the derived template
        wjsonl(os.path.join(self.d, "aime", "a.jsonl"),
               [{"id": 1, "problem": " Find x. ", "answer": "033"}, {"Problem": "Find y.", "Answer": 7}])
        rep2 = pr.convert_aime(os.path.join(self.d, "aime"), os.path.join(self.d, "o", "aime.jsonl"),
                               rep["derived_template"])
        a = rjsonl(os.path.join(self.d, "o", "aime.jsonl"))
        self.assertEqual(rep2["rows_out"], 2)
        self.assertEqual(a[0], {"prompt": [{"role": "user", "content": P + "Find x.<<S>>"}], "label": "33"})
        self.assertEqual(a[1]["label"], "7")

    def test_bytedtsinghua_dedup(self):
        rows = [{"data_source": "math_dapo", "prompt": [{"role": "user", "content": f"q{i % 3}"}],
                 "ability": "MATH", "reward_model": {"ground_truth": f"{i % 3}"}, "extra_info": {}}
                for i in range(9)]
        wjsonl(os.path.join(self.d, "b.jsonl"), rows)
        rep = pr.convert_dapo(os.path.join(self.d, "b.jsonl"), os.path.join(self.d, "o.jsonl"))
        self.assertEqual((rep["kind"], rep["rows_out"], rep["dups_dropped"]), ("bytedtsinghua", 3, 6))

    def test_zhuzilin_passthrough(self):
        rows = [{"prompt": [{"role": "user", "content": "q"}], "label": "34"}]
        wjsonl(os.path.join(self.d, "z.jsonl"), rows)
        pr.convert_dapo(os.path.join(self.d, "z.jsonl"), os.path.join(self.d, "o.jsonl"))
        self.assertEqual(rjsonl(os.path.join(self.d, "o.jsonl")), rows)

    def test_aime_fallback_template(self):
        wjsonl(os.path.join(self.d, "a.jsonl"), [{"problem": "P", "answer": "1"}])
        rep = pr.convert_aime(os.path.join(self.d, "a.jsonl"), os.path.join(self.d, "o.jsonl"))
        self.assertEqual(rep["template_source"], "fallback_constant")
        self.assertEqual(rjsonl(os.path.join(self.d, "o.jsonl"))[0]["prompt"][0]["content"], PREFIX + "P" + SUFFIX)

    def test_sft_jsonl(self):
        wjsonl(os.path.join(self.d, "s.jsonl"),
               [{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}])
        rep = pr.convert_sft(os.path.join(self.d, "s.jsonl"), os.path.join(self.d, "o.jsonl"))
        self.assertEqual(rep["rows_out"], 1)
        wjsonl(os.path.join(self.d, "bad.jsonl"), [{"messages": [{"role": "tool", "content": "a"}]}])
        with self.assertRaises(ValueError):
            pr.convert_sft(os.path.join(self.d, "bad.jsonl"), os.path.join(self.d, "o2.jsonl"))


class TestDownloadHelpers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _st(self, path, data_len, claimed_end):
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [data_len // 4], "data_offsets": [0, claimed_end]}}).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hdr)) + hdr + b"\0" * data_len)

    def test_safetensors_check(self):
        p = os.path.join(self.d, "ok.safetensors")
        self._st(p, 16, 16)
        self.assertIsNone(download.verify_safetensors(p))
        q = os.path.join(self.d, "trunc.safetensors")
        self._st(q, 8, 16)  # truncated download
        self.assertIn("size mismatch", download.verify_safetensors(q))

    def test_safe_extract_rejects_traversal(self):
        z = os.path.join(self.d, "evil.zip")
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("ok/a.txt", "a")
            zf.writestr("../escape.txt", "x")
        with self.assertRaises(SystemExit):
            download.safe_extract(z, os.path.join(self.d, "dest"))
        self.assertFalse(os.path.exists(os.path.join(self.d, "escape.txt")))

    def test_safe_extract_filter_idempotent(self):
        z = os.path.join(self.d, "d.zip")
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("data/spider/tables.json", "[]")
            zf.writestr("data/bird/x.json", "[]")
            zf.writestr("__MACOSX/junk", "")
        dest = os.path.join(self.d, "dest")
        flt = lambda n: "/spider/" in ("/" + n)  # noqa: E731
        download.safe_extract(z, dest, flt)
        download.safe_extract(z, dest, flt)  # second run is a no-op
        self.assertTrue(os.path.isfile(os.path.join(dest, "data/spider/tables.json")))
        self.assertFalse(os.path.exists(os.path.join(dest, "data/bird")))

    def test_spider_listing_check(self):
        files = [{"path": f"spider/database/d{i}/d{i}.sqlite", "size": 1} for i in range(166)]
        files += [{"path": f"spider/{n}", "size": 1} for n in ("tables.json", "dev.json", "train_spider.json")]
        self.assertTrue(download.spider_listing_check(files)["complete_unzipped"])
        z = download.spider_listing_check([{"path": "spider_data.zip", "size": 1}])
        self.assertFalse(z["complete_unzipped"])
        self.assertIn("zip", z["verdict_hint"])

    def test_space_guard(self):
        with self.assertRaises(SystemExit):
            download.check_space(self.d, 10 ** 18, "huge")

    def test_resolve(self):
        self.assertIn("spider_ms", download.resolve(["core"]))
        self.assertNotIn("omnisql", download.resolve([]))


if __name__ == "__main__":
    unittest.main()
