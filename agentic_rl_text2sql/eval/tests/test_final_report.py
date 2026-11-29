import json
import os

import numpy as np

import final_report


def _rec(i, c, rng):
    q = "SELECT a FROM t" if i % 3 else "select  a from t"
    turns = [{"action": "execute", "sql": "SELECT a FROM t"}, {"action": "execute", "sql": q},
             {"action": "submit", "sql": q}]
    return {"id": f"q{i}", "db_id": f"d{i % 5}", "gold_empty": i % 20 == 0, "correct": c, "correct_strict": c,
            "correct_rescored": c, "correct_strict_rescored": c, "submitted": 1, "n_turns": 2, "n_exec": 1,
            "n_tool_errors": 0, "n_invalid_calls": 0, "constant_submit": 0, "status": "completed", "turns": turns,
            "n_tool_calls": 2, "total_tokens": 900, "n_timeouts": 0}


def test_report_runs(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "final"
    for m, p in (("base", 0.4), ("A_it149", 0.8), ("B_it59", 0.78), ("C_it119", 0.82)):
        for s in ("dev", "test", "val"):
            d = root / m / s
            d.mkdir(parents=True)
            d.joinpath("trajectories.jsonl").write_text(
                "".join(json.dumps(_rec(i, int(rng.random() < p), rng)) + "\n" for i in range(200)))
    out = tmp_path / "rep"
    assert final_report.main(["--root", str(root), "--out-dir", str(out), "--B", "300"]) == 0
    j = json.load(open(out / "report.json"))
    pr = j["pairs"]["dev/all"]
    assert set(pr) == {"C_it119-A_it149".replace("C_it119-A_it149", "C-A"), "B-A", "B-C", "A-base", "B-base", "C-base"}
    assert pr["C-A"]["holm_p"] >= pr["C-A"]["mcnemar_p"] and pr["B-C"]["holm_p"] is None
    assert j["behaviour"]["A_it149/dev"]["repeated_sql_rate"] == 1.0  # same query executed twice (normalised)
    assert final_report.repeated_sql({"turns": [{"action": "execute", "sql": "x"}, {"action": "submit", "sql": "x"}]}) == 0
    assert os.path.exists(out / "report.md")


def test_holm():
    adj = final_report.holm({"x": 0.01, "y": 0.04})
    assert adj == {"x": 0.02, "y": 0.04}
