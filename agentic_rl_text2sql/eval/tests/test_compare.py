import json
import math
import os

import numpy as np

import compare


def _write(root, model, set_name, recs):
    d = os.path.join(root, model, set_name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "trajectories.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def _rec(i, db, correct, submitted=1, n_turns=2, n_exec=1, empty=False):
    return {"id": f"q{i}", "db_id": db, "gold_empty": empty, "correct": correct, "correct_strict": correct,
            "correct_rescored": correct, "correct_strict_rescored": correct,
            "submitted": submitted, "n_turns": n_turns, "n_exec": n_exec, "n_tool_errors": 0, "n_invalid_calls": 0,
            "constant_submit": 0, "status": "completed"}


def test_mcnemar_exact_known_values():
    assert compare.mcnemar_exact(0, 0) == 1.0
    assert math.isclose(compare.mcnemar_exact(10, 2), 2 * (1 + 12 + 66) / 4096)
    assert math.isclose(compare.mcnemar_exact(2, 10), compare.mcnemar_exact(10, 2))
    assert compare.mcnemar_exact(5, 5) == 1.0


def test_model_and_paired_stats(tmp_path):
    rng = np.random.default_rng(1)
    n, root = 400, str(tmp_path)
    a, b = [], []
    for i in range(n):
        db = f"db{i % 20}"
        ca = int(rng.random() < 0.6)
        cb = ca if rng.random() < 0.85 else 1 - ca  # 15% discordant
        if i < 30:
            cb = 1  # b better on a few items
        a.append(_rec(i, db, ca, empty=(i % 50 == 0)))
        b.append(_rec(i, db, cb, n_turns=3, n_exec=2, empty=(i % 50 == 0)))
    _write(root, "A", "dev", a)
    _write(root, "B", "dev", list(reversed(b)))  # order must not matter
    sa = compare.model_stats(compare.load_records(root, "A", "dev"), B=2000)
    assert sa["n"] == n and sa["n_db"] == 20
    assert sa["ci_item"][0] < sa["acc"] < sa["ci_item"][1]
    assert abs((sa["ci_item"][1] - sa["ci_item"][0]) / 3.92 - sa["se_binom"]) < 0.006
    ps = compare.paired_stats(compare.load_records(root, "A", "dev"), compare.load_records(root, "B", "dev"), B=2000)
    xa = np.array([r["correct"] for r in a]); xb = np.array([r["correct"] for r in b])
    assert math.isclose(ps["diff"], xb.mean() - xa.mean())
    assert ps["a_only_correct"] == int(((xa == 1) & (xb == 0)).sum())
    assert ps["b_only_correct"] == int(((xa == 0) & (xb == 1)).sum())
    assert ps["ci_item"][0] <= ps["diff"] <= ps["ci_item"][1]
    assert ps["behaviour"]["avg_turns"]["diff"] == 1.0 and ps["behaviour"]["avg_exec"]["diff"] == 1.0
    assert ps["behaviour"]["avg_turns"]["ci_item"] == (1.0, 1.0)
    ne = compare.load_records(root, "A", "dev", "nonempty")
    assert len(ne) == n - 8


def test_cluster_bootstrap_wider_for_clustered_data():
    # whole databases right or wrong -> cluster CI must be much wider than the item CI
    x = np.repeat([1, 0, 1, 1, 0, 0, 1, 0, 1, 0], 50).astype(float)
    cl = np.repeat(np.arange(10), 50)
    lo_i, hi_i = compare.boot_mean(x, 3000)
    lo_c, hi_c = compare.boot_cluster_mean(x, cl, 10, 3000)
    assert (hi_c - lo_c) > 2.5 * (hi_i - lo_i)


def test_mde():
    m = compare.mde_paired(1034, 0.10)
    assert math.isclose(m, 2.8016 * math.sqrt(0.10 / 1034), rel_tol=1e-4)
    assert 0.026 < m < 0.029


EVAL0 = ("(RolloutManager pid=1) [2026-11-26 16:46:57] rollout_metrics.py:264 - eval 0: {'eval/val': 0.375, "
         "'eval/val-truncated_ratio': 0.0, 'eval/dev': 0.4}\n")


def test_curves_and_select(tmp_path):
    run = tmp_path / "run"
    (run / "trace").mkdir(parents=True)
    lines = [EVAL0]
    vals = {9: 0.7, 19: 0.8, 29: 0.85, 39: 0.84, 49: 0.85, 59: 0.85, 89: 0.86, 119: 0.86, 149: 0.83}
    for rid, v in vals.items():
        lines.append(f"(RolloutManager pid=1) [x] rollout_metrics.py:264 - eval {rid}: {{'eval/val': {v}, 'eval/dev': {v - 0.1}}}\n")
    for rid in range(3):
        lines.append(f"(RolloutManager pid=1) [x] rewards.py:379 - sqlrl rollout {rid}: {{'sqlrl/acc': 0.5, 'sqlrl/n_turns': 2.0{rid}}}\n")
    (run / "train.attempt1.log").write_text("".join(lines))
    # retry log overrides rollout 2 metrics
    (run / "train.attempt2.log").write_text(
        "(RolloutManager pid=2) [x] rewards.py:379 - sqlrl rollout 2: {'sqlrl/acc': 0.9, 'sqlrl/n_turns': 3.0}\n")
    tr = [{"rollout_id": 0, "actions": ["execute", "submit"]}, {"rollout_id": 0, "actions": ["execute", "execute", "submit"]},
          {"rollout_id": 1, "actions": ["submit"]}, {"rollout_id": 1, "actions": ["text"]},
          {"rollout_id": 2, "actions": ["execute"]}, {"rollout_id": 1, "actions": ["execute", "submit"]}]
    (run / "trace" / "trace.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tr))
    info = compare.write_curves(str(run), "A", str(tmp_path / "out" / "A"))
    assert info["eval_points"] == 10 and info["train_points"] == 3
    import csv
    ev = list(csv.DictReader(open(tmp_path / "out" / "A_eval.csv")))
    assert ev[0]["step"] == "0" and ev[0]["ckpt_iter"] == "" and ev[1]["step"] == "10"
    assert ev[3]["ckpt_iter"] == "iter_0000029" and float(ev[3]["eval/dev"]) == 0.75
    trc = list(csv.DictReader(open(tmp_path / "out" / "A_train.csv")))
    assert float(trc[2]["sqlrl/acc"]) == 0.9 and float(trc[0]["n_exec"]) == 1.5
    assert float(trc[1]["n_exec"]) == 1.0  # rollout 1 re-run after resume: only the latest run counts
    sel = compare.select_checkpoint(str(tmp_path / "out" / "A_eval.csv"), [29, 59, 89, 119, 149])
    assert sel["selected_iter"] == 89  # 0.86 at 89 and 119 -> earliest
    sel = compare.select_checkpoint(str(tmp_path / "out" / "A_eval.csv"), [29, 59, 149])
    assert sel["selected_iter"] == 29  # tie 0.85 at 29 and 59 -> earliest


def test_cli_report(tmp_path, capsys):
    root = str(tmp_path)
    _write(root, "base", "dev", [_rec(i, f"d{i % 3}", int(i % 2 == 0)) for i in range(30)])
    _write(root, "A_it89", "dev", [_rec(i, f"d{i % 3}", int(i % 3 != 0)) for i in range(30)])
    out = tmp_path / "r.json"
    assert compare.main(["report", "--root", root, "--set", "dev", "--pairs", "base:A_it89", "--B", "500",
                         "--json", str(out)]) == 0
    j = json.load(open(out))
    assert set(j["models"]) == {"base", "A_it89"} and "A_it89-base" in j["pairs"]
    assert "McNemar" in capsys.readouterr().out
