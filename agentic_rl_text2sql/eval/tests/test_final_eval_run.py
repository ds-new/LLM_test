"""final_eval_run.py end to end on CPU: real generate_sql/rewards/sql_env code, fake SGLang, toy DB."""
import json
import os

from fakes import FakeSGLang, install_runtime, tool_call
from prompting import IM_END

import final_eval_run

Q1, G1 = "How many singers are from France?", "SELECT count(*) FROM singer WHERE country = 'France'"
Q2, G2 = "List the names of singers older than 40.", "SELECT name FROM singer WHERE age > 40"
Q3, G3 = "Average age of singers?", "SELECT avg(age) FROM singer"
Q4, G4 = "Singers from Mars?", "SELECT name FROM singer WHERE country = 'Mars'"
Q5, G5 = "Ages of singers ordered.", "SELECT age FROM singer ORDER BY age"

SCRIPTS = {
    Q1: [tool_call("execute_sql", G1), tool_call("submit_sql", G1)],                      # right, 2 turns
    Q2: [tool_call("execute_sql", "SELECT nme FROM singer"), tool_call("submit_sql", "SELECT name FROM singer")],  # error + wrong
    Q3: [tool_call("execute_sql", G3), "The average age is 37." + IM_END],                # text answer: not submitted
    Q4: [tool_call("submit_sql", "SELECT 1 WHERE 0")],                                    # constant, empty == empty gold
    Q5: ['<tool_call>{"name": "submit_sql", "arguments": {bad json}</tool_call>' + IM_END,
         tool_call("submit_sql", "SELECT age FROM singer ORDER BY age DESC")],            # format error, wrong order
}


def _data(tmp_path, toy_dbs):
    rows = []
    for i, (q, g) in enumerate([(Q1, G1), (Q2, G2), (Q3, G3), (Q4, G4), (Q5, G5)]):
        rows.append({"id": f"t-{i}", "prompt": q, "label": g,
                     "metadata": {"id": f"t-{i}", "db_id": "concert", "db_path": toy_dbs["concert"], "question": q,
                                  "gold_sql": g, "gold_is_empty": q == Q4}})
    p = tmp_path / "data.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def _yaml(tmp_path):
    p = tmp_path / "sqlrl_config.yaml"
    p.write_text('sqlrl_group: "B"\nsqlrl_max_turns: 6\nsqlrl_max_tokens_per_turn: 1024\nsqlrl_db_root: null\n'
                 'sqlrl_segment: true\nsqlrl_sql_timeout_s: 5.0\n')
    return str(p)


def test_run_records_summary_and_resume(tmp_path, toy_dbs):
    fake = FakeSGLang(SCRIPTS)
    install_runtime(fake)
    data, yml = _data(tmp_path, toy_dbs), _yaml(tmp_path)
    out, summ = str(tmp_path / "traj.jsonl"), str(tmp_path / "summary.json")
    argv = ["--url", "http://fake", "--tokenizer", "unused", "--data", data, "--out", out, "--summary", summ,
            "--sqlrl-yaml", yml, "--model-name", "m", "--set-name", "dev", "--concurrency", "4"]
    assert final_eval_run.main(argv) == 0
    recs = [json.loads(l) for l in open(out)]
    assert [r["id"] for r in recs] == [f"t-{i}" for i in range(5)]
    r = {x["id"]: x for x in recs}
    assert r["t-0"]["correct"] == 1 and r["t-0"]["correct_strict"] == 1 and r["t-0"]["actions"] == ["execute", "submit"]
    assert r["t-0"]["n_exec"] == 1 and r["t-0"]["phi"] == [1.0, 1.0] and r["t-0"]["submitted_sql"] == G1
    assert r["t-1"]["correct"] == 0 and r["t-1"]["n_tool_errors"] == 1 and r["t-1"]["turns"][0]["exec_ok"] is False
    assert r["t-2"]["submitted"] == 0 and r["t-2"]["final_action"] == "text"
    assert r["t-3"]["constant_submit"] == 1 and r["t-3"]["correct"] == 1 and r["t-3"]["gold_empty"] is True
    assert r["t-4"]["n_invalid_calls"] == 1 and r["t-4"]["correct"] == 0 and r["t-4"]["phi"][-1] == 1.0
    for x in recs:  # serial re-judging agrees with the online judgement when nothing times out
        assert x["correct_rescored"] == x["correct"] and x["correct_strict_rescored"] == x["correct_strict"]
        assert x["rescore_gold_error"] is None
    for x in recs:
        assert x["total_tokens"] == x["prompt_tokens"] + x["response_tokens"]
        assert x["gen_tokens"] > 0 and x["obs_tokens"] >= 0 and "response_text" in x
    # greedy slime-eval sampling params reached the server; max_new_tokens per turn <= 1024
    assert all(c["max_new_tokens"] <= 1024 for c in fake.calls)
    s = json.load(open(summ))
    a = s["all"]
    assert a["n"] == 5 and a["n_correct"] == 2 and a["submit_rate"] == 0.8 and a["acc_given_submitted"] == 0.5
    assert a["constant_submit_rate"] == 0.2 and a["episodes_with_format_error"] == 0.2
    assert s["nonempty"]["n"] == 4 and s["nonempty"]["exec_acc"] == 0.25
    assert a["exec_acc_rescored"] == 0.4 and a["online_vs_rescored_changed"] == 0 and s["rescore_timeout_s"] == 10.0
    assert s["sampling_params"]["temperature"] == 0.0 and s["sampling_params"]["no_stop_trim"] is True
    assert s["sampling_params"]["sampling_seed"] == 1234 and s["strict_available"] is True
    assert not os.path.exists(out + ".partial")

    # resume: a partial file with 3 finished items -> only 2 generated again, identical result
    lines = [dict(x, _idx=i) for i, x in enumerate(recs)][:3]
    with open(out + ".partial", "w") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
        f.write('{"torn": ')  # torn last line is ignored
    fake2 = FakeSGLang(SCRIPTS)
    install_runtime(fake2)
    os.remove(summ)
    assert final_eval_run.main(argv) == 0
    assert {c["question"] for c in fake2.calls} == {Q4, Q5}
    strip = lambda xs: [{k: v for k, v in x.items() if k != "wall_s"} for x in xs]
    assert strip(json.loads(l) for l in open(out)) == strip(recs)


def test_failures_do_not_write_summary(tmp_path, toy_dbs):
    def boom(q, t, ctx):
        if q == Q2:
            return "__ABORT__"
        return SCRIPTS[q][t] if t < len(SCRIPTS[q]) else "x" + IM_END

    install_runtime(FakeSGLang(boom))
    data, yml = _data(tmp_path, toy_dbs), _yaml(tmp_path)
    out, summ = str(tmp_path / "t.jsonl"), str(tmp_path / "s.json")
    argv = ["--url", "http://fake", "--tokenizer", "unused", "--data", data, "--out", out, "--summary", summ,
            "--sqlrl-yaml", yml]
    assert final_eval_run.main(argv) == 3
    assert not os.path.exists(summ) and len(open(out + ".partial").read().splitlines()) == 4


def test_rescoring_fixes_load_induced_timeouts(tmp_path, toy_dbs):
    """Online judging (training path) with a tiny timeout -> gold_error / wrong; the serial 10 s
    re-judging pass gives the load-independent answer."""
    import sql_env

    slow = "SELECT count(*) FROM t a, t b WHERE a.id < 300"
    q = "How many pairs?"
    rows = [{"id": "s-0", "prompt": q, "label": slow,
             "metadata": {"id": "s-0", "db_id": "big", "db_path": toy_dbs["big"], "question": q, "gold_sql": slow,
                          "gold_is_empty": False}}]
    data = tmp_path / "slow.jsonl"
    data.write_text(json.dumps(rows[0]) + "\n")
    install_runtime(FakeSGLang({q: [tool_call("submit_sql", slow)]}))
    sql_env.reset_executor(sql_env.EnvConfig(timeout_s=0.005))
    try:
        out, summ = str(tmp_path / "o.jsonl"), str(tmp_path / "s.json")
        assert final_eval_run.main(["--url", "http://fake", "--tokenizer", "unused", "--data", str(data), "--out", out,
                                    "--summary", summ, "--sqlrl-yaml", _yaml(tmp_path)]) == 0
    finally:
        sql_env.reset_executor()
    r = json.loads(open(out).read())
    assert r["gold_error"] and r["correct"] == 0 and r["n_timeouts"] == 1
    assert r["rescore_gold_error"] is None and r["correct_rescored"] == 1 and r["correct_strict_rescored"] == 1
    a = json.load(open(summ))["all"]
    assert a["n"] == 1 and a["exec_acc"] == 0.0 and a["exec_acc_rescored"] == 1.0 and a["online_vs_rescored_changed"] == 1
