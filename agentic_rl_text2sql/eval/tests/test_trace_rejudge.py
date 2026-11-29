import json

import trace_rejudge

G = "SELECT count(*) FROM singer WHERE country = 'France'"


def test_rejudge_counts(tmp_path, toy_dbs):
    data = tmp_path / "train.jsonl"
    rows = [{"id": f"x{i}", "prompt": "q", "label": G,
             "metadata": {"db_id": "concert", "db_path": toy_dbs["concert"], "gold_sql": G}} for i in range(4)]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tr = tmp_path / "run" / "trace"
    tr.mkdir(parents=True)
    lines = [
        {"rollout_id": 0, "id": "x0", "correct": 1, "submitted_sql": G, "actions": ["submit"]},          # agree
        {"rollout_id": 0, "id": "x1", "correct": 0, "submitted_sql": G, "actions": ["submit"]},          # timeout-like
        {"rollout_id": 0, "id": "x2", "correct": 1, "submitted_sql": "SELECT 1", "actions": ["submit"]},  # wrong online
        {"rollout_id": 0, "id": "x3", "correct": 0, "submitted_sql": None, "actions": ["text"]},         # no submission
        {"rollout_id": 1, "id": "x0", "correct": 1, "submitted_sql": G, "actions": ["submit"]},
        {"rollout_id": 0, "id": "x0", "correct": 1, "submitted_sql": G, "actions": ["submit"]},          # re-run of 0
        {"rollout_id": 2, "id": "x0", "correct": 1, "submitted_sql": G, "actions": ["submit"]},          # newest: dropped
    ]
    (tr / "trace.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines) + '{"torn')
    out = tmp_path / "o.json"
    assert trace_rejudge.main(["--run-dir", str(tmp_path / "run"), "--data", str(data), "--out", str(out)]) == 0
    j = json.load(open(out))
    assert j["n_rollouts"] == 2 and j["trajectories"] == 2  # rollout 0 = latest run (1 line) + rollout 1
    assert j["online_wrong_rejudged_right"] == 0 and j["online_right_rejudged_wrong"] == 0
    runs = trace_rejudge.load_trace(str(tr / "trace.jsonl"))
    assert len(runs[0]) == 1


def test_rejudge_mismatches(tmp_path, toy_dbs):
    data = tmp_path / "train.jsonl"
    rows = [{"id": f"x{i}", "prompt": "q", "label": G,
             "metadata": {"db_id": "concert", "db_path": toy_dbs["concert"], "gold_sql": G}} for i in range(4)]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tr = tmp_path / "run" / "trace"
    tr.mkdir(parents=True)
    lines = [
        {"rollout_id": 0, "id": "x0", "correct": 1, "submitted_sql": G},
        {"rollout_id": 0, "id": "x1", "correct": 0, "submitted_sql": G},
        {"rollout_id": 0, "id": "x2", "correct": 1, "submitted_sql": "SELECT 1"},
        {"rollout_id": 0, "id": "x3", "correct": 0, "submitted_sql": None},
        {"rollout_id": 1, "id": "x0", "correct": 1, "submitted_sql": G},
    ]
    (tr / "trace.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    out = tmp_path / "o.json"
    trace_rejudge.main(["--run-dir", str(tmp_path / "run"), "--data", str(data), "--out", str(out)])
    j = json.load(open(out))
    assert j["trajectories"] == 4 and j["submitted"] == 3
    assert j["online_wrong_rejudged_right"] == 1 and j["online_right_rejudged_wrong"] == 1
    assert j["mismatch_rate"] == 0.5 and j["top_dbs"] == [["concert", 2]]
