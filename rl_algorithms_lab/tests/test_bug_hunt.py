"""Bug Hunt 的冒烟测试：只检查各个 case 能运行、参考数据完整、能画图。

不检查 case 是否"有 bug"——修好之后这些测试也应该通过。
"""
from rl_algorithms_lab.bug_hunt import harness


def test_reference_is_complete():
    reference = harness.load_reference()
    assert len(reference["healthy"]) == len(harness.SEEDS)
    assert set(reference["check"]) == {"stats", "finished", "actor", "critic"}
    assert set(reference["check"]["stats"][0]) == set(harness.CHECK_KEYS)


def test_every_case_runs_the_check_protocol():
    reference = harness.load_reference()["check"]
    for n in harness.CASES:
        fingerprint = harness.fingerprint(harness.load_case(n))
        assert fingerprint.keys() == reference.keys()
        assert len(fingerprint["actor"]) == len(reference["actor"])


def test_symptom_figure_from_a_short_run(tmp_path):
    runs = [harness.load_case(1).train(0, total_steps=2048)]
    assert len(runs[0]["updates"]) == 2
    assert harness.plot_symptoms(1, runs, tmp_path / "case1.png").exists()


def test_inside_view_from_a_short_run(tmp_path):
    records = harness.inspect(1, seed=0, at=(1, 2))
    assert sorted(records) == [1, 2]
    record = records[2]
    assert len(record["kl_epochs"]) == 10 and len(record["ratio"]) == record["steps"]
    assert harness.plot_inside("smoke", records, tmp_path / "inside.png").exists()


def test_true_returns_ignore_episodes_that_do_not_terminate_in_the_batch():
    import numpy as np
    batch = {"rewards": np.ones(6), "terminated": np.array([0, 0, 1, 0, 0, 0], bool),
             "truncated": np.array([0, 0, 0, 0, 1, 0], bool)}
    G, to_end = harness.true_returns(batch, .5)
    np.testing.assert_allclose(G[:3], [1.75, 1.5, 1.])
    np.testing.assert_allclose(to_end[:3], [3, 2, 1])
    assert np.isnan(G[3:]).all()
