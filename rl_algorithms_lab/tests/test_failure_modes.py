"""experiments/failure_modes.py 的测试：只依赖 numpy + matplotlib。

精确可算的部分（DP 用错模型、MC 何时更新）检查数值；带随机性的训练只用很小的预算检查流程和作图。
"""
import numpy as np
import pytest

from rl_algorithms_lab.experiments import _common, failure_modes as fm
from rl_algorithms_lab.experiments import cliff_sarsa_vs_q as cliff
from rl_algorithms_lab.experiments.loss_anatomy import FrozenLake


def test_slippery_model_is_a_distribution_and_matches_gymnasium_when_installed():
    model = fm.slippery_model(FrozenLake())
    for state in range(16):
        for action in range(4):
            assert sum(p for p, *_ in model[state][action]) == pytest.approx(1.)
    gym = pytest.importorskip("gymnasium")
    reference = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True).unwrapped.P
    for state in range(16):
        for action in range(4):
            ours = sorted((round(p, 9), s, r, bool(t)) for p, s, r, t in model[state][action])
            theirs = sorted((round(p, 9), s, r, bool(t)) for p, s, r, t in reference[state][action])
            if FrozenLake.MAP[state // 4][state % 4] not in "GH":      # 终止状态在两边的模型里写法不同，也到不了
                assert ours == theirs


def test_dp_converges_on_the_wrong_model_but_fails_in_the_real_one():
    result = fm.dp_with_wrong_model()
    last = result["rows"][-1]
    assert last["residual"] < 1e-10                    # DP 自己看：已经收敛
    assert last["believed"] == pytest.approx(1.)       # 按它的模型：必达终点
    assert last["real"] < .1                           # 真实（打滑）环境里几乎走不到
    assert result["optimal"] > .7                      # 而真实环境的最优策略可以
    assert fm.reach_probability(FrozenLake().model(), [0] * 16) == 0.     # 一直向左：永远到不了


def test_mc_never_updates_inside_an_episode_and_sarsa_updates_every_step():
    ends, update_steps, update_counts = fm.cliff_online("mc", 3000, seed=0)
    assert set(update_steps[1:]) <= set(ends)          # MC 的每次更新都发生在某个回合结束的那一步
    if len(ends):
        assert update_counts[np.searchsorted(update_steps, ends[0] - 1, side="right") - 1] == 0
    ends, update_steps, update_counts = fm.cliff_online("sarsa", 3000, seed=0)
    assert update_counts[-1] == 3000 and len(ends) > 10


def test_greedy_return_scores_paths_and_loops():
    q = np.zeros((cliff.ROWS * cliff.COLS, 4))
    assert fm.greedy_return(q) == -100.                # 全 0：argmax 恒为"上"，原地不动，走不到终点
    q[cliff.to_index(cliff.START), 0] = 1.             # 起点向上
    for col in range(11):
        q[cliff.to_index((2, col)), 1] = 1.            # 贴着悬崖一路向右
    q[cliff.to_index((2, 11)), 2] = 1.                 # 最后向下
    assert fm.greedy_return(q) == -13.
    assert fm.EDGE_TRUE_VALUE == -7.


def test_tabular_q_on_cartpole_tracks_coverage():
    episodes, coverage, size = fm.tabular_q_cartpole(seed=0, bins=3, steps=2000, record_every=500)
    assert size == 3 ** 4 * 2 and coverage.shape == (4, 2)
    assert 0 < coverage[0, 1] <= coverage[-1, 1] <= 1
    assert episodes[:, 0].max() <= 2000 and episodes[:, 1].min() >= 1


def test_on_grid_takes_the_latest_record():
    assert np.array_equal(fm.on_grid([2, 5], [10., 20.], np.array([1, 2, 4, 5, 9])), [np.nan, 10, 10, 20, 20],
                          equal_nan=True)


@pytest.mark.parametrize("part", list(fm.PARTS))
def test_each_figure_from_a_tiny_budget(part, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(_common, "OUTPUT", tmp_path)
    budget = fm.budget(seeds=(0,), steps=2048, episodes=200, cliff_steps=6000, cliff_runs=2, cliff_episodes=30,
                       greedy_runs=2, mc_seeds=1, td_seeds=1, pg_seeds=(0,), bins=(3,))
    collect, plot, report = fm.PARTS[part]
    pyplot = _common.plt()
    fm.setup(pyplot)
    data = collect(budget)
    report(data, budget)
    assert plot(pyplot, data, budget) == tmp_path / f"failure_modes_{part}.png"
    assert (tmp_path / f"failure_modes_{part}.png").stat().st_size > 10_000
    pyplot.close("all")
    assert capsys.readouterr().out
