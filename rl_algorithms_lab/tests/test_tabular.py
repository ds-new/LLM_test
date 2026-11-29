import numpy as np
import pytest

from rl_algorithms_lab.algorithms.dp import evaluate_policy, policy_iteration, value_iteration
from rl_algorithms_lab.algorithms.mc import first_visit_update
from rl_algorithms_lab.algorithms.td import td_update
from rl_algorithms_lab.algorithms.sarsa import sarsa_update
from rl_algorithms_lab.algorithms.q_learning import q_learning_update


# 状态 0: 动作 0 立即奖励 1 并终止；动作 1 到状态 1，随后奖励 2。
MODEL = {
    0: {0: [(1., 2, 1., True)], 1: [(1., 1, 0., False)]},
    1: {0: [(1., 2, 2., True)], 1: [(1., 2, 2., True)]},
    2: {0: [(1., 2, 0., True)], 1: [(1., 2, 0., True)]},
}


@pytest.mark.parametrize("solver", [value_iteration, policy_iteration])
def test_dp_finds_delayed_reward_and_zero_terminal_value(solver):
    values, policy, residuals = solver(MODEL, 3, 2, gamma=.9)
    np.testing.assert_allclose(values, [1.8, 2., 0.], atol=1e-8)
    assert policy[0] == 1
    assert residuals[-1] < 1e-8


def test_policy_evaluation_uses_probabilities():
    values = evaluate_policy(MODEL, np.full((3, 2), .5), gamma=.9)
    np.testing.assert_allclose(values, [1.4, 2., 0.], atol=1e-8)


def test_mc_updates_first_occurrence_not_last_occurrence():
    q, counts = np.zeros((2, 1)), np.zeros((2, 1), dtype=int)
    first_visit_update(q, counts, [(0, 0, 1.), (1, 0, 2.), (0, 0, 3.)], gamma=.5)
    assert q[0, 0] == pytest.approx(2.75)
    assert q[1, 0] == pytest.approx(3.5)
    assert counts[0, 0] == 1


def test_td_bootstraps_only_when_not_terminal():
    values = np.array([0., 10.])
    td_update(values, 0, 1., 1, False, alpha=.5, gamma=.9)
    assert values[0] == 5.
    td_update(values, 0, 1., 1, True, alpha=1., gamma=.9)
    assert values[0] == 1.


def test_sarsa_and_q_learning_use_different_next_actions():
    sarsa_q = np.array([[0., 0.], [2., 10.]])
    off_policy_q = sarsa_q.copy()
    sarsa_update(sarsa_q, 0, 0, 1., 1, 0, False, alpha=1., gamma=.9)
    q_learning_update(off_policy_q, 0, 0, 1., 1, False, alpha=1., gamma=.9)
    assert sarsa_q[0, 0] == pytest.approx(2.8)
    assert off_policy_q[0, 0] == 10.
    q_learning_update(off_policy_q, 0, 0, 1., 1, True, alpha=1., gamma=.9)
    assert off_policy_q[0, 0] == 1.
