"""llm_rl 与 exercises 的测试：只依赖 numpy。"""
import numpy as np
import pytest

from rl_algorithms_lab.exercises.check import run as run_checker
from rl_algorithms_lab.llm_rl import losses
from rl_algorithms_lab.llm_rl.policy import TabularPolicy
from rl_algorithms_lab.llm_rl.task import DigitSumTask
from rl_algorithms_lab.llm_rl.train import LLMRLConfig, train


def test_exercise_checker_accepts_reference_solutions():
    failed = [row for row in run_checker(solutions=True) if row[5] != "pass"]
    assert not failed, failed


def test_task_reward_requires_eos_and_exact_sum():
    task = DigitSumTask(n_digits=4, max_len=4, targets=(3, 5))
    tokens = np.array([[1, 2, 4, 4], [1, 2, 0, 0], [3, 2, 4, 4]])
    mask = np.array([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 0]])
    np.testing.assert_array_equal(task.reward(np.array([0, 0, 1]), tokens, mask), [1., 0., 1.])


def test_rollout_logp_matches_recomputed_logp():
    task = DigitSumTask()
    policy = TabularPolicy(task, seed=0)
    rollout = policy.sample(np.repeat(np.arange(len(task.targets)), 4), np.random.default_rng(0))
    np.testing.assert_allclose(policy.log_probs(rollout) * rollout.mask, rollout.logp)
    assert np.all(rollout.mask[:, 0] == 1)
    # 每条回答在第一个 EOS 之后不再有有效 token
    for tokens, mask in zip(rollout.tokens, rollout.mask):
        n = int(mask.sum())
        assert np.all(mask[:n] == 1) and np.all(mask[n:] == 0)
        assert np.all(tokens[:n - 1] != task.eos)


@pytest.mark.parametrize("agg_mode", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum"])
@pytest.mark.parametrize("kl_type", ["k1", "k2", "k3"])
def test_actor_gradient_matches_finite_differences(agg_mode, kl_type):
    rng = np.random.default_rng(0)
    B, L, V = 3, 4, 5
    logits = rng.normal(size=(B, L, V))
    tokens = rng.integers(V, size=(B, L))
    mask = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=float)
    lsm = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    logp = np.take_along_axis(lsm, tokens[..., None], -1)[..., 0]
    old_logp = logp + rng.choice([-.5, -.05, .05, .5], size=(B, L))   # 远离裁剪边界
    ref_logp = logp + rng.normal(scale=.3, size=(B, L))
    adv = rng.normal(size=(B, L))
    args = (tokens, mask, old_logp, ref_logp, adv, .2, .1, kl_type, .05, agg_mode)
    _, grad, _ = losses.actor_loss_and_grad(logits, *args)
    numeric = np.zeros_like(logits)
    for i in np.ndindex(logits.shape):
        up, down = logits.copy(), logits.copy()
        up[i] += 1e-6
        down[i] -= 1e-6
        numeric[i] = (losses.actor_loss_and_grad(up, *args)[0] - losses.actor_loss_and_grad(down, *args)[0]) / 2e-6
    np.testing.assert_allclose(grad, numeric, atol=1e-6)


@pytest.mark.parametrize("algo", ["reinforce", "rloo", "grpo", "ppo"])
def test_each_algorithm_improves_accuracy(algo):
    _, _, history = train(LLMRLConfig(algo=algo, steps=40), verbose=False)
    assert history[-2]["reward"] > history[0]["reward"] + .2
