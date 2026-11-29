import numpy as np
import pytest
import torch
from torch.distributions import Categorical, kl_divergence

from rl_algorithms_lab.algorithms.dqn import ReplayBuffer, dqn_targets
from rl_algorithms_lab.algorithms.policy_gradient import discounted_returns
from rl_algorithms_lab.algorithms.ppo import compute_gae, clipped_policy_loss
from rl_algorithms_lab.algorithms.trpo import (conjugate_gradient, fisher_vector_product, get_flat_params,
                                               trpo_step)
from rl_algorithms_lab.models import mlp


def test_dqn_terminal_mask_and_detached_targets():
    targets = dqn_targets(torch.tensor([1., 1.]), torch.tensor([True, False]),
                          torch.tensor([10., 10.], requires_grad=True), .9)
    torch.testing.assert_close(targets, torch.tensor([1., 10.]))
    assert not targets.requires_grad


def test_replay_wraparound_preserves_only_recent_transitions():
    replay = ReplayBuffer(3, (1,), seed=7)
    for i in range(5):
        replay.add([i], i % 2, i, [i+1], i == 4)
    sample = replay.sample(3)
    assert set(sample[2].tolist()) == {2., 3., 4.}
    assert len(replay) == 3
    with pytest.raises(ValueError):
        replay.sample(4)


def test_reward_to_go_uses_discount():
    np.testing.assert_allclose(discounted_returns([1., 2., 3.], .5), [2.75, 3.5, 3.])


def test_gae_bootstraps_truncation_without_leaking_into_next_episode():
    # t=0 为截断: delta=1+.9*10-2=8，但不能加下一回合的 advantage。
    adv, returns = compute_gae(
        rewards=np.array([1., 2.]), values=np.array([2., 3.]),
        next_values=np.array([10., 999.]), terminated=np.array([False, True]),
        truncated=np.array([True, False]), gamma=.9, gae_lambda=.95,
    )
    np.testing.assert_allclose(adv, [8., -1.])
    np.testing.assert_allclose(returns, [10., 2.])


def test_gae_continues_within_episode_and_bootstraps_rollout_end():
    adv, _ = compute_gae(np.array([1., 1.]), np.zeros(2), np.array([0., 2.]),
                         np.zeros(2, dtype=bool), np.zeros(2, dtype=bool), .9, .5)
    np.testing.assert_allclose(adv, [2.26, 2.8])


def test_ppo_clipping_handles_positive_and_negative_advantages():
    logp = torch.tensor([1.5, .5]).log().requires_grad_()
    loss = clipped_policy_loss(logp, torch.zeros(2), torch.tensor([2., -2.]), .2)
    assert loss.item() == pytest.approx(-.4)
    loss.backward()
    torch.testing.assert_close(logp.grad, torch.zeros(2))


def test_trpo_conjugate_gradient_solves_spd_system():
    generator = torch.Generator().manual_seed(0)
    m = torch.randn(8, 8, generator=generator, dtype=torch.float64)
    A = m @ m.T + torch.eye(8, dtype=torch.float64)
    b = torch.randn(8, generator=generator, dtype=torch.float64)
    torch.testing.assert_close(A @ conjugate_gradient(lambda v: A @ v, b, iters=8), b)


def test_trpo_fisher_vector_product_is_hessian_of_kl():
    torch.manual_seed(0)
    actor = mlp(3, 2, hidden=5).double()
    obs = torch.randn(6, 3, dtype=torch.float64)
    with torch.no_grad():
        old = Categorical(logits=actor(obs))
    names = [name for name, _ in actor.named_parameters()]
    shapes = [param.shape for _, param in actor.named_parameters()]

    def kl_of(flat):
        params, index = {}, 0
        for name, shape in zip(names, shapes):
            params[name] = flat[index:index + shape.numel()].view(shape)
            index += shape.numel()
        logits = torch.func.functional_call(actor, params, (obs,))
        return kl_divergence(old, Categorical(logits=logits)).mean()

    theta = get_flat_params(actor)
    hessian = torch.autograd.functional.hessian(kl_of, theta)     # 显式 Hessian，只有小网络才算得起
    v = torch.randn_like(theta)
    torch.testing.assert_close(fisher_vector_product(actor, obs, damping=0.)(v), hessian @ v)
    torch.testing.assert_close(fisher_vector_product(actor, obs, damping=.1)(v), hessian @ v + .1 * v)


def test_trpo_step_respects_trust_region_and_rejects_useless_steps():
    torch.manual_seed(0)
    actor = mlp(4, 2, hidden=16)
    obs = torch.randn(256, 4)
    with torch.no_grad():
        old = Categorical(logits=actor(obs))
        actions = old.sample()
    advantages = torch.randn(256) + (2 * actions - 1) * obs[:, 2]    # 动作 1 在 obs[2] > 0 时更好
    stats = trpo_step(actor, obs, actions, advantages, max_kl=.01)
    with torch.no_grad():
        kl = float(kl_divergence(old, Categorical(logits=actor(obs))).mean())
    assert stats["step_fraction"] > 0 and stats["surrogate_gain"] > 0
    assert kl <= .01 + 1e-6 and kl == pytest.approx(stats["kl"], abs=1e-6)
    before = get_flat_params(actor)
    stats = trpo_step(actor, obs, actions, torch.zeros(256), max_kl=.01)   # 优势全 0：没有可改进的方向
    assert stats["step_fraction"] == 0
    torch.testing.assert_close(get_flat_params(actor), before)
