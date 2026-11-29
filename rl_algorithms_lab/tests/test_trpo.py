"""TRPO / PPO 的 numpy 实现测试（experiments/trpo_vs_ppo.py）：只依赖 numpy，torch 版的测试在 test_deep.py。"""
import numpy as np
import pytest

from rl_algorithms_lab.experiments.trpo_vs_ppo import (
    MLP, Adam, CartPole, Settings, bandit_run, categorical_kl, conjugate_gradient, log_softmax, run, softmax,
    trpo_update)


def small_net(seed=0):
    rng = np.random.default_rng(seed)
    net = MLP((4, 8, 8, 3), .5, rng)
    net.theta += rng.normal(scale=.3, size=net.theta.size)    # 离开初始化附近，让检验更有区分度
    return net, rng


def test_cartpole_matches_gymnasium_reference_trajectory():
    # 由 gymnasium 1.4.0 的 CartPole-v1 生成：reset(seed=3) 后依次执行下列动作。
    expected = np.array([
        [-0.0414350815, -0.0263189487, 0.0301274471, 0.00821620319],
        [-0.0419614613, 0.168358266, 0.0302917715, -0.27481097],
        [-0.0385942981, 0.363035232, 0.0247955509, -0.557788014],
        [-0.0313335918, 0.167574123, 0.0136397909, -0.257397354],
        [-0.0279821102, 0.36249873, 0.00849184301, -0.545747101],
        [-0.0207321364, 0.167258486, -0.00242309831, -0.250400722],
        [-0.0173869655, -0.0278287809, -0.0074311127, 0.0415169336],
        [-0.0179435406, 0.167398944, -0.00660077389, -0.253501296],
        [-0.0145955626, 0.362614512, -0.0116707999, -0.548258901]])
    env = CartPole(0)
    trajectory = [env.reset(seed=3)]
    for action in [1, 1, 0, 1, 0, 0, 1, 1]:
        trajectory.append(env.step(action)[0])
    np.testing.assert_allclose(trajectory, expected, rtol=0, atol=1e-8)


def test_cartpole_identical_to_gymnasium_when_installed():
    gymnasium = pytest.importorskip("gymnasium")
    for seed in range(4):
        reference, mine = gymnasium.make("CartPole-v1"), CartPole(0)
        a, _ = reference.reset(seed=seed)
        b = mine.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while True:
            # 奇数种子用一个能撑满 500 步的线性控制器，检验 TimeLimit 截断
            action = int(a[2] + .5 * a[3] > 0) if seed % 2 else int(rng.integers(2))
            a, r1, te1, tr1, _ = reference.step(action)
            b, r2, te2, tr2 = mine.step(action)
            np.testing.assert_array_equal(a, b)
            assert (r1, te1, tr1) == (r2, te2, tr2)
            if te1 or tr1:
                break


def test_cartpole_terminates_and_truncates():
    env = CartPole(0)
    env.reset(seed=0)
    for _ in range(200):                    # 一直向右推：杆很快倒下 → terminated
        _, _, terminated, truncated = env.step(1)
        if terminated:
            break
    assert terminated and not truncated
    obs, steps = env.reset(seed=1), 0
    while True:                             # 线性控制器能撑满 500 步 → truncated
        obs, _, terminated, truncated = env.step(int(obs[2] + .5 * obs[3] > 0))
        steps += 1
        if terminated or truncated:
            break
    assert truncated and not terminated and steps == 500


def test_mlp_vjp_and_jvp_match_finite_differences():
    net, rng = small_net()
    x = rng.normal(size=(5, 4))
    out, cache = net.forward(x)
    d, v = rng.normal(size=out.shape), rng.normal(size=net.theta.size)
    numeric_vjp = np.array([((net.forward(x, net.theta + 1e-6 * e)[0] - net.forward(x, net.theta - 1e-6 * e)[0]) * d).sum()
                            / 2e-6 for e in np.eye(net.theta.size)])
    np.testing.assert_allclose(net.vjp(cache, d), numeric_vjp, atol=1e-7)
    numeric_jvp = (net.forward(x, net.theta + 1e-6 * v)[0] - net.forward(x, net.theta - 1e-6 * v)[0]) / 2e-6
    np.testing.assert_allclose(net.jvp(cache, v), numeric_jvp, atol=1e-7)


def test_fisher_vector_product_is_hessian_of_kl():
    """Jᵀ(diag π − ππᵀ)J v / N 必须等于 mean KL(π_old‖π_θ) 在 θ_old 处的 Hessian 乘 v。"""
    net, rng = small_net(1)
    x = rng.normal(size=(6, 4))
    out, cache = net.forward(x)
    pi, n = softmax(out), len(x)
    v = rng.normal(size=net.theta.size)
    u = net.jvp(cache, v)
    fvp = net.vjp(cache, (pi * u - pi * (pi * u).sum(1, keepdims=True)) / n)

    def grad_kl(theta):                     # ∂KL/∂logits = π_θ − π_old，再反传到 θ
        logits, c = net.forward(x, theta)
        return net.vjp(c, (softmax(logits) - pi) / n)

    numeric = (grad_kl(net.theta + 1e-5 * v) - grad_kl(net.theta - 1e-5 * v)) / 2e-5
    np.testing.assert_allclose(fvp, numeric, rtol=1e-5, atol=1e-9)


def test_conjugate_gradient_matches_direct_solve():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(12, 12))
    A, b = m @ m.T + np.eye(12), rng.normal(size=12)
    calls = []
    x = conjugate_gradient(lambda v: calls.append(1) or A @ v, b, iters=12)
    np.testing.assert_allclose(x, np.linalg.solve(A, b), atol=1e-6)
    assert len(calls) <= 12                 # 只通过矩阵-向量积访问 A


def test_trpo_update_stays_inside_trust_region():
    rng = np.random.default_rng(0)
    actor, critic = MLP((4, 64, 64, 2), .01, rng), MLP((4, 64, 64, 1), 1., rng)
    actor.theta += rng.normal(scale=.05, size=actor.theta.size)
    n = 512
    obs = rng.normal(size=(n, 4))
    actions = (softmax(actor.forward(obs)[0]).cumsum(1) > rng.random((n, 1))).argmax(1)
    adv = rng.normal(size=n) + .5 * (2 * actions - 1) * obs[:, 2]      # 让动作 1 在 obs[2] > 0 时更好
    adv = (adv - adv.mean()) / adv.std()
    batch = {"obs": obs, "actions": actions, "adv": adv, "returns": rng.normal(size=n)}
    for max_kl in (.001, .01, .05):
        a = MLP((4, 64, 64, 2), .01, np.random.default_rng(1))
        a.theta = actor.theta.copy()
        old = log_softmax(a.forward(obs)[0])
        stats = trpo_update(a, critic, Adam(critic.theta.size, 3e-4), batch, Settings(max_kl=max_kl), rng)
        kl = categorical_kl(old, log_softmax(a.forward(obs)[0])).mean()
        assert stats["step_fraction"] > 0 and stats["surrogate_gain"] > 0
        assert kl <= max_kl + 1e-12 and abs(kl - stats["kl"]) < 1e-12
        assert kl > .3 * max_kl            # 信任域被有效利用，而不是只走了一小步


def test_natural_gradient_is_invariant_to_parameterization():
    trpo = [bandit_run("TRPO", scale)[0] for scale in (.5, 1., 2.)]
    vanilla = [bandit_run("vanilla PG", scale)[0] for scale in (.5, 1., 2.)]
    np.testing.assert_allclose(trpo[0], trpo[1], atol=1e-9)
    np.testing.assert_allclose(trpo[0], trpo[2], atol=1e-9)
    assert trpo[0][29] > .99 and vanilla[1][29] < .05   # TRPO 30 步内逃离平台；普通 PG 仍卡在原地
    assert abs(vanilla[0][-1] - vanilla[2][-1]) > .5    # 同一学习率，参数化不同结果天差地别


@pytest.mark.parametrize("algo", ["trpo", "ppo"])
def test_short_cartpole_training_improves(algo):
    result = run(Settings(algo=algo, steps=12288, eval_episodes=3), seed=0)
    returns = result["episodes"][:, 1]
    assert returns[-10:].mean() > 2 * returns[:10].mean()
    kls = [u["kl"] for u in result["updates"]]
    if algo == "trpo":
        assert max(kls) <= .01
