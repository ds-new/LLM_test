"""练习判题器：逐题对照参考答案，打印进度。

    python -m rl_algorithms_lab.exercises.check              # 全部
    python -m rl_algorithms_lab.exercises.check --stage 3    # 只看阶段 3
    python -m rl_algorithms_lab.exercises.check --only E6.3  # 只看一题，失败时打印详细信息
    python -m rl_algorithms_lab.exercises.check --solutions  # 用参考答案自检判题器
"""
import argparse
import importlib
import traceback

import numpy as np

from . import _solutions as ref

STAGES = {1: "MDP 与动态规划", 2: "MC 与 TD 预测", 3: "表格控制", 4: "DQN",
          5: "策略梯度", 6: "Actor-Critic、PPO 与 TRPO", 7: "LLM 场景的 RL"}


def close(actual, expected, what, atol=1e-6):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape:
        raise AssertionError(f"{what}: 形状应为 {expected.shape}，实际 {actual.shape}")
    if not np.allclose(actual, expected, atol=atol, rtol=1e-5):
        i = tuple(int(k) for k in np.unravel_index(np.argmax(np.abs(actual - expected)), expected.shape)) if expected.ndim else ()
        raise AssertionError(f"{what}: 在下标 {list(i)} 处期望 {expected[i]:.6g}，实际 {actual[i]:.6g}")


def random_mdp(seed, S=6, A=3):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(S), size=(S, A))
    R = rng.normal(size=(S, A, S))
    D = rng.random((S, A, S)) < .2
    return P, R, D, rng


# ---------------------------------------------------------------- 各题测试，f 为待测函数

def t_bellman_q(f):
    for seed in range(3):
        P, R, D, rng = random_mdp(seed)
        V = rng.normal(size=P.shape[0])
        close(f(P, R, D, V, .9), ref.bellman_q(P, R, D, V, .9), "Q")
    P[:] = 0; P[:, :, 0] = 1; R[:] = 1; D[:] = True
    close(f(P, R, D, V, .9), np.ones(P.shape[:2]), "全部终止时 Q 应等于即时奖励")


def t_policy_evaluation(f):
    for seed in range(3):
        P, R, D, rng = random_mdp(seed)
        pi = rng.dirichlet(np.ones(P.shape[1]), size=P.shape[0])
        S = P.shape[0]
        transition = np.einsum("sa,sat->st", pi, P * (1 - D))
        reward = np.einsum("sa,sat->s", pi, P * R)
        exact = np.linalg.solve(np.eye(S) - .9 * transition, reward)   # 线性方程组直接解
        close(f(P, R, D, pi, .9), exact, "V^π（与线性方程组解析解对比）", atol=1e-6)


def t_value_iteration(f):
    for seed in range(3):
        P, R, D, _ = random_mdp(seed)
        V, policy = f(P, R, D, .9)
        V_ref, _ = ref.value_iteration(P, R, D, .9)
        close(V, V_ref, "V*")
        Q = ref.bellman_q(P, R, D, V_ref, .9)
        policy = np.asarray(policy).astype(int)
        close(Q[np.arange(len(policy)), policy], Q.max(1), "策略应对 Q* 贪心")


def t_discounted_returns(f):
    close(f([1., 2., 3.], .5), [2.75, 3.5, 3.], "G")
    rng = np.random.default_rng(0)
    r = rng.normal(size=50)
    close(f(r, .97), ref.discounted_returns(r, .97), "G（随机序列）")
    close(f([5.], .9), [5.], "长度 1 的回合")


def t_first_visit_mc(f):
    episode = [(0, 1, 0.), (2, 0, 1.), (0, 1, 2.), (1, 1, 3.)]
    Q, N = np.zeros((4, 2)), np.zeros((4, 2), dtype=int)
    Q2, N2 = Q.copy(), N.copy()
    for _ in range(2):  # 调用两次，检验增量平均
        f(Q, N, episode, .5)
        ref.first_visit_mc_update(Q2, N2, episode, .5)
    close(N, N2, "访问计数 N（同一回合中重复出现的 (s,a) 只计一次）")
    close(Q, Q2, "Q（应使用第一次出现处的回报）")
    rng = np.random.default_rng(1)
    for _ in range(20):
        ep = [(int(s), int(a), float(r)) for s, a, r in
              zip(rng.integers(4, size=12), rng.integers(2, size=12), rng.normal(size=12))]
        f(Q, N, ep, .9)
        ref.first_visit_mc_update(Q2, N2, ep, .9)
    close(Q, Q2, "Q（随机回合累积）")


def t_td0(f):
    V, V2 = np.array([0., 1., 2.]), np.array([0., 1., 2.])
    for args in [(0, 1., 1, False), (1, -1., 2, True), (2, .5, 0, False)]:
        f(V, *args, .5, .9); ref.td0_update(V2, *args, .5, .9)
        close(V, V2, f"TD(0) 之后的 V，参数 {args}")


def t_eps_probs(f):
    close(f([1., 3., 2.], .3), [.1, .8, .1], "单一最优")
    close(f([3., 3., 1., 0.], .2), [.45, .45, .05, .05], "并列最优应平分 1-ε")
    close(f([0., 0.], 0.), [.5, .5], "ε=0 且全部并列")


def t_sarsa(f):
    close(f(1., 4., False, .5), 3., "非终止"); close(f(1., 4., True, .5), 1., "终止不 bootstrap")


def t_qlearning(f):
    close(f(1., np.array([1., 4., 2.]), False, .5), 3., "取 max"); close(f(1., np.array([1., 4.]), True, .5), 1., "终止")


def t_expected_sarsa(f):
    row = np.array([1., 4., 2.])
    close(f(0., row, .3, False, 1.), ref.expected_sarsa_target(0., row, .3, False, 1.), "期望")
    close(f(1., row, 0., False, .5), 3., "ε=0 时应退化为 Q-learning")
    close(f(1., row, .3, True, .5), 1., "终止")


def t_double_q(f):
    close(f(1., np.array([0., 5., 1.]), np.array([10., 2., 30.]), False, .5), 2., "用 select 表选 a*，用 eval 表估值")
    close(f(1., np.array([0., 5.]), np.array([1., 2.]), True, .5), 1., "终止")


def t_dqn_targets(f):
    rng = np.random.default_rng(0)
    r, done, q = rng.normal(size=8), rng.random(8) < .3, rng.normal(size=(8, 3))
    close(f(r, done, q, .9), ref.dqn_targets(r, done, q, .9), "y")


def t_double_dqn(f):
    rng = np.random.default_rng(1)
    r, done = rng.normal(size=8), rng.random(8) < .3
    q_online, q_target = rng.normal(size=(8, 4)), rng.normal(size=(8, 4))
    close(f(r, done, q_online, q_target, .9), ref.double_dqn_targets(r, done, q_online, q_target, .9), "y")


def t_huber(f):
    pred, target = np.array([0., 0., 0., 0.]), np.array([.5, -.5, 2., -3.])
    close(f(pred, target), ref.huber_loss(pred, target), "Huber, δ=1")
    close(f(pred, target, 2.), ref.huber_loss(pred, target, 2.), "Huber, δ=2")


def numerical_grad(fn, x, h=1e-6):
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[i] += h; down[i] -= h
        grad[i] = (fn(up) - fn(down)) / (2 * h)
    return grad


def t_logprob_grad(f):
    rng = np.random.default_rng(0)
    for _ in range(3):
        logits, a = rng.normal(size=5) * 3, int(rng.integers(5))
        expected = numerical_grad(lambda z: np.log(ref.softmax(z)[a]), logits)
        close(f(logits, a), expected, "与数值梯度对比", atol=1e-5)
    close(f(np.array([1000., 0.]), 1), [-1., 1.], "大 logits 时需数值稳定")


def t_reinforce_grad(f):
    rng = np.random.default_rng(0)
    logits, actions, G = rng.normal(size=(6, 3)), rng.integers(3, size=6), rng.normal(size=6)
    close(f(logits, actions, G), ref.reinforce_grad(logits, actions, G), "无 baseline")
    close(f(logits, actions, G, .7), ref.reinforce_grad(logits, actions, G, .7), "有 baseline")


def t_gae(f):
    rng = np.random.default_rng(0)
    T = 12
    r, v, nv = rng.normal(size=T), rng.normal(size=T), rng.normal(size=T)
    term = np.zeros(T, bool); trunc = np.zeros(T, bool)
    term[4], trunc[8] = True, True
    for lam in (0., .95, 1.):
        adv, ret = f(r, v, nv, term, trunc, .99, lam)
        adv2, ret2 = ref.gae(r, v, nv, term, trunc, .99, lam)
        close(adv, adv2, f"advantages（λ={lam}，第 4 步 terminated、第 8 步 truncated）")
        close(ret, ret2, f"returns（λ={lam}）")


def t_ppo_obj(f):
    rng = np.random.default_rng(0)
    new, old, adv = rng.normal(size=20) * .3, rng.normal(size=20) * .3, rng.normal(size=20)
    close(f(new, old, adv, .2), ref.ppo_clip_objective(new, old, adv, .2), "目标值")


def t_ppo_grad(f):
    rng = np.random.default_rng(0)
    old, adv = rng.normal(size=30) * .3, rng.normal(size=30)
    new = old + rng.choice([-.6, -.1, .1, .6], size=30)  # 远离裁剪边界，数值梯度才可靠
    expected = numerical_grad(lambda x: ref.ppo_clip_objective(x, old, adv, .2), new)
    close(f(new, old, adv, .2), expected, "与数值梯度对比", atol=1e-5)


def t_cg(f):
    rng = np.random.default_rng(0)
    m = rng.normal(size=(8, 8))
    A, b = m @ m.T + np.eye(8), rng.normal(size=8)
    calls = []
    x = f(lambda v: calls.append(1) or A @ v, b, iters=8)
    close(x, np.linalg.solve(A, b), "8 维对称正定系统，8 步应精确求解", atol=1e-6)
    if len(calls) > 8:
        raise AssertionError(f"Avp 被调用了 {len(calls)} 次；CG 每步只需要一次矩阵-向量积")
    m = rng.normal(size=(40, 40))
    A, b = m @ m.T + .1 * np.eye(40), rng.normal(size=40)
    close(f(lambda v: A @ v, b, iters=5), ref.conjugate_gradient(lambda v: A @ v, b, iters=5),
          "40 维、只迭代 5 步的近似解（应与标准 CG 一致）", atol=1e-6)
    close(f(lambda v: A @ v, np.zeros(40), iters=5), np.zeros(40), "b = 0 时解为 0（rᵀr < tol 要提前停止）")


def t_softmax_fvp(f):
    rng = np.random.default_rng(0)
    p, v = ref.softmax(rng.normal(size=(4, 5))), rng.normal(size=(4, 5))
    z = np.log(p)
    # ∂/∂z Σ_行 KL(p ‖ softmax(z)) = softmax(z) − p；再对 z 求一次方向导数就是 Hessian-向量积
    numeric = (ref.softmax(z + 1e-5 * v) - ref.softmax(z - 1e-5 * v)) / 2e-5
    close(f(p, v), numeric, "与 KL 对 logits 的数值 Hessian-向量积对比", atol=1e-6)
    close(f(p, np.ones((4, 5))), np.zeros((4, 5)), "logits 整体平移不改变分布：F·1 应为 0")


def t_trpo_step(f):
    rng = np.random.default_rng(0)
    m = rng.normal(size=(6, 6))
    F, g = m @ m.T + .5 * np.eye(6), rng.normal(size=6)
    step = f(g, lambda v: F @ v, .01, cg_iters=6)
    close(.5 * step @ F @ step, .01, "二次近似的 KL：½ΔᵀFΔ 应恰好等于 δ")
    direction = np.linalg.solve(F, g)
    close(step / np.linalg.norm(step), direction / np.linalg.norm(direction), "方向应为 F⁻¹g（自然梯度）")
    close(f(10 * g, lambda v: F @ v, .01, cg_iters=6), step, "g 整体放大 10 倍，TRPO 的步子不变")


def t_line_search(f):
    theta, step = np.zeros(2), np.array([1., 0.])
    kl = lambda t: .5 * t[0] ** 2                         # δ = 0.1 时允许 |t₀| ≤ 0.447
    new, fraction = f(theta, step, lambda t: t[0], kl, .1)
    close(fraction, .8 ** 4, "第一个满足 KL ≤ δ 的比例是 0.8⁴ ≈ 0.41")
    close(new, .8 ** 4 * step, "返回的参数 θ + 比例·Δ")
    close(f(theta, .1 * step, lambda t: t[0], kl, .1)[1], 1., "满步长已满足约束时应直接接受")
    new, fraction = f(theta, step, lambda t: -t[0], kl, .1)
    close(fraction, 0., "目标始终变差时应整步拒绝，比例 = 0")
    close(new, theta, "拒绝时参数不变")
    fraction = f(theta, step, lambda t: t[0] - 2 * t[0] ** 2, lambda t: 0., .1)[1]
    close(fraction, .8 ** 4, "KL 没问题但步子太大让目标变差时，也要回退")


def t_grpo(f):
    close(f([1., 0., 0., 1.]), ref.grpo_advantages([1., 0., 0., 1.]), "0/1 奖励")
    close(f([1., 1., 1.]), [0., 0., 0.], "全对的组优势应为 0")
    try:
        f([1.])
    except ValueError:
        pass
    else:
        raise AssertionError("组大小为 1 时应抛 ValueError")


def t_rloo(f):
    close(f([1., 0., 0., 1.]), [2/3, -2/3, -2/3, 2/3], "0/1 奖励")
    close(f([3., 5.]), [-2., 2.], "G=2")


def t_kl(f):
    rng = np.random.default_rng(0)
    logp, logp_ref = -rng.random(10) * 3, -rng.random(10) * 3
    for got, want, name in zip(f(logp, logp_ref), ref.kl_estimators(logp, logp_ref), ("k1", "k2", "k3")):
        close(got, want, name)
    # 无偏性：从 π 采样时 k1 与 k3 的均值都应接近真实 KL
    p, q = np.array([.6, .3, .1]), np.array([.2, .5, .3])
    samples = np.random.default_rng(1).choice(3, size=200000, p=p)
    k1, _, k3 = f(np.log(p[samples]), np.log(q[samples]))
    true_kl = float(np.sum(p * np.log(p / q)))
    close(np.mean(k1), true_kl, "k1 的蒙特卡洛均值 ≈ KL", atol=1e-2)
    close(np.mean(k3), true_kl, "k3 的蒙特卡洛均值 ≈ KL", atol=1e-2)


def t_aggregate(f):
    loss = np.array([[1., 1., 1., 1.], [4., 0., 0., 0.]])
    mask = np.array([[1, 1, 1, 1], [1, 0, 0, 0]])
    close(f(loss, mask, "token-mean"), 8 / 5, "token-mean")
    close(f(loss, mask, "seq-mean-token-mean"), 2.5, "seq-mean-token-mean")
    close(f(loss, mask, "seq-mean-token-sum"), 4., "seq-mean-token-sum")


EXERCISES = [
    ("E1.1", 1, "tabular", "bellman_q", "Bellman 备份 Q(s,a)", t_bellman_q),
    ("E1.2", 1, "tabular", "policy_evaluation", "迭代策略评估", t_policy_evaluation),
    ("E1.3", 1, "tabular", "value_iteration", "价值迭代", t_value_iteration),
    ("E2.1", 2, "tabular", "discounted_returns", "折扣回报 G_t", t_discounted_returns),
    ("E2.2", 2, "tabular", "first_visit_mc_update", "首次访问 MC", t_first_visit_mc),
    ("E2.3", 2, "tabular", "td0_update", "TD(0) 更新", t_td0),
    ("E3.1", 3, "tabular", "epsilon_greedy_probs", "ε-greedy 概率", t_eps_probs),
    ("E3.2", 3, "tabular", "sarsa_target", "SARSA 目标", t_sarsa),
    ("E3.3", 3, "tabular", "q_learning_target", "Q-learning 目标", t_qlearning),
    ("E3.4", 3, "tabular", "expected_sarsa_target", "Expected SARSA 目标", t_expected_sarsa),
    ("E3.5", 3, "tabular", "double_q_target", "Double Q-learning 目标", t_double_q),
    ("E4.1", 4, "deep", "dqn_targets", "DQN 目标", t_dqn_targets),
    ("E4.2", 4, "deep", "double_dqn_targets", "Double DQN 目标", t_double_dqn),
    ("E4.3", 4, "deep", "huber_loss", "Huber 损失", t_huber),
    ("E5.1", 5, "deep", "softmax_logprob_grad", "∇ log softmax", t_logprob_grad),
    ("E5.2", 5, "deep", "reinforce_grad", "REINFORCE 梯度", t_reinforce_grad),
    ("E6.1", 6, "deep", "gae", "GAE（含终止/截断）", t_gae),
    ("E6.2", 6, "deep", "ppo_clip_objective", "PPO-Clip 目标", t_ppo_obj),
    ("E6.3", 6, "deep", "ppo_clip_grad", "PPO-Clip 梯度", t_ppo_grad),
    ("E6.4", 6, "deep", "conjugate_gradient", "共轭梯度（只用 Av）", t_cg),
    ("E6.5", 6, "deep", "softmax_fvp", "Fisher-向量积 = KL 的 Hessian", t_softmax_fvp),
    ("E6.6", 6, "deep", "trpo_full_step", "TRPO 满步长 √(2δ/xᵀFx)·x", t_trpo_step),
    ("E6.7", 6, "deep", "backtracking_line_search", "回溯线搜索", t_line_search),
    ("E7.1", 7, "llm", "grpo_advantages", "GRPO 组内优势", t_grpo),
    ("E7.2", 7, "llm", "rloo_advantages", "RLOO 优势", t_rloo),
    ("E7.3", 7, "llm", "kl_estimators", "KL 估计器 k1/k2/k3", t_kl),
    ("E7.4", 7, "llm", "aggregate_loss", "损失聚合方式", t_aggregate),
]


def run(stage=None, only=None, solutions=False, verbose=False):
    results = []
    for ex_id, ex_stage, module_name, func_name, title, test in EXERCISES:
        if (stage and ex_stage != stage) or (only and ex_id != only):
            continue
        module = ref if solutions else importlib.import_module(f".{module_name}", __package__)
        try:
            test(getattr(module, func_name))
            status, detail = "pass", ""
        except NotImplementedError:
            status, detail = "todo", ""
        except Exception as error:  # noqa: BLE001 - 判题需要捕获所有错误
            status = "fail"
            detail = f"{type(error).__name__}: {error}"
            if verbose:
                detail += "\n" + traceback.format_exc()
        results.append((ex_id, ex_stage, module_name, func_name, title, status, detail))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=int, choices=sorted(STAGES))
    parser.add_argument("--only")
    parser.add_argument("--solutions", action="store_true", help="用参考答案运行，检验判题器本身")
    args = parser.parse_args()
    results = run(args.stage, args.only, args.solutions, verbose=bool(args.only))
    icons = {"pass": "✅", "fail": "❌", "todo": "⬜"}
    current = None
    for ex_id, ex_stage, module_name, func_name, title, status, detail in results:
        if ex_stage != current:
            current = ex_stage
            print(f"\n阶段 {ex_stage}：{STAGES[ex_stage]}")
        print(f"  {icons[status]} {ex_id:5s} {module_name}.py::{func_name:<24s} {title}")
        if detail:
            print("        " + detail.replace("\n", "\n        "))
    done = sum(row[5] == "pass" for row in results)
    print(f"\n进度：{done}/{len(results)} 通过")
    todo = next((row for row in results if row[5] != "pass"), None)
    if todo:
        print(f"下一题：{todo[0]} {todo[4]} → 打开 exercises/{todo[2]}.py 找到 {todo[3]}")
    return 0 if done == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
