"""实验 6：TRPO vs PPO——"信任域"到底约束了什么。

    python -m rl_algorithms_lab.experiments.trpo_vs_ppo                         # 3 个种子，1–2 分钟
    python -m rl_algorithms_lab.experiments.trpo_vs_ppo --seeds 0 1 2 3 4
    python -m rl_algorithms_lab.experiments.trpo_vs_ppo --max-kl 0.01 0.03      # 比较两个信任域半径
    python -m rl_algorithms_lab.experiments.trpo_vs_ppo --trpo-critic-epochs 40 # critic 与 PPO-40 同等训练量

第一部分（精确梯度，无采样噪声）：3 臂老虎机 + softmax 策略，从"几乎只选次优臂"出发。
  - 普通策略梯度沿**参数空间**最陡方向走：π(最优臂) 很小时梯度 ∝ π(最优臂)，陷入长平台；
    把 logits 换个尺度 z = c·θ，同样的学习率下速度完全不同——步长依赖参数化。
  - TRPO 沿 **KL 度量**下的最陡方向（自然梯度）走，每步 KL(π_old‖π_new) ≈ δ：
    很快逃离平台，而且三种参数化下的曲线完全重合。
第二部分（CartPole，纯 numpy 从零实现；动力学与 gymnasium CartPole-v1 逐位一致，见 tests/test_trpo.py；
          超参与 algorithms/ppo.py、algorithms/trpo.py 一致）：
  - TRPO：每批 1024 步数据只做**一次**约束更新：共轭梯度求 F⁻¹g → 缩放到 ½ΔᵀFΔ = δ → 回溯线搜索
    直到"KL ≤ δ 且替代目标变好"。KL 上界是硬保证。
  - PPO：同一批数据做 10 轮 minibatch Adam；clip 只让 ratio 越界的样本梯度为 0，**不直接约束 KL**。
  - 两者的 critic、GAE、网络结构与初始化完全相同，差别只在策略更新这一步。
先预测再跑：谁的样本效率更高？每次更新的真实 KL 谁更稳定？PPO 的 epoch 从 10 加到 40 会怎样？
"""
import argparse
import time
from dataclasses import dataclass

import numpy as np

from ._common import plt, save

# ---------------------------------------------------------------- 共用的小工具


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def categorical_kl(logp_old, logp_new):
    """逐状态的精确 KL(π_old‖π_new)，输入是 [N, A] 的 log 概率。"""
    return (np.exp(logp_old) * (logp_old - logp_new)).sum(-1)


def conjugate_gradient(Avp, b, iters=10, tol=1e-10):
    """只用矩阵-向量积 Avp(v) 求解 A x = b（A 对称正定）。TRPO 里 A 是 Fisher 矩阵，从不显式构造。

    第 k 步的 x 是 Krylov 子空间 span{b, Ab, …, A^(k-1) b} 中让 ½xᵀAx − bᵀx 最小的点；
    n 维问题最多 n 步精确收敛，实践中 10 步就足够好。
    """
    x = np.zeros_like(b)
    r = b.copy()                 # 残差 b − A x（x = 0）
    p = r.copy()                 # 搜索方向，彼此 A-共轭
    rr = r @ r
    for _ in range(iters):
        if rr < tol:
            break
        Ap = Avp(p)
        pAp = p @ Ap
        if pAp <= 0:                 # 只有 A 不正定时才会发生（例如把阻尼设成 0）；停在当前解
            break
        alpha = rr / pAp
        x += alpha * p
        r -= alpha * Ap
        rr_new = r @ r
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x


# ---------------------------------------------------------------- 第一部分：老虎机上的自然梯度

MU = np.array([.8, 0., 1.])          # 臂 2 最优（1.0），臂 0 次优（0.8）
THETA0 = np.array([4., 0., 0.])      # 初始几乎只选臂 0：π ≈ (0.96, 0.02, 0.02)


def bandit_run(method, scale, iterations=150, lr=1., max_kl=.01, backtrack=.8):
    """logits z = scale·θ，目标 J(θ) = Σ_a π_a μ_a，用精确梯度更新。返回每步后的 π(最优臂) 与 KL。"""
    theta = THETA0 / scale
    best, kls = [], []
    for _ in range(iterations):
        pi = softmax(scale * theta)
        g = scale * pi * (MU - pi @ MU)                  # ∂J/∂θ = scale · ∂J/∂z，∂J/∂z = π ⊙ (μ − J)
        if method == "vanilla PG":
            step = lr * g
        else:
            # Fisher（= KL 在 θ_old 处的 Hessian）：F_θ = scale² (diag π − ππᵀ)。logits 整体平移不改变 π，
            # 所以 F 奇异，这里取伪逆的最小范数解；CartPole 里用的是"阻尼 + 共轭梯度"。
            F = scale ** 2 * (np.diag(pi) - np.outer(pi, pi))
            x = np.linalg.pinv(F, rcond=1e-12) @ g
            shs = float(x @ F @ x)                       # = gᵀF⁺g，策略几乎确定时趋于 0
            step = np.sqrt(2 * max_kl / shs) * x if shs > 1e-14 else 0 * x   # 二次近似下 ½ΔᵀFΔ = δ
            J_old = pi @ MU
            for k in range(10):                          # 回溯线搜索：真实 KL ≤ δ 且目标变好
                trial = softmax(scale * (theta + backtrack ** k * step))
                if np.sum(pi * np.log(pi / trial)) <= max_kl and trial @ MU > J_old:
                    step = backtrack ** k * step
                    break
            else:
                step = 0 * step
        new = softmax(scale * (theta + step))
        kls.append(float(np.sum(pi * np.log(pi / new))))
        best.append(float(new[-1]))
        theta = theta + step
    return np.array(best), np.array(kls)


# ---------------------------------------------------------------- 第二部分：CartPole 上的 TRPO 与 PPO

class CartPole:
    """与 gymnasium CartPole-v1 相同的动力学、终止条件、初始分布与 500 步时间上限（纯 numpy 版）。"""
    gravity, masscart, masspole, length, force_mag, tau = 9.8, 1., .1, .5, 10., .02
    theta_limit, x_limit, max_steps = 12 * 2 * np.pi / 360, 2.4, 500

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.rng.uniform(-.05, .05, size=4)
        self.t = 0
        return self.state.astype(np.float32)

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        cos, sin = np.cos(theta), np.sin(theta)
        total_mass = self.masscart + self.masspole
        pole_mass_length = self.masspole * self.length
        temp = (force + pole_mass_length * theta_dot ** 2 * sin) / total_mass
        theta_acc = (self.gravity * sin - cos * temp) / (
            self.length * (4 / 3 - self.masspole * cos ** 2 / total_mass))
        x_acc = temp - pole_mass_length * theta_acc * cos / total_mass
        self.state = np.array([x + self.tau * x_dot, x_dot + self.tau * x_acc,          # 显式欧拉，与官方一致
                               theta + self.tau * theta_dot, theta_dot + self.tau * theta_acc])
        self.t += 1
        terminated = bool(abs(self.state[0]) > self.x_limit or abs(self.state[2]) > self.theta_limit)
        truncated = self.t >= self.max_steps                                            # TimeLimit 包装器
        return self.state.astype(np.float32), 1., terminated, truncated


def orthogonal(n_in, n_out, gain, rng):
    """与 torch.nn.init.orthogonal_ 相同：对高斯矩阵做 QR，返回 [n_in, n_out]（供 x @ W 使用）。"""
    a = rng.normal(size=(n_out, n_in))
    transpose = n_out < n_in
    q, r = np.linalg.qr(a.T if transpose else a)
    q *= np.sign(np.diag(r))
    return gain * (q.T if transpose else q).T


def torch_default_init(n_in, n_out, rng):
    """与 torch.nn.Linear 的默认初始化相同：权重和偏置都 ~ U(−1/√fan_in, 1/√fan_in)。"""
    bound = 1 / np.sqrt(n_in)
    return rng.uniform(-bound, bound, size=(n_in, n_out)), rng.uniform(-bound, bound, size=n_out)


class MLP:
    """两个隐藏层的全连接网络；全部参数放在一个扁平向量 theta 里，TRPO 的向量运算直接作用在它上面。

    默认（tanh + 正交初始化）与 models.ActorCritic 相同：隐藏层 gain=√2，actor 输出层 gain=0.01，critic 输出层 gain=1。
    activation="relu"、init="torch" 对应 models.mlp 给 DQN 用的 ReLU 网络与 PyTorch 默认初始化。
    """

    def __init__(self, sizes, out_gain=1., rng=None, activation="tanh", init="orthogonal"):
        self.activation = activation
        self.shapes, chunks = [], []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            if init == "orthogonal":
                gain = out_gain if i == len(sizes) - 2 else np.sqrt(2)
                weight, bias = orthogonal(n_in, n_out, gain, rng), np.zeros(n_out)
            else:
                weight, bias = torch_default_init(n_in, n_out, rng)
            chunks += [weight.ravel(), bias]
            self.shapes += [(n_in, n_out), (n_out,)]
        self.theta = np.concatenate(chunks)

    def act(self, z):
        return np.tanh(z) if self.activation == "tanh" else np.maximum(z, 0.)

    def act_grad(self, h):
        """激活函数的导数，用激活后的值表示：tanh' = 1 − h²，ReLU' = [h > 0]。"""
        return 1 - h ** 2 if self.activation == "tanh" else (h > 0).astype(h.dtype)

    def unpack(self, flat):
        out, i = [], 0
        for shape in self.shapes:
            n = int(np.prod(shape))
            out.append(flat[i:i + n].reshape(shape))
            i += n
        return out

    def forward(self, x, theta=None):
        theta = self.theta if theta is None else theta
        W1, b1, W2, b2, W3, b3 = self.unpack(theta)
        h1 = self.act(x @ W1 + b1)
        h2 = self.act(h1 @ W2 + b2)
        return h2 @ W3 + b3, (x, h1, h2, theta)

    def vjp(self, cache, d_out):
        """反向传播（向量-雅可比积）：给定 ∂L/∂out [N, out]，返回 ∂L/∂θ = Jᵀ d_out。"""
        x, h1, h2, theta = cache
        _, _, W2, _, W3, _ = self.unpack(theta)
        d2 = d_out @ W3.T * self.act_grad(h2)
        d1 = d2 @ W2.T * self.act_grad(h1)
        return np.concatenate([(x.T @ d1).ravel(), d1.sum(0), (h1.T @ d2).ravel(), d2.sum(0),
                               (h2.T @ d_out).ravel(), d_out.sum(0)])

    def jvp(self, cache, v):
        """前向模式（雅可比-向量积）：给定参数方向 v，返回 J v = ∂out/∂θ · v [N, out]。"""
        x, h1, h2, theta = cache
        _, _, W2, _, W3, _ = self.unpack(theta)
        dW1, db1, dW2, db2, dW3, db3 = self.unpack(v)
        t1 = self.act_grad(h1) * (x @ dW1 + db1)
        t2 = self.act_grad(h2) * (h1 @ dW2 + t1 @ W2 + db2)
        return h2 @ dW3 + t2 @ W3 + db3


class Adam:
    """与 torch.optim.Adam 相同的更新（含偏差修正），原地修改扁平参数向量。"""

    def __init__(self, size, lr, eps=1e-5, betas=(.9, .999)):
        self.lr, self.eps, self.betas = lr, eps, betas
        self.m, self.v, self.t = np.zeros(size), np.zeros(size), 0

    def step(self, params, grad):
        self.t += 1
        b1, b2 = self.betas
        self.m = b1 * self.m + (1 - b1) * grad
        self.v = b2 * self.v + (1 - b2) * grad ** 2
        params -= self.lr * (self.m / (1 - b1 ** self.t)) / (np.sqrt(self.v / (1 - b2 ** self.t)) + self.eps)


def clip_by_global_norm(grads, max_norm):
    """与 torch.nn.utils.clip_grad_norm_ 相同：几个梯度向量一起按总范数缩放。"""
    total = np.sqrt(sum(float(g @ g) for g in grads))
    scale = min(1., max_norm / (total + 1e-6))
    return [g * scale for g in grads]


def gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    """与 algorithms/ppo.py::compute_gae 相同：terminated 不 bootstrap；任一种结束都切断递推。"""
    adv, last = np.zeros(len(rewards)), 0.
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (not terminated[t]) * next_values[t] - values[t]
        last = delta + gamma * lam * (not (terminated[t] or truncated[t])) * last
        adv[t] = last
    return adv, adv + values


@dataclass
class Settings:
    algo: str = "trpo"            # trpo / ppo
    steps: int = 60000
    rollout_steps: int = 1024
    gamma: float = .99
    gae_lambda: float = .95
    lr: float = 3e-4              # PPO：actor+critic 共用；TRPO：只用于 critic
    batch_size: int = 64
    update_epochs: int = 10       # PPO 的策略+价值更新轮数；TRPO 只用于 critic
    clip_ratio: float = .2
    entropy_coef: float = .01
    max_kl: float = .01           # TRPO 信任域半径 δ
    cg_iters: int = 10
    cg_damping: float = .1
    backtrack_coef: float = .8
    backtrack_steps: int = 10
    eval_episodes: int = 10


def fit_critic(critic, optimizer, obs, returns, s, rng):
    """TRPO 的 critic：与 PPO 中价值项相同的 0.5·MSE、minibatch、梯度范数上限 0.5，只是单独优化。返回各 minibatch 的损失。"""
    losses = []
    for _ in range(s.update_epochs):
        index = rng.permutation(len(obs))
        for start in range(0, len(obs), s.batch_size):
            b = index[start:start + s.batch_size]
            v, cache = critic.forward(obs[b])
            losses.append(.5 * float(((v[:, 0] - returns[b]) ** 2).mean()))
            grad = critic.vjp(cache, (v - returns[b, None]) / len(b))
            optimizer.step(critic.theta, clip_by_global_norm([grad], .5)[0])
    return losses


def trpo_update(actor, critic, critic_opt, batch, s, rng):
    obs, actions, adv, returns = batch["obs"], batch["actions"], batch["adv"], batch["returns"]
    n = len(actions)
    logits, cache = actor.forward(obs)
    logp_old = log_softmax(logits)
    pi = np.exp(logp_old)
    onehot = np.eye(pi.shape[1])[actions]
    # 1) 替代目标 L(θ) = mean(π_θ(a|s)/π_old(a|s) · A) 在 θ_old 处的梯度（ratio = 1）：就是策略梯度。
    g = actor.vjp(cache, (onehot - pi) * adv[:, None] / n)

    # 2) Fisher-向量积：F v = Jᵀ (diag π − ππᵀ) J v / N + λv。diag π − ππᵀ 是 KL 对 logits 的 Hessian。
    def fvp(v):
        u = actor.jvp(cache, v)
        return actor.vjp(cache, (pi * u - pi * (pi * u).sum(1, keepdims=True)) / n) + s.cg_damping * v

    # 3) 共轭梯度求 x ≈ F⁻¹g，再缩放到二次近似的信任域边界：½ΔᵀFΔ = δ。
    x = conjugate_gradient(fvp, g, s.cg_iters)
    full_step = np.sqrt(2 * s.max_kl / max(float(x @ fvp(x)), 1e-12)) * x
    expected_gain = float(g @ full_step)
    # 4) 回溯线搜索：二次近似可能低估 KL、一阶近似可能高估收益，所以要用真实的 KL 与替代目标检验。
    theta_old, surr_old = actor.theta.copy(), float(adv.mean())
    rows = np.arange(n)
    for k in range(s.backtrack_steps):
        trial = theta_old + s.backtrack_coef ** k * full_step
        logp_new = log_softmax(actor.forward(obs, trial)[0])
        kl = float(categorical_kl(logp_old, logp_new).mean())
        surr = float((np.exp(logp_new[rows, actions] - logp_old[rows, actions]) * adv).mean())
        if kl <= s.max_kl and surr > surr_old:
            actor.theta = trial
            fraction = s.backtrack_coef ** k
            break
    else:                                                       # 全部失败：本批不更新策略
        kl, surr, fraction, k = 0., surr_old, 0., s.backtrack_steps
    critic_losses = fit_critic(critic, critic_opt, obs, returns, s, rng)
    logp_new = log_softmax(actor.forward(obs)[0])
    return {"kl": kl, "step_fraction": fraction, "backtracks": k, "surrogate_gain": surr - surr_old,
            "expected_gain": expected_gain, "loss": float(np.mean(critic_losses)),     # loss = critic 的 0.5·MSE
            "entropy": float(-(np.exp(logp_new) * logp_new).sum(1).mean())}


def ppo_update(actor, critic, opt_actor, opt_critic, batch, s, rng):
    """与 algorithms/ppo.py 相同的损失：policy_loss + 0.5·value_loss − c·entropy，全局梯度范数上限 0.5。"""
    obs, actions, adv, returns = batch["obs"], batch["actions"], batch["adv"], batch["returns"]
    n = len(actions)
    logp_old_all = log_softmax(actor.forward(obs)[0])
    logp_old = logp_old_all[np.arange(n), actions]
    eye = np.eye(logp_old_all.shape[1])
    log = {key: [] for key in ("clip_frac", "policy_loss", "value_loss", "entropy", "loss", "approx_kl")}
    for _ in range(s.update_epochs):
        index = rng.permutation(n)
        for start in range(0, n, s.batch_size):
            b = index[start:start + s.batch_size]
            m = len(b)
            logits, cache_a = actor.forward(obs[b])
            lsm = log_softmax(logits)
            p = np.exp(lsm)
            log_ratio = lsm[np.arange(m), actions[b]] - logp_old[b]
            ratio = np.exp(log_ratio)
            a = adv[b]
            clipped = ((a > 0) & (ratio > 1 + s.clip_ratio)) | ((a < 0) & (ratio < 1 - s.clip_ratio))
            d_logp = np.where(clipped, 0., -ratio * a) / m                  # ∂policy_loss/∂log π(a|s)（E6.3）
            entropy = -(p * lsm).sum(1, keepdims=True)
            d_logits = d_logp[:, None] * (eye[actions[b]] - p) + s.entropy_coef * p * (lsm + entropy) / m
            v, cache_c = critic.forward(obs[b])
            g_actor, g_critic = clip_by_global_norm(
                [actor.vjp(cache_a, d_logits), critic.vjp(cache_c, (v - returns[b, None]) / m)], .5)
            opt_actor.step(actor.theta, g_actor)                            # 两个 Adam 逐元素独立，
            opt_critic.step(critic.theta, g_critic)                         # 等价于对拼接参数用一个 Adam
            # 损失各项（更新前的数值），与 algorithms/ppo.py 记录的一致
            policy_loss = -float(np.minimum(ratio * a, np.clip(ratio, 1 - s.clip_ratio, 1 + s.clip_ratio) * a).mean())
            value_loss = float(((v[:, 0] - returns[b]) ** 2).mean())
            for key, value in (("clip_frac", clipped.mean()), ("policy_loss", policy_loss), ("value_loss", value_loss),
                               ("entropy", entropy.mean()),
                               ("loss", policy_loss + .5 * value_loss - s.entropy_coef * entropy.mean()),
                               ("approx_kl", ((ratio - 1) - log_ratio).mean())):
                log[key].append(float(value))
    kl = float(categorical_kl(logp_old_all, log_softmax(actor.forward(obs)[0])).mean())
    return {"kl": kl, **{key: float(np.mean(values)) for key, values in log.items()}}


def greedy_eval(actor, seed, episodes):
    env, returns = CartPole(0), []
    for k in range(episodes):
        obs, done, total = env.reset(seed=1_000_000 + seed * 10_000 + k), False, 0.   # 与 evaluate.py 相同的种子约定
        while not done:
            obs, reward, terminated, truncated = env.step(int(actor.forward(obs[None])[0][0].argmax()))
            total += reward
            done = terminated or truncated
        returns.append(total)
    return float(np.mean(returns))


def run(s, seed):
    rng = np.random.default_rng(seed)
    env = CartPole(seed)
    actor = MLP((4, 64, 64, 2), .01, rng)
    critic = MLP((4, 64, 64, 1), 1., rng)
    opt_actor = Adam(actor.theta.size, s.lr)
    opt_critic = Adam(critic.theta.size, s.lr)
    obs, steps, episode_return = env.reset(), 0, 0.
    episodes, updates = [], []          # (结束时的环境步数, 回报)；每次更新的统计量
    started = time.perf_counter()
    while steps < s.steps:
        rows = {k: [] for k in ("obs", "actions", "rewards", "next_obs", "terminated", "truncated")}
        for _ in range(min(s.rollout_steps, s.steps - steps)):
            p = softmax(actor.forward(obs[None])[0][0])
            action = int((p.cumsum() > rng.random()).argmax())
            next_obs, reward, terminated, truncated = env.step(action)
            for key, item in zip(rows, (obs, action, reward, next_obs, terminated, truncated)):
                rows[key].append(item)
            steps += 1
            episode_return += reward
            obs = next_obs
            if terminated or truncated:
                episodes.append((steps, episode_return))
                obs, episode_return = env.reset(), 0.
        batch = {k: np.asarray(v) for k, v in rows.items()}
        values = critic.forward(batch["obs"])[0][:, 0]
        next_values = critic.forward(batch["next_obs"])[0][:, 0]
        adv, batch["returns"] = gae(batch["rewards"], values, next_values, batch["terminated"],
                                    batch["truncated"], s.gamma, s.gae_lambda)
        batch["adv"] = (adv - adv.mean()) / max(float(adv.std()), 1e-8)
        if s.algo == "trpo":
            stats = trpo_update(actor, critic, opt_critic, batch, s, rng)
        else:
            stats = ppo_update(actor, critic, opt_actor, opt_critic, batch, s, rng)
        stats["step"] = steps
        updates.append(stats)
    seconds = time.perf_counter() - started
    return {"episodes": np.asarray(episodes), "updates": updates, "seconds": seconds,
            "eval": greedy_eval(actor, seed, s.eval_episodes)}


def curve_on_grid(episodes, grid, window=20):
    """把"回合结束步数 → 回报"变成固定步数网格上的滑动平均（最近 window 个回合），便于跨种子平均。"""
    ends, returns = episodes[:, 0], episodes[:, 1]
    out = np.full(len(grid), np.nan)
    for i, step in enumerate(grid):
        done = returns[ends <= step]
        if len(done):
            out[i] = done[-window:].mean()
    return out


def first_step_reaching(episodes, threshold=475., window=20):
    ends, returns = episodes[:, 0], episodes[:, 1]
    for i in range(window - 1, len(returns)):
        if returns[i - window + 1:i + 1].mean() >= threshold:
            return int(ends[i])
    return None


def summarize(name, runs, delta):
    """打印一行汇总：贪心评估、达到 475 的步数（中位数）、每次更新的 KL、耗时。"""
    kl = np.concatenate([[u["kl"] for u in r["updates"]] for r in runs])
    evals = [r["eval"] for r in runs]
    reach = [first_step_reaching(r["episodes"]) for r in runs]
    median = np.median([x if x else np.inf for x in reach])
    reach_text = (f"{median / 1000:.0f}k" if np.isfinite(median) else "—") + f" ({sum(bool(x) for x in reach)}/{len(runs)})"
    print(f"  {name:18s} {np.mean(evals):7.1f} ± {np.std(evals):5.1f}  {reach_text:>14s}  "
          f"{np.median(kl):.4f} / {kl.max():.4f}  {np.mean(kl > delta):6.0%}  "
          f"{np.mean([r['seconds'] for r in runs]):6.1f}s")
    if name.startswith("TRPO"):
        fractions = np.concatenate([[u["step_fraction"] for u in r["updates"]] for r in runs])
        print(f"  {'':18s} 线搜索：{np.mean(fractions == 1):.0%} 的更新接受满步长，"
              f"{np.mean((fractions > 0) & (fractions < 1)):.0%} 回退过，{np.mean(fractions == 0):.0%} 整步被拒绝")
    else:
        clip = np.mean(np.concatenate([[u["clip_frac"] for u in r["updates"]] for r in runs]))
        print(f"  {'':18s} 平均 clip fraction = {clip:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--max-kl", type=float, nargs="+", default=[.01],
                        help="TRPO 的信任域半径 δ，可给多个；第一个也用于第一部分和作图参考线")
    parser.add_argument("--ppo-epochs", type=int, nargs="+", default=[10, 40],
                        help="对比的 PPO update_epochs，可给多个")
    parser.add_argument("--trpo-critic-epochs", type=int, default=10,
                        help="TRPO 的 critic 每批训练几轮（默认与 PPO 的 10 轮相同）；设 40 可检验 PPO-40 的优势有多少来自 critic")
    args = parser.parse_args()
    delta = args.max_kl[0]

    # ---- 第一部分
    pyplot = plt()
    fig, axes = pyplot.subplots(1, 4, figsize=(21, 4.4), constrained_layout=True)
    print("第一部分：3 臂老虎机，精确梯度。π(最优臂) 首次达到 0.9 的迭代数：")
    colors = {.5: "tab:orange", 1.: "tab:red", 2.: "tab:purple"}
    for scale in (.5, 1., 2.):
        for method, style in (("vanilla PG", "--"), ("TRPO", "-")):
            best, kls = bandit_run(method, scale, max_kl=delta)
            hit = int(np.argmax(best >= .9)) + 1 if best.max() >= .9 else None
            print(f"  {method:10s} logits = {scale:>3}·θ : {hit if hit else '> ' + str(len(best))}"
                  f"    单步 KL 最大 {kls.max():.4f}")
            label = f"{method}, z={scale:g}·θ"
            kw = dict(color="k" if method == "TRPO" else colors[scale], linestyle=style,
                      alpha=.9 if method == "TRPO" else .8, linewidth=2.5 - scale if method == "TRPO" else 1.5)
            axes[0].plot(np.arange(1, len(best) + 1), best, label=label, **kw)
            axes[1].plot(np.arange(1, len(kls) + 1), np.where(kls > 1e-12, kls, np.nan), label=label, **kw)
    axes[0].set(xlabel="iteration", ylabel="π(best arm)", ylim=(0, 1),
                title="Bandit: TRPO curves coincide for every\nparameterization; vanilla PG does not")
    axes[0].legend(fontsize=7)
    axes[1].axhline(delta, color="gray", linestyle=":", label=f"δ = {delta:g}")
    axes[1].set(xlabel="iteration", ylabel="KL(π_old‖π_new) per step", yscale="log",
                title="Bandit: KL moved by each step\n(TRPO line ends once π is deterministic)")
    axes[1].legend(fontsize=7)

    # ---- 第二部分
    critic_tag = "" if args.trpo_critic_epochs == 10 else f", critic×{args.trpo_critic_epochs}"
    variants = {f"TRPO (δ={d:g}{critic_tag})": Settings(algo="trpo", steps=args.steps, max_kl=d,
                                                        update_epochs=args.trpo_critic_epochs)
                for d in args.max_kl}
    for epochs in args.ppo_epochs:
        variants[f"PPO ({epochs} epochs)"] = Settings(algo="ppo", steps=args.steps, update_epochs=epochs)
    grid = np.arange(1024, args.steps + 1, 1024)
    print(f"\n第二部分：CartPole，{len(args.seeds)} 个种子 × {args.steps} 步（每批 rollout 1024 步）")
    results = {}
    for name, settings in variants.items():
        runs = []
        for seed in args.seeds:
            runs.append(run(settings, seed))
            print(f"  {name:18s} seed={seed}  greedy eval={runs[-1]['eval']:6.1f}  "
                  f"{runs[-1]['seconds']:5.1f}s", flush=True)
        results[name] = runs
    print(f"\n  {'算法':16s} {'贪心评估':>15s} {'滑动回报≥475':>14s}  {'更新 KL 中位/最大':>17s} "
          f"{'KL>δ':>6s} {'耗时/种子':>8s}")
    trpo_colors, ppo_colors = iter(["k", "tab:gray", "tab:brown"]), iter(["tab:blue", "tab:green", "tab:cyan", "tab:olive"])
    for name, runs in results.items():
        color = next(trpo_colors if name.startswith("TRPO") else ppo_colors)
        summarize(name, runs, delta)
        curves = np.array([curve_on_grid(r["episodes"], grid) for r in runs])
        mean, std = np.nanmean(curves, 0), np.nanstd(curves, 0)
        axes[2].plot(grid, mean, color=color, label=name)
        axes[2].fill_between(grid, mean - std, mean + std, color=color, alpha=.15)
        kl = np.array([[u["kl"] for u in r["updates"]] for r in runs])
        update_steps = np.array([u["step"] for u in runs[0]["updates"]])
        axes[3].plot(update_steps, np.median(kl, 0), color=color, label=name)
        axes[3].fill_between(update_steps, kl.min(0), kl.max(0), color=color, alpha=.12)
    print("  （滑动回报 = 训练时最近 20 个回合的平均，括号内为达到的种子数；KL>δ 指单次更新的真实 KL 超过 δ 的比例）")
    axes[2].axhline(500, color="gray", linewidth=.8, linestyle=":")
    axes[2].set(xlabel="environment steps", ylabel="training return (mean of last 20 episodes)",
                title=f"CartPole: mean ± std over {len(args.seeds)} seeds", ylim=(0, 520))
    axes[2].legend(fontsize=8, loc="upper left")
    axes[3].axhline(delta, color="gray", linestyle=":", label=f"δ = {delta:g}")
    axes[3].set(xlabel="environment steps", ylabel="exact KL(π_old‖π_new) on the batch", yscale="log",
                title="CartPole: KL moved by each update\n(median, band = min–max over seeds)")
    axes[3].legend(fontsize=8)
    save(fig, "trpo_vs_ppo")


if __name__ == "__main__":
    main()
