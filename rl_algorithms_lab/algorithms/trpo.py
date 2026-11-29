"""TRPO：在 KL 信任域内做一步自然梯度——共轭梯度 + Fisher-向量积 + 回溯线搜索；critic 单独回归 GAE 回报。

与 algorithms/ppo.py 完全相同的部分：rollout 采样、GAE（terminated / truncated 处理）、优势标准化、
独立 actor / critic 网络与初始化、critic 的 0.5·MSE 与 minibatch 设置。差别只在策略怎么更新：

    PPO ：同一批数据做 update_epochs 轮 minibatch Adam，用 clip 间接限制策略变化（软约束）。
    TRPO：每批数据只更新一次策略，求解
              max_θ  L(θ) = mean[ π_θ(a|s) / π_old(a|s) · A ]
              s.t.   mean_s KL(π_old(·|s) ‖ π_θ(·|s)) ≤ δ = max_kl
          一阶/二阶近似后解析解为 Δ = sqrt(2δ / gᵀF⁻¹g) · F⁻¹g（g = ∇L，F = KL 的 Hessian = Fisher）；
          F⁻¹g 用共轭梯度求，只需要 Fv，从不构造 F；最后用回溯线搜索检验"真实 KL ≤ δ 且 L 变大"（硬约束）。

参考：Schulman et al., Trust Region Policy Optimization (2015)；OpenAI Spinning Up 的 TRPO 说明。
纯 numpy 的同一算法（可在没有 torch 的机器上运行、带逐项梯度检验）见 experiments/trpo_vs_ppo.py。
"""
import numpy as np
import torch
from torch.distributions import Categorical, kl_divergence
from torch.nn import functional as F

from ..models import make_model
from .ppo import compute_gae

BACKTRACK_COEF = .8     # 线搜索每次把步长乘 0.8
BACKTRACK_STEPS = 10    # 最多尝试 10 个步长；全部不满足就放弃本批的策略更新（参数保持不变）


def flat_grad(output, params, **kwargs):
    return torch.cat([grad.reshape(-1) for grad in torch.autograd.grad(output, params, **kwargs)])


def get_flat_params(module):
    return torch.cat([param.detach().reshape(-1) for param in module.parameters()])


def set_flat_params(module, flat):
    index = 0
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(flat[index:index + param.numel()].view_as(param))
            index += param.numel()


def conjugate_gradient(Avp, b, iters=10, tol=1e-10):
    """只用矩阵-向量积 Avp(v) 求解 A x = b（A 对称正定）。TRPO 中 A 是 Fisher 矩阵，从不显式构造。"""
    x = torch.zeros_like(b)
    r, p = b.clone(), b.clone()          # 残差 b − Ax（x = 0 时就是 b）与搜索方向
    rr = r @ r
    for _ in range(iters):
        if rr < tol:
            break
        Ap = Avp(p)
        pAp = p @ Ap
        if pAp <= 0:                     # 只有 A 不正定时才会发生（例如把阻尼设成 0）；停在当前解
            break
        alpha = rr / pAp
        x += alpha * p
        r -= alpha * Ap
        rr_new = r @ r
        p = r + rr_new / rr * p
        rr = rr_new
    return x


def fisher_vector_product(actor, observations, damping):
    """返回函数 v ↦ (F + λI) v，F 是 mean KL(π_old‖π_θ) 在 θ = θ_old 处的 Hessian（即 Fisher 信息矩阵）。

    两次反向传播：先求 ∇KL 并保留计算图，再对 (∇KL · v) 求导。∇KL 在 θ_old 处数值为 0，但它的图里带着二阶信息。
    """
    params = list(actor.parameters())
    logits = actor(observations)
    kl = kl_divergence(Categorical(logits=logits.detach()), Categorical(logits=logits)).mean()
    grad_kl = flat_grad(kl, params, create_graph=True)
    return lambda v: flat_grad(grad_kl @ v, params, retain_graph=True) + damping * v


def trpo_step(actor, observations, actions, advantages, max_kl, cg_iters=10, damping=.1):
    """一次 TRPO 策略更新，原地修改 actor（logits 网络）。线搜索全部失败时参数保持不变。"""
    with torch.no_grad():
        old = Categorical(logits=actor(observations))
        old_log_probs = old.log_prob(actions)

    def surrogate():
        log_probs = Categorical(logits=actor(observations)).log_prob(actions)
        return ((log_probs - old_log_probs).exp() * advantages).mean()

    params = list(actor.parameters())
    surrogate_old = surrogate()
    g = flat_grad(surrogate_old, params)                      # θ_old 处 ratio = 1：就是普通策略梯度
    fvp = fisher_vector_product(actor, observations, damping)
    x = conjugate_gradient(fvp, g, cg_iters)                  # x ≈ (F + λI)⁻¹ g，自然梯度方向
    full_step = torch.sqrt(2 * max_kl / (x @ fvp(x)).clamp_min(1e-12)) * x   # 二次近似下 ½ΔᵀFΔ = δ
    expected_gain = float(g @ full_step)                      # 一阶近似预测的替代目标提升
    theta_old, surrogate_old = get_flat_params(actor), float(surrogate_old)
    with torch.no_grad():
        for k in range(BACKTRACK_STEPS):
            fraction = BACKTRACK_COEF ** k
            set_flat_params(actor, theta_old + fraction * full_step)
            kl = float(kl_divergence(old, Categorical(logits=actor(observations))).mean())
            gain = float(surrogate()) - surrogate_old
            if kl <= max_kl and gain > 0:
                return {"kl": kl, "surrogate_gain": gain, "expected_gain": expected_gain,
                        "step_fraction": fraction, "backtracks": k}
        set_flat_params(actor, theta_old)
    return {"kl": 0., "surrogate_gain": 0., "expected_gain": expected_gain, "step_fraction": 0.,
            "backtracks": BACKTRACK_STEPS}


def train(env, config, recorder):
    model = make_model(config).to(config.device)
    critic_optimizer = torch.optim.Adam(model.critic.parameters(), lr=config.lr, eps=1e-5)
    rng = np.random.default_rng(config.seed)
    observation, _ = env.reset(seed=config.seed)
    steps = 0
    while steps < config.steps:
        # ---- 采样：与 ppo.py 完全相同
        data = {key: [] for key in ("obs", "actions", "rewards", "values", "next_values",
                                    "terminated", "truncated", "log_probs")}
        for _ in range(min(config.rollout_steps, config.steps - steps)):
            with torch.no_grad():
                obs_tensor = torch.as_tensor(observation, device=config.device)
                distribution = model.distribution(obs_tensor)
                action = distribution.sample()
                value = float(model.value(obs_tensor))
                log_prob = float(distribution.log_prob(action))
            next_obs, reward, terminated, truncated, _ = env.step(int(action))
            with torch.no_grad():
                next_value = float(model.value(torch.as_tensor(next_obs, device=config.device)))
            row = (observation.copy(), int(action), reward, value, next_value,
                   terminated, truncated, log_prob)
            for key, item in zip(data, row):
                data[key].append(item)
            recorder.transition(observation, int(action), reward, next_obs, terminated, truncated)
            steps += 1
            observation = next_obs
            if terminated or truncated:
                observation, _ = env.reset()
        arrays = {key: np.asarray(value) for key, value in data.items()}
        advantages, returns = compute_gae(arrays["rewards"], arrays["values"], arrays["next_values"],
                                          arrays["terminated"], arrays["truncated"],
                                          config.gamma, config.gae_lambda)
        advantages = (advantages - advantages.mean()) / max(float(advantages.std()), 1e-8)
        obs = torch.as_tensor(arrays["obs"], dtype=torch.float32, device=config.device)
        actions = torch.as_tensor(arrays["actions"], dtype=torch.long, device=config.device)
        advantages = torch.as_tensor(advantages, dtype=torch.float32, device=config.device)
        returns = torch.as_tensor(returns, dtype=torch.float32, device=config.device)
        # ---- 策略：每批数据只做一次信任域更新（整批，不分 minibatch）
        stats = trpo_step(model.actor, obs, actions, advantages, config.max_kl, config.cg_iters, config.cg_damping)
        # ---- 价值：与 PPO 中价值项相同的 0.5·MSE、update_epochs 轮 minibatch、梯度范数上限 0.5，只是单独优化
        value_losses = []
        for _ in range(config.update_epochs):
            indices = rng.permutation(len(returns))
            for start in range(0, len(indices), config.batch_size):
                batch = torch.as_tensor(indices[start:start+config.batch_size], device=config.device)
                value_loss = .5 * F.mse_loss(model.value(obs[batch]), returns[batch])
                critic_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.critic.parameters(), .5)
                critic_optimizer.step()
                value_losses.append(float(value_loss.detach()))
        with torch.no_grad():
            entropy = float(model.distribution(obs).entropy().mean())
        # loss 列记录 critic 的价值损失（策略部分没有 SGD 损失）；策略更新看 kl / step_fraction / surrogate_gain。
        recorder.update(steps, loss=float(np.mean(value_losses)), entropy=entropy, **stats)
    return model
