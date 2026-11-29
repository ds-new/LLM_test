"""阶段 4–6 练习：DQN / 策略梯度 / GAE / PPO-Clip / TRPO。

这里全部用 numpy 写，等价于 algorithms/ 里的 torch 版本，但要求你**亲手写出梯度**，
这样能真正看清 autograd 在替你算什么。

    python -m rl_algorithms_lab.exercises.check --stage 4
"""
import numpy as np


# ====================================================================== 阶段 4：DQN

def dqn_targets(rewards, terminated, next_q_target, gamma):
    """E4.1 一个 batch 的 DQN 目标：y = r + γ (1-terminated) max_b Q_target(s', b)。

    rewards, terminated: [B]（terminated 可能是 bool）；next_q_target: [B, A]。返回 [B]。
    对照 algorithms/dqn.py::dqn_targets。注意 truncated 不应出现在这里。
    """
    raise NotImplementedError


def double_dqn_targets(rewards, terminated, next_q_online, next_q_target, gamma):
    """E4.2 Double DQN：在线网络选动作，目标网络估值。

        a* = argmax_b Q_online(s', b);   y = r + γ (1-terminated) Q_target(s', a*)
    """
    raise NotImplementedError


def huber_loss(pred, target, delta=1.):
    """E4.3 Huber 损失（batch 平均）：|x|<δ 时 0.5x²，否则 δ(|x| - 0.5δ)，x = pred - target。

    δ=1 时与 torch 的 smooth_l1_loss 相同。思考：为什么 DQN 偏爱它而不是 MSE？
    """
    raise NotImplementedError


# ====================================================================== 阶段 5：策略梯度

def softmax_logprob_grad(logits, action):
    """E5.1 ∂ log softmax(logits)[action] / ∂ logits，返回与 logits 同形的向量。

    结果非常简洁：onehot(action) - softmax(logits)。请先自己在纸上推一遍再写。
    提示：数值稳定的 softmax 先减去最大值。
    """
    raise NotImplementedError


def reinforce_grad(logits, actions, returns, baseline=0.):
    """E5.2 REINFORCE 的梯度（上升方向），对每个时刻的 logits 求：

        g_t = (G_t - b) · ∂ log π(a_t|s_t) / ∂ logits_t

    logits: [T, A]；actions: [T]；returns: [T]；baseline: 标量或 [T]。返回 [T, A]。
    思考：减一个与动作无关的 b 为什么不改变期望梯度？（E[∇log π] = 0）
    """
    raise NotImplementedError


# ====================================================================== 阶段 6：Actor-Critic 与 PPO

def gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    """E6.1 广义优势估计 GAE(γ, λ)。返回 (advantages, returns=advantages+values)。

        δ_t = r_t + γ (1-terminated_t) V(s_{t+1}) - V(s_t)
        A_t = δ_t + γλ (1 - (terminated_t or truncated_t)) A_{t+1}

    两种"结束"的区别是整个工程的重点之一：
    - terminated：δ 不 bootstrap，递推也切断；
    - truncated（时间上限）：δ 仍 bootstrap V(s_{t+1})，但递推切断（下一步属于新回合）。
    对照 algorithms/ppo.py::compute_gae。λ=0 → 一步 TD；λ=1 → MC 回报减 V。
    """
    raise NotImplementedError


def ppo_clip_objective(logp_new, logp_old, adv, eps):
    """E6.2 PPO-Clip 目标（要**最大化**的那个数）：

        ratio = exp(logp_new - logp_old)
        L = mean( min(ratio·A, clip(ratio, 1-ε, 1+ε)·A) )
    """
    raise NotImplementedError


def ppo_clip_grad(logp_new, logp_old, adv, eps):
    """E6.3 上面目标对每个 logp_new 的梯度，返回 [N]。（核心题，请务必手推）

    提示：∂ratio/∂logp_new = ratio。min 选中未裁剪分支时梯度为 ratio·A/N；
    当 (A>0 且 ratio>1+ε) 或 (A<0 且 ratio<1-ε) 时被裁剪分支选中且是常数 → 梯度为 0。
    思考：A>0 且 ratio<1-ε 时梯度是否为 0？为什么 PPO 允许这种情况继续被拉回？
    """
    raise NotImplementedError


# ---------------------------------------------------------------- TRPO：把"步子别太大"变成硬约束
#
#   max_θ  L(θ) = mean[ π_θ(a|s)/π_old(a|s) · A ]   s.t.  mean_s KL(π_old ‖ π_θ) ≤ δ
#   一阶 / 二阶近似：L ≈ gᵀΔ，KL ≈ ½ ΔᵀFΔ（F = KL 在 θ_old 处的 Hessian = Fisher 信息矩阵）
#   解析解：Δ = sqrt(2δ / gᵀF⁻¹g) · F⁻¹g；F⁻¹g 用共轭梯度求（E6.4），只需要 Fv（E6.5）。
#   对照 algorithms/trpo.py 与 experiments/trpo_vs_ppo.py。

def conjugate_gradient(Avp, b, iters=10, tol=1e-10):
    """E6.4 共轭梯度：只用矩阵-向量积 Avp(v) = A v 求解 A x = b（A 对称正定），返回 x。

    从 x=0、残差 r=b、方向 p=r 出发，每步：
        α = rᵀr / pᵀAp;   x += αp;   r −= αAp;   β = r_newᵀr_new / rᵀr;   p = r_new + βp
    rᵀr < tol 时提前停止（b=0 时一步都不用走，注意别除以 0）。每步只能调用一次 Avp。
    思考：TRPO 的 A 是 Fisher 矩阵，参数量为 P 时它有 P² 个元素。为什么 CG 让 TRPO 能用在神经网络上？
    """
    raise NotImplementedError


def softmax_fvp(probs, v):
    """E6.5 categorical 策略在 logits 空间的 Fisher-向量积：F v = (diag π − ππᵀ) v，逐行计算。

    probs, v: [N, A]，返回 [N, A]。这个 F 正是 KL(π_old ‖ softmax(z)) 在 z = z_old 处对 logits 的 Hessian；
    对整个网络，F_θ v = Jᵀ (diag π − ππᵀ) J v / N（J = ∂logits/∂θ，见 experiments/trpo_vs_ppo.py::trpo_update）。
    思考：F 乘全 1 向量为什么是 0？这说明 F 是奇异的——TRPO 为什么需要阻尼 F + λI？
    """
    raise NotImplementedError


def trpo_full_step(g, Fvp, max_kl, cg_iters=10):
    """E6.6 TRPO 的满步长：x = CG(Fvp, g) ≈ F⁻¹g，再缩放到二次近似的信任域边界 ½ΔᵀFΔ = δ。

        Δ = sqrt(2δ / xᵀF x) · x

    可以调用你在 E6.4 写的 conjugate_gradient。
    思考：把 g 整体乘 10（例如奖励放大 10 倍），Δ 会变吗？对比：普通梯度下降 / PPO 会怎样？
    """
    raise NotImplementedError


def backtracking_line_search(theta, full_step, surrogate, kl, max_kl, coef=.8, max_steps=10):
    """E6.7 回溯线搜索：依次尝试步长比例 1, coef, coef², …（共 max_steps 个），
    返回第一个同时满足 kl(θ_new) ≤ max_kl 且 surrogate(θ_new) > surrogate(θ) 的 (θ_new, 比例)；
    全部失败则返回 (theta, 0.0)——这一批数据放弃更新策略。

    surrogate、kl 都是"参数 → 标量"的函数。二次近似可能低估真实 KL，一阶近似可能高估收益，所以要用真实值检验。
    """
    raise NotImplementedError
