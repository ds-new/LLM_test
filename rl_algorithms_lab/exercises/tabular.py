"""阶段 1–3 练习：MDP / 动态规划 / MC / TD / 表格控制。

做法：把每个函数里的 `raise NotImplementedError` 换成你的实现，然后运行
    python -m rl_algorithms_lab.exercises.check --stage 1
判题器会用随机数据和参考答案逐项对照。只用 numpy，每题一般 1–10 行。

约定（全部练习通用）
- 表格 MDP 用三个形状为 [S, A, S'] 的数组描述：
    P[s, a, s'] 转移概率；R[s, a, s'] 该转移的奖励；D[s, a, s'] 该转移是否进入终止（bool）
- terminated=True 表示真正终止：目标里不 bootstrap，即乘以 (1 - done)。
"""
import numpy as np


# ====================================================================== 阶段 1：MDP 与动态规划

def bellman_q(P, R, D, V, gamma):
    """E1.1 Bellman 期望备份：由状态价值 V 计算动作价值 Q。

        Q(s,a) = Σ_s' P(s'|s,a) · [ R(s,a,s') + γ · (1 - D(s,a,s')) · V(s') ]

    参数: P, R, D 形状 [S, A, S]；V 形状 [S]。返回形状 [S, A]。
    提示：可以完全向量化，V 需要广播到最后一维。对照 algorithms/dp.py::action_values。
    """
    raise NotImplementedError


def policy_evaluation(P, R, D, pi, gamma, tol=1e-10, max_iter=100000):
    """E1.2 迭代策略评估：求随机策略 pi 的 V^π。

    pi[s, a] 是概率矩阵。反复执行 V ← Σ_a π(a|s) Q(s,a)，直到相邻两次最大变化 < tol。
    返回 V（形状 [S]）。不收敛时抛 RuntimeError。
    思考：为什么 γ<1 时这个迭代一定收敛？（压缩映射）
    """
    raise NotImplementedError


def value_iteration(P, R, D, gamma, tol=1e-10, max_iter=100000):
    """E1.3 价值迭代：V ← max_a Q(s,a)，收敛后返回 (V*, 贪心策略)。

    贪心策略是长度 S 的整数数组 argmax_a Q*(s,a)。
    思考：价值迭代 = 只做一步评估就改进的策略迭代，为什么还能收敛到最优？
    """
    raise NotImplementedError


# ====================================================================== 阶段 2：MC 与 TD 预测

def discounted_returns(rewards, gamma):
    """E2.1 回报 G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ...（每个时刻一个值）。

    rewards: 长度 T 的序列，返回长度 T 的 numpy 数组。要求 O(T)：从后往前递推。
    """
    raise NotImplementedError


def first_visit_mc_update(Q, N, episode, gamma):
    """E2.2 首次访问 MC：用一条完整回合原地更新 Q 与计数 N。

    episode: [(s, a, r), ...]，r 是执行 a 之后得到的奖励。
    对每个 (s,a) 只用它在本回合**第一次出现**处的回报 G，做增量平均：
        N[s,a] += 1;  Q[s,a] += (G - Q[s,a]) / N[s,a]
    陷阱：回报要从后往前算，但"第一次出现"要从前往后判断。
    """
    raise NotImplementedError


def td0_update(V, s, r, s_next, terminated, alpha, gamma):
    """E2.3 TD(0)：V(s) ← V(s) + α [ r + γ (1-terminated) V(s') - V(s) ]，原地更新 V。

    思考：与 MC 相比，TD 目标里用到了估计值 V(s')——这就是"bootstrap"，它带来偏差、减少方差。
    """
    raise NotImplementedError


# ====================================================================== 阶段 3：表格控制

def epsilon_greedy_probs(q_values, epsilon):
    """E3.1 ε-greedy 策略在一个状态上的动作概率向量。

    每个动作至少 ε/|A|；剩下 1-ε 平均分给所有并列最大的动作。返回和为 1 的数组。
    """
    raise NotImplementedError


def sarsa_target(r, q_next_sa, terminated, gamma):
    """E3.2 SARSA 目标：r + γ (1-terminated) Q(s', a')，a' 是**行为策略实际采样**的下一动作。"""
    raise NotImplementedError


def q_learning_target(r, q_next_row, terminated, gamma):
    """E3.3 Q-learning 目标：r + γ (1-terminated) max_b Q(s', b)。q_next_row 是 Q[s'] 整行。

    思考：为什么它是 off-policy？行为策略在目标里出现了吗？
    """
    raise NotImplementedError


def expected_sarsa_target(r, q_next_row, epsilon, terminated, gamma):
    """E3.4 Expected SARSA：用 ε-greedy 策略下的期望代替采样的 a'。

        r + γ (1-terminated) Σ_b π_ε(b|s') Q(s', b)

    ε=0 时它等于什么算法的目标？
    """
    raise NotImplementedError


def double_q_target(r, q_select_next_row, q_eval_next_row, terminated, gamma):
    """E3.5 Double Q-learning 目标：用一张表选动作，用另一张表估值。

        a* = argmax_b Q_select(s', b);   target = r + γ (1-terminated) Q_eval(s', a*)

    这是 Double DQN 的表格版，用来消除 max 带来的过估计（见 experiments/maximization_bias.py）。
    """
    raise NotImplementedError
