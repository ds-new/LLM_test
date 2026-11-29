from dataclasses import dataclass
import math


ALGORITHMS = ("dp", "mc", "td", "sarsa", "q-learning", "dqn", "policy-gradient", "ppo", "trpo")
TABULAR = ALGORITHMS[:5]
ACTOR_CRITIC = ("ppo", "trpo")   # 使用 models.ActorCritic（独立 actor / critic）的算法


@dataclass
class Config:
    algorithm: str = "ppo"
    seed: int = 0
    episodes: int = 15000
    steps: int = 60000
    eval_episodes: int = 30
    gamma: float = .99
    alpha: float = .1
    epsilon_start: float = 1.
    epsilon_end: float = .05
    learning_rate: float = 0.  # 0 表示使用算法各自的默认值。
    hidden: int = 64
    batch_size: int = 64
    buffer_size: int = 50000
    warmup: int = 1000
    train_frequency: int = 4
    target_interval: int = 250  # optimizer updates
    rollout_steps: int = 1024
    update_epochs: int = 10
    gae_lambda: float = .95
    clip_ratio: float = .2
    entropy_coef: float = .01
    pg_batch_episodes: int = 8
    slippery: bool = False
    dp_method: str = "value-iteration"
    device: str = "cpu"
    double_dqn: bool = False         # 消融：在线网络选动作、目标网络估值（练习 E4.2）
    pg_baseline: str = "none"        # 消融：REINFORCE 是否减去 batch 平均回报（练习 E5.2）
    max_kl: float = .01              # TRPO 信任域半径 δ：每次更新保证 mean KL(π_old‖π_new) ≤ δ
    cg_iters: int = 10               # TRPO 共轭梯度迭代次数（近似求 F⁻¹g）
    cg_damping: float = .1           # TRPO 阻尼 λ：用 F + λI 代替 F，保证正定、数值稳定

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")
        for name in ("episodes", "steps", "eval_episodes", "hidden", "batch_size",
                     "buffer_size", "warmup", "train_frequency", "target_interval",
                     "rollout_steps", "update_epochs", "pg_batch_episodes", "cg_iters"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if not 0 <= self.gamma < 1 or not 0 < self.alpha <= 1:
            raise ValueError("require 0 <= gamma < 1 and 0 < alpha <= 1")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("require 0 <= epsilon_end <= epsilon_start <= 1")
        if not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_ratio < 1:
            raise ValueError("invalid GAE lambda or PPO clip ratio")
        if not math.isfinite(self.learning_rate) or self.learning_rate < 0:
            raise ValueError("learning_rate must be finite and nonnegative")
        if not math.isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("entropy_coef must be finite and nonnegative")
        if self.buffer_size < self.batch_size:
            raise ValueError("buffer_size must be >= batch_size")
        if self.dp_method not in ("value-iteration", "policy-iteration"):
            raise ValueError("unknown DP method")
        if self.pg_baseline not in ("none", "mean"):
            raise ValueError("pg_baseline must be 'none' or 'mean'")
        if not math.isfinite(self.max_kl) or self.max_kl <= 0:
            raise ValueError("max_kl must be finite and positive")
        if not math.isfinite(self.cg_damping) or self.cg_damping < 0:
            raise ValueError("cg_damping must be finite and nonnegative")

    @property
    def env_id(self):
        return "FrozenLake-v1" if self.algorithm in TABULAR else "CartPole-v1"

    @property
    def lr(self):
        # TRPO 的策略步长由 max_kl 决定，这个学习率只用于 critic，与 PPO 相同以便公平对比。
        return self.learning_rate or {"dqn": 1e-3, "policy-gradient": 3e-3,
                                      "ppo": 3e-4, "trpo": 3e-4}.get(self.algorithm, 1e-3)
