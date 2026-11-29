"""依次运行全部小实验：python -m rl_algorithms_lab.experiments"""
import importlib
import sys
import time

NAMES = ("bandit_exploration", "mc_vs_td", "cliff_sarsa_vs_q", "maximization_bias",
         "pg_baseline_variance", "ppo_clip_and_kl", "trpo_vs_ppo", "loss_anatomy")

if __name__ == "__main__":
    for name in NAMES:
        print(f"\n===== {name} =====", flush=True)
        started = time.perf_counter()
        sys.argv = [name]
        importlib.import_module(f".{name}", __package__).main()
        print(f"({time.perf_counter() - started:.1f}s)")
