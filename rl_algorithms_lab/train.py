"""训练、导出数据与模型、独立种子评估的统一入口。"""
import argparse
from dataclasses import asdict
from datetime import datetime
import importlib
import platform
import random
import time
from pathlib import Path

import gymnasium
import numpy as np
import torch

from .config import ALGORITHMS, TABULAR, Config
from .data import Recorder, plot_training, write_json
from .envs import export_mdp, load_mdp, make_env
from .evaluate import evaluate
from .visualize import plot_loss_components


def run_experiment(config, output, plot=True, verbose=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(1)
    write_json(output / "config.json", asdict(config))
    if verbose:
        print(f"[{config.algorithm}] {config.env_id}, seed={config.seed}, output={output}", flush=True)
    started = time.perf_counter()
    recorder = Recorder(verbose, log_interval=1000 if config.algorithm in TABULAR else 100)
    env = make_env(config, training=True)
    try:
        if config.algorithm in TABULAR:
            from .tabular_train import train
            export_mdp(env, output / "mdp.json")
            # DP 读回落盘的 mdp.json，保证"训练输入"就是保存下来的那份模型文件。
            model = load_mdp(output / "mdp.json")
            agent = train(env, model, config, recorder)
            np.savez_compressed(output / "model.npz", **agent)
        else:
            module = importlib.import_module(f".algorithms.{config.algorithm.replace('-', '_')}", __package__)
            agent = module.train(env, config, recorder)
            torch.save({key: value.detach().cpu() for key, value in agent.state_dict().items()}, output / "model.pt")
    finally:
        env.close()
    training_seconds = time.perf_counter() - started
    recorder.save(output, "train")
    evaluation_recorder = Recorder()
    result = evaluate(agent, config, recorder=evaluation_recorder)
    evaluation_recorder.save(output, "eval")
    baseline = evaluate(None, config)
    summary = {
        "config": asdict(config), "environment": config.env_id,
        "training_steps": recorder.steps, "completed_training_episodes": len(recorder.episodes),
        "incomplete_training_episode_steps": recorder.episode_length,
        "training_seconds": training_seconds, "evaluation": result, "random_baseline": baseline,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "torch": str(torch.__version__), "gymnasium": gymnasium.__version__},
        "checkpoint_selection": "final parameters; evaluation was not used for checkpoint selection",
    }
    if config.algorithm == "td":
        summary["value_rmse"] = float(np.sqrt(np.mean((agent["values"] - agent["exact_values"]) ** 2)))
    if config.algorithm == "dp":
        summary["bellman_residual"] = recorder.updates[-1]["bellman_residual"]
    write_json(output / "summary.json", summary)
    write_json(output / "dataset.json", {
        "source": "Gymnasium environment interaction generated locally",
        "training_input": "mdp.json" if config.algorithm == "dp" else "train_transitions.npz",
        "evaluation_input": "eval_transitions.npz", "training_seed": config.seed,
        "evaluation_seed_start": result["seed_start"],
        "fields": list(evaluation_recorder.transitions),
        "partial_training_tail": recorder.episode_length,
        "note": "Evaluation trajectories are never used for parameter updates. PPO, TRPO and REINFORCE use fresh on-policy data.",
    })
    if plot:
        plot_training(output, recorder, config.algorithm)
        if recorder.updates:
            plot_loss_components(output)      # loss_components.png：损失的每个组成部分随训练的变化
    if verbose:
        print(f"  final evaluation={result['mean_return']:.3f}, random={baseline['mean_return']:.3f}, train_seconds="
              f"{training_seconds:.1f}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", required=True, choices=ALGORITHMS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-plot", action="store_true")
    for field in ("seed", "episodes", "steps", "eval_episodes", "hidden", "batch_size",
                  "buffer_size", "warmup", "train_frequency", "target_interval",
                  "rollout_steps", "update_epochs", "pg_batch_episodes", "cg_iters"):
        parser.add_argument("--" + field.replace("_", "-"), type=int, default=getattr(Config(), field))
    for field in ("gamma", "alpha", "epsilon_start", "epsilon_end", "learning_rate",
                  "gae_lambda", "clip_ratio", "entropy_coef", "max_kl", "cg_damping"):
        parser.add_argument("--" + field.replace("_", "-"), type=float, default=getattr(Config(), field))
    parser.add_argument("--slippery", action="store_true")
    parser.add_argument("--dp-method", choices=("value-iteration", "policy-iteration"), default="value-iteration")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--double-dqn", action="store_true", help="DQN 消融：使用 Double DQN 目标")
    parser.add_argument("--pg-baseline", choices=("none", "mean"), default="none",
                        help="REINFORCE 消融：减去 batch 平均回报作为 baseline")
    args = vars(parser.parse_args())
    args["algorithm"] = args.pop("algo")
    output, no_plot = args.pop("output"), args.pop("no_plot")
    config = Config(**args)
    output = output or Path(__file__).parent / "runs" / f"{config.algorithm}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_experiment(config, output, plot=not no_plot)


if __name__ == "__main__":
    main()
