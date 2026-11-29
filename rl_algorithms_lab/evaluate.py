"""独立评估进程：读模型，不执行任何参数更新。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import ACTOR_CRITIC, Config, TABULAR
from .data import Recorder, write_json
from .envs import make_env
from .models import make_model


def evaluate(agent, config, episodes=None, seed_start=None, recorder=None):
    episodes = config.eval_episodes if episodes is None else episodes
    seed_start = 1_000_000 + config.seed * 10_000 if seed_start is None else seed_start
    if episodes < 1 or seed_start < 0:
        raise ValueError("episodes must be positive and seed_start nonnegative")
    rng = np.random.default_rng(seed_start)
    recorder = recorder if recorder is not None else Recorder()
    env = make_env(config)
    if isinstance(agent, torch.nn.Module):
        agent.eval()
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed_start + episode)
            while True:
                if agent is None:
                    action = int(rng.integers(env.action_space.n))
                elif isinstance(agent, dict):
                    action = int(rng.choice(env.action_space.n, p=agent["policy"][observation]))
                else:
                    with torch.no_grad():
                        tensor = torch.as_tensor(observation, device=config.device)
                        logits = agent.actor(tensor) if config.algorithm in ACTOR_CRITIC else agent(tensor)
                        action = int(logits.argmax())
                next_observation, reward, terminated, truncated, _ = env.step(action)
                recorder.transition(observation, action, reward, next_observation, terminated, truncated)
                observation = next_observation
                if terminated or truncated:
                    break
    finally:
        env.close()
    returns = [row["return"] for row in recorder.episodes]
    result = {"episodes": episodes, "seed_start": seed_start, "returns": returns,
              "mean_return": float(np.mean(returns)), "std_return": float(np.std(returns)),
              "mean_length": float(np.mean([row["length"] for row in recorder.episodes])),
              "action_selection": "random" if agent is None or config.algorithm == "td" else "greedy"}
    if config.env_id == "FrozenLake-v1":
        result["success_rate"] = float(np.mean(np.asarray(returns) > 0))
    return result


def load_checkpoint(directory, device="cpu"):
    directory = Path(directory)
    config = Config(**json.loads((directory / "config.json").read_text(encoding="utf-8")))
    config.device = device
    if config.algorithm in TABULAR:
        with np.load(directory / "model.npz", allow_pickle=False) as data:
            agent = {key: data[key].copy() for key in data.files}
    else:
        agent = make_model(config).to(device)
        state = torch.load(directory / "model.pt", map_location=device, weights_only=True)
        agent.load_state_dict(state)
    return agent, config


def evaluate_checkpoint(directory, episodes=None, seed_start=None, device="cpu"):
    agent, config = load_checkpoint(directory, device)
    return evaluate(agent, config, episodes, seed_start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=2_000_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_checkpoint(args.run, args.episodes, args.seed_start, args.device)
    if args.output:
        if args.output.exists():
            parser.error("output already exists; choose a new path")
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
