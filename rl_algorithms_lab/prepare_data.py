"""生成 MDP 与随机行为轨迹样例；训练器会另外生成自己的在线训练数据。"""
import argparse
from pathlib import Path

import numpy as np

from .config import Config
from .data import Recorder, write_json
from .envs import export_mdp, make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=31415)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("episodes must be positive and seed nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    for algorithm in ("mc", "dqn"):
        config = Config(algorithm=algorithm, seed=args.seed)
        directory = args.output / config.env_id
        directory.mkdir()
        env, recorder = make_env(config), Recorder()
        rng = np.random.default_rng(args.seed)
        try:
            if algorithm == "mc":
                export_mdp(env, directory / "mdp.json")
            for episode in range(args.episodes):
                observation, _ = env.reset(seed=args.seed+episode)
                while True:
                    action = int(rng.integers(env.action_space.n))
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    recorder.transition(observation, action, reward, next_obs, terminated, truncated)
                    observation = next_obs
                    if terminated or truncated:
                        break
            recorder.save(directory, "random")
            write_json(directory / "metadata.json", {"environment": config.env_id,
                       "behavior_policy": "uniform random", "episodes": args.episodes,
                       "seed_start": args.seed, "steps": recorder.steps,
                       "purpose": "schema/example dataset; not used to train the on-policy agents"})
        finally:
            env.close()
    print(args.output)


if __name__ == "__main__":
    main()
