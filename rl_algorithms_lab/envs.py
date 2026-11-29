import json

import gymnasium as gym


def make_env(config, training=False):
    if config.env_id == "FrozenLake-v1":
        # MC 必须取得完整回合；到此安全上限时明确报错，不把截断伪作终止。
        limit = 10000 if training and config.algorithm == "mc" else 100
        return gym.make(config.env_id, map_name="4x4", is_slippery=config.slippery,
                        max_episode_steps=limit)
    return gym.make(config.env_id)


def export_mdp(env, path):
    payload = {
        "env_id": "FrozenLake-v1", "map": [b"".join(row).decode() for row in env.unwrapped.desc],
        "n_states": int(env.observation_space.n), "n_actions": int(env.action_space.n),
        "transitions": {str(s): {str(a): [[float(p), int(ns), float(r), bool(t)]
            for p, ns, r, t in outcomes] for a, outcomes in actions.items()}
            for s, actions in env.unwrapped.P.items()},
        "note": "Underlying episodic MDP; external TimeLimit is not a terminal transition.",
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_mdp(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {int(s): {int(a): outcomes for a, outcomes in actions.items()}
            for s, actions in payload["transitions"].items()}
