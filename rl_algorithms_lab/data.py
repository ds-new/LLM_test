"""保存实际参与训练的在线轨迹；评估数据使用独立文件。"""
import csv
import json
from pathlib import Path

import numpy as np


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


class Recorder:
    def __init__(self, verbose=False, log_interval=100):
        self.verbose = verbose
        self.log_interval = log_interval
        self.transitions = {key: [] for key in ("observations", "actions", "rewards", "next_observations",
                                                 "terminated", "truncated", "episode_ids")}
        self.episodes, self.updates = [], []
        self.steps, self.episode_return, self.episode_length = 0, 0., 0

    def transition(self, observation, action, reward, next_observation, terminated, truncated):
        row = (np.asarray(observation).copy(), action, reward, np.asarray(next_observation).copy(),
               terminated, truncated, len(self.episodes))
        for key, item in zip(self.transitions, row):
            self.transitions[key].append(item)
        self.steps += 1
        self.episode_return += reward
        self.episode_length += 1
        if terminated or truncated:
            self.episodes.append({"episode": len(self.episodes) + 1, "step": self.steps,
                                  "return": self.episode_return, "length": self.episode_length,
                                  "terminated": terminated, "truncated": truncated})
            self.episode_return, self.episode_length = 0., 0
            if self.verbose and len(self.episodes) % self.log_interval == 0:
                mean = np.mean([row["return"] for row in self.episodes[-100:]])
                print(f"  episodes={len(self.episodes)} steps={self.steps} return_last100={mean:.3f}", flush=True)

    def update(self, step, **metrics):
        if not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"non-finite training metric at step {step}: {metrics}")
        self.updates.append({"step": step, **metrics})

    def save(self, directory, split):
        if self.steps:
            arrays = {}
            for key, values in self.transitions.items():
                dtype = bool if key in ("terminated", "truncated") else None
                arrays[key] = np.asarray(values, dtype=dtype)
            np.savez_compressed(directory / f"{split}_transitions.npz", **arrays)
        write_csv(directory / f"{split}_episodes.csv", self.episodes)
        write_csv(directory / f"{split}_updates.csv", self.updates)


def plot_training(directory, recorder, algorithm):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    if recorder.episodes:
        returns = np.array([row["return"] for row in recorder.episodes])
        steps = np.array([row["step"] for row in recorder.episodes])
        window = min(100, len(returns))
        axes[0].plot(steps, returns, alpha=.2, linewidth=.5, label="Episode return")
        axes[0].plot(steps[window-1:], np.convolve(returns, np.ones(window) / window, "valid"),
                     label=f"Mean of {window} episodes")
        axes[0].legend()
    else:
        axes[0].text(.5, .5, "Planning from a known MDP\nNo training episodes", ha="center",
                     va="center", transform=axes[0].transAxes)
    axes[0].set(xlabel="Environment steps", ylabel="Undiscounted return", title=algorithm)
    if recorder.updates:
        metric = next(key for key in ("value_rmse", "bellman_residual", "loss")
                      if key in recorder.updates[0])
        axes[1].plot([row["step"] for row in recorder.updates], [row[metric] for row in recorder.updates])
        axes[1].set(xlabel="Steps / DP iterations", ylabel=metric)
    else:
        axes[1].axis("off")
    fig.savefig(directory / "training.png", dpi=150)
    plt.close(fig)
