import csv
import json

import numpy as np
import pytest

from rl_algorithms_lab.config import ALGORITHMS, Config
from rl_algorithms_lab.train import run_experiment
from rl_algorithms_lab.evaluate import evaluate_checkpoint


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_train_save_reload_evaluate_and_dataset_integrity(tmp_path, algorithm):
    config = Config(algorithm=algorithm, episodes=4, steps=64, eval_episodes=2,
                    warmup=8, batch_size=8, rollout_steps=32, update_epochs=1,
                    pg_batch_episodes=2, target_interval=2)
    output = tmp_path / algorithm
    result = run_experiment(config, output, plot=False, verbose=False)
    assert np.isfinite(result["evaluation"]["mean_return"])
    assert result["evaluation"]["seed_start"] != config.seed
    reloaded = evaluate_checkpoint(output, episodes=2)
    assert reloaded["returns"] == result["evaluation"]["returns"]
    for split in ("train", "eval"):
        path = output / f"{split}_transitions.npz"
        if algorithm == "dp" and split == "train":
            assert not path.exists()  # DP 的输入是 MDP，不伪造训练轨迹。
            continue
        with np.load(path, allow_pickle=False) as data:
            count = len(data["actions"])
            assert count > 0
            assert all(len(data[key]) == count for key in data.files)
            assert data["terminated"].dtype == bool
            assert data["truncated"].dtype == bool
            for i in range(count-1):
                if not (data["terminated"][i] or data["truncated"][i]):
                    np.testing.assert_array_equal(data["next_observations"][i], data["observations"][i+1])
    assert json.loads((output / "summary.json").read_text())["config"]["algorithm"] == algorithm
    with pytest.raises(FileExistsError):
        run_experiment(config, output, plot=False, verbose=False)


@pytest.mark.parametrize("algorithm,extra", [("dqn", {"double_dqn": True}),
                                             ("policy-gradient", {"pg_baseline": "mean"})])
def test_ablation_switches_train_end_to_end(tmp_path, algorithm, extra):
    config = Config(algorithm=algorithm, episodes=4, steps=64, eval_episodes=2, warmup=8, batch_size=8,
                    pg_batch_episodes=2, target_interval=2, **extra)
    result = run_experiment(config, tmp_path / algorithm, plot=False, verbose=False)
    assert np.isfinite(result["evaluation"]["mean_return"])
    assert result["config"][next(iter(extra))] == next(iter(extra.values()))


def test_trpo_and_ppo_log_exact_kl_and_trpo_stays_in_trust_region(tmp_path):
    for algorithm in ("trpo", "ppo"):
        config = Config(algorithm=algorithm, steps=256, eval_episodes=2, rollout_steps=64,
                        update_epochs=1, batch_size=16)
        run_experiment(config, tmp_path / algorithm, plot=False, verbose=False)
        with (tmp_path / algorithm / "train_updates.csv").open(encoding="utf-8") as file:
            kl = [float(row["kl"]) for row in csv.DictReader(file)]
        assert len(kl) == 4 and all(np.isfinite(kl))
        if algorithm == "trpo":
            assert max(kl) <= config.max_kl


@pytest.mark.parametrize("kwargs", [{"gamma": 1.}, {"steps": 0}, {"seed": -1}, {"pg_baseline": "value"},
                                    {"epsilon_end": 2.}, {"learning_rate": float("nan")},
                                    {"max_kl": 0.}, {"cg_damping": -1.}, {"cg_iters": 0}])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)
