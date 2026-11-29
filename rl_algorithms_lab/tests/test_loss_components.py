"""损失分解（每种算法记录的各个损失组成部分）的测试：只依赖 numpy，gymnasium 可选。"""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from rl_algorithms_lab.experiments.loss_anatomy import (FrozenLake, dqn_loss_and_grad, reinforce_loss_and_grad,
                                                        run_dqn, run_reinforce, run_tabular)
from rl_algorithms_lab.experiments.trpo_vs_ppo import MLP, Settings, run
from rl_algorithms_lab.llm_rl.train import LLMRLConfig, train as train_llm
from rl_algorithms_lab.visualize import (LLM_LOSS_PANELS, LOSS_PANELS, plot_loss_components, plot_loss_rows,
                                         plot_suite_loss_components)

PACKAGE = Path(__file__).resolve().parents[1]


def numeric_grad(f, theta, h=1e-6):
    return np.array([(f(theta + h * e) - f(theta - h * e)) / (2 * h) for e in np.eye(len(theta))])


def panel_keys(panels):
    return {key for _, series, _ in panels for key, _, _ in series}


def test_frozenlake_twin_matches_gymnasium_when_installed():
    gymnasium = pytest.importorskip("gymnasium")
    reference = gymnasium.make("FrozenLake-v1", map_name="4x4", is_slippery=False, max_episode_steps=100)
    mine = FrozenLake()
    model = mine.model()
    for s in range(16):
        for a in range(4):
            expected = [tuple(float(x) for x in item) for item in reference.unwrapped.P[s][a]]
            assert expected == [tuple(float(x) for x in item) for item in model[s][a]]
    rng = np.random.default_rng(0)
    for episode in range(30):
        assert reference.reset(seed=episode)[0] == mine.reset(seed=episode)[0]
        while True:
            action = int(rng.integers(4))
            a, b = reference.step(action), mine.step(action)
            assert a[:4] == b[:4]
            if a[2] or a[3]:
                break


def test_tabular_target_parts_add_up_and_q_learning_error_vanishes():
    for algorithm in ("td", "sarsa", "q-learning"):
        updates = run_tabular(algorithm, 0, 1500)["updates"]
        assert len(updates) == 100
        for row in updates:
            assert row["loss"] >= 0
            assert row["target_reward"] + row["target_bootstrap"] == pytest.approx(row["target"])
    assert {"loss", "target", "estimate", "epsilon"} <= set(run_tabular("mc", 0, 1500)["updates"][0])
    # 确定性环境里 Q-learning 的目标用 max，Q 收敛后 TD 误差严格为 0；SARSA 的目标跟着 ε-greedy 采样，不会为 0
    assert run_tabular("q-learning", 0, 15000)["updates"][-1]["loss"] < 1e-12
    assert run_tabular("sarsa", 0, 15000)["updates"][-1]["loss"] > 1e-4


def test_numpy_dqn_huber_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    net = MLP((4, 8, 8, 2), rng=rng, activation="relu", init="torch")
    obs, actions = rng.normal(size=(16, 4)), rng.integers(2, size=16)
    targets = net.forward(obs)[0][np.arange(16), actions] + rng.normal(scale=2., size=16)   # 一部分 |δ| > 1
    _, grad, _ = dqn_loss_and_grad(net, obs, actions, targets)

    def loss_at(theta):
        saved, net.theta = net.theta, theta
        value = dqn_loss_and_grad(net, obs, actions, targets)[0]
        net.theta = saved
        return value

    np.testing.assert_allclose(grad, numeric_grad(loss_at, net.theta.copy()), atol=1e-7)


def test_numpy_reinforce_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    net = MLP((4, 8, 8, 2), rng=rng, init="torch")
    obs, actions, weights = rng.normal(size=(12, 4)), rng.integers(2, size=12), rng.normal(size=12) * 10
    _, grad, _, _ = reinforce_loss_and_grad(net, obs, actions, weights, 3)

    def loss_at(theta):
        saved, net.theta = net.theta, theta
        value = reinforce_loss_and_grad(net, obs, actions, weights, 3)[0]
        net.theta = saved
        return value

    np.testing.assert_allclose(grad, numeric_grad(loss_at, net.theta.copy()), atol=1e-6)


def test_ppo_total_loss_is_sum_of_its_parts_and_trpo_respects_kl():
    settings = Settings(algo="ppo", steps=4096)
    for update in run(settings, 0)["updates"]:
        expected = update["policy_loss"] + .5 * update["value_loss"] - settings.entropy_coef * update["entropy"]
        assert update["loss"] == pytest.approx(expected)
    for update in run(Settings(algo="trpo", steps=4096), 0)["updates"]:
        assert update["kl"] <= .01 and update["loss"] >= 0


def test_llm_actor_loss_is_sum_of_its_parts():
    _, _, history = train_llm(LLMRLConfig(algo="grpo", steps=5, kl_coef=.1, entropy_coef=.01), verbose=False)
    for record in history[:-1]:
        assert record["actor_loss"] == pytest.approx(record["pg_loss"] + record["kl_term"] + record["entropy_term"])
    _, _, history = train_llm(LLMRLConfig(algo="ppo", steps=5), verbose=False)
    assert all({"critic_loss", "kl_reward"} <= set(record) for record in history[:-1])
    assert panel_keys(LLM_LOSS_PANELS) <= set().union(*history[:-1]) | {"critic_loss", "kl_reward"}


@pytest.mark.parametrize("algorithm,producer", [("dqn", run_dqn), ("policy-gradient", run_reinforce)])
def test_numpy_twins_log_every_plotted_component(algorithm, producer):
    updates = producer(0, steps=3000)["updates"]
    assert updates and panel_keys(LOSS_PANELS[algorithm]) <= set(updates[0])


@pytest.mark.parametrize("algorithm", ["dqn", "policy-gradient", "ppo", "trpo"])
def test_torch_algorithms_record_every_plotted_component(algorithm):
    """torch 版无法在没有 PyTorch 的机器上运行，这里静态检查：面板里的每一列都出现在 recorder.update / 返回的统计里。"""
    source = (PACKAGE / "algorithms" / f"{algorithm.replace('-', '_')}.py").read_text(encoding="utf-8")
    recorded = set(re.findall(r'(\w+)=', source)) | set(re.findall(r'"(\w+)":', source))
    assert panel_keys(LOSS_PANELS[algorithm]) <= recorded


def test_loss_component_figures_from_run_directories(tmp_path):
    rng = np.random.default_rng(0)
    for algorithm, panels in LOSS_PANELS.items():
        run_dir = tmp_path / algorithm
        run_dir.mkdir()
        config = {"algorithm": algorithm, "seed": 0, "entropy_coef": .01, "max_kl": .01}
        environment = "FrozenLake-v1" if algorithm in ("dp", "mc", "td", "sarsa", "q-learning") else "CartPole-v1"
        (run_dir / "summary.json").write_text(json.dumps({"config": config, "environment": environment}))
        (run_dir / "config.json").write_text(json.dumps(config))
        keys = sorted(panel_keys(panels))
        lines = ["step," + ",".join(keys)] + [f"{step}," + ",".join(f"{rng.random():.4f}" for _ in keys)
                                             for step in range(1, 40)]
        (run_dir / "train_updates.csv").write_text("\n".join(lines))
        if algorithm != "dp":
            (run_dir / "train_episodes.csv").write_text(
                "episode,step,return\n" + "\n".join(f"{i},{i * 10},{i % 7}" for i in range(1, 60)))
        assert plot_loss_components(run_dir).exists()
    assert plot_suite_loss_components(tmp_path).exists()
    assert plot_loss_rows([{"name": "x", "xlabel": "t", "updates": [], "episodes": None,
                            "panels": LLM_LOSS_PANELS, "config": {}}], tmp_path / "empty.png").exists()
