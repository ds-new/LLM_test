"""GRPO 的后继（DAPO / GSPO / GiGPO / GIPO）与 experiments/group_po.py 的测试：只依赖 numpy + matplotlib。"""
import sys
import types

import numpy as np
import pytest

from rl_algorithms_lab.experiments import _common, group_po
from rl_algorithms_lab.llm_rl import losses
from rl_algorithms_lab.llm_rl.policy import Rollout, TabularPolicy, success_probability
from rl_algorithms_lab.llm_rl.task import DigitSumTask
from rl_algorithms_lab.llm_rl.train import (ALL_ALGOS, LLMRLConfig, informative_groups, make_config, step_advantages,
                                            train, wandb_logger)
from rl_algorithms_lab.exercises._solutions import grpo_advantages


def random_batch(seed=0, B=4, L=5, V=5):
    rng = np.random.default_rng(seed)
    logits, tokens = rng.normal(size=(B, L, V)), rng.integers(V, size=(B, L))
    mask = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=float)
    lsm = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    logp = np.take_along_axis(lsm, tokens[..., None], -1)[..., 0]
    old_logp = logp + rng.choice([-.5, -.05, .05, .5], size=(B, L))        # 远离裁剪边界
    return rng, logits, tokens, mask, logp, old_logp, logp + rng.normal(scale=.3, size=(B, L))


def numeric_gradient(function, logits):
    numeric = np.zeros_like(logits)
    for i in np.ndindex(logits.shape):
        up, down = logits.copy(), logits.copy()
        up[i] += 1e-6
        down[i] -= 1e-6
        numeric[i] = (function(up) - function(down)) / 2e-6
    return numeric


@pytest.mark.parametrize("surrogate, extra", [("clip", {"clip_ratio_high": .6}), ("none", {}), ("seq-clip", {}),
                                              ("seq-clip", {"clip_ratio_high": .3})])
@pytest.mark.parametrize("agg_mode", ["token-mean", "seq-mean-token-mean"])
def test_new_surrogate_gradients_match_finite_differences(surrogate, extra, agg_mode):
    rng, logits, tokens, mask, _, old_logp, ref_logp = random_batch()
    adv = rng.normal(size=(4, 1)) * np.ones((1, 5)) if surrogate == "seq-clip" else rng.normal(size=(4, 5))
    clip = .01 if surrogate == "seq-clip" and not extra else .2            # .01：让一部分回答真的被裁剪
    args = (tokens, mask, old_logp, ref_logp, adv, clip, .1, "k3", .05, agg_mode)
    loss, grad, stats = losses.actor_loss_and_grad(logits, *args, surrogate=surrogate, **extra)
    numeric = numeric_gradient(lambda z: losses.actor_loss_and_grad(z, *args, surrogate=surrogate, **extra)[0], logits)
    np.testing.assert_allclose(grad, numeric, atol=1e-6)
    assert stats["pg_loss"] + stats["kl_term"] + stats["entropy_term"] == pytest.approx(loss)


def test_gipo_gradient_treats_the_trust_weight_as_a_constant():
    rng, logits, tokens, mask, _, old_logp, ref_logp = random_batch()
    adv, sigma = rng.normal(size=(4, 5)), .7
    loss, grad, _ = losses.actor_loss_and_grad(logits, tokens, mask, old_logp, ref_logp, adv, surrogate="gauss", sigma=sigma)

    def frozen(z, base=logits):           # ω 在当前参数处算好后固定，只对 ρ·A 求导
        def logp_of(x):
            lsm = x - np.log(np.exp(x).sum(-1, keepdims=True))
            return np.take_along_axis(lsm, tokens[..., None], -1)[..., 0]
        trust = np.exp(-.5 * ((logp_of(base) - old_logp) / sigma) ** 2)
        return float((losses.aggregation_weights(mask, "token-mean") * -trust * np.exp(logp_of(z) - old_logp) * adv).sum())

    assert frozen(logits) == pytest.approx(loss)
    np.testing.assert_allclose(grad, numeric_gradient(frozen, logits), atol=1e-6)


def test_gipo_multiplier_is_bounded_and_peaks_at_exp_sigma_squared():
    sigma, log_ratio = .8, np.linspace(-6, 6, 2001)[None, :]
    zeros, ones = np.zeros_like(log_ratio), np.ones_like(log_ratio)
    _, dtoken, _, stats = losses.policy_term(log_ratio, zeros, ones, ones, "gauss", sigma=sigma, ratio_bounds=(1e-9, 1e9))
    multiplier = -dtoken[0]                                               # 优势为 1 时，-∂/∂logp 就是乘子 ω·ρ
    assert multiplier.max() == pytest.approx(np.exp(sigma ** 2 / 2), rel=1e-4)        # GIPO 论文 Lemma 5.3
    assert log_ratio[0, multiplier.argmax()] == pytest.approx(sigma ** 2, abs=.01)
    assert multiplier[0] < 1e-6 and multiplier[-1] < 1e-6 and stats["clip_frac"] == 0


def test_token_clipping_can_split_a_response_but_sequence_clipping_cannot():
    mask, adv = np.ones((2, 4)), np.ones((2, 4))
    logp, old = np.array([[.5, 0., 0., 0.], [.5, .5, .5, .5]]), np.zeros((2, 4))      # 第一条回答只有 1 个 token 的比值越界
    token = losses.policy_term(logp, old, adv, mask, "clip")[3]
    sequence = losses.policy_term(logp, old, adv, mask, "seq-clip")[3]
    assert token["partial_clip_frac"] == .5 and token["clip_frac"] == pytest.approx(5 / 8)
    assert sequence["partial_clip_frac"] == 0 and sequence["clip_frac"] == .5        # 几何平均：e^0.125 没越界，e^0.5 越界


def test_presets_apply_and_explicit_arguments_win():
    dapo = make_config("dapo")
    assert (dapo.clip_ratio_high, dapo.kl_coef, dapo.dynamic_sampling, dapo.surrogate) == (.28, 0., True, "clip")
    assert make_config("dapo", kl_coef=.5, dynamic_sampling=False).kl_coef == .5
    assert make_config("gspo").surrogate == "seq-clip" and make_config("gipo").surrogate == "gauss"
    assert make_config("gigpo").step_adv_weight == 1. and make_config("grpo") == LLMRLConfig(algo="grpo")
    with pytest.raises(ValueError):
        LLMRLConfig(algo="ppo", replay=4)


def test_dynamic_sampling_keeps_only_groups_with_both_outcomes():
    task, rng = DigitSumTask(), np.random.default_rng(0)
    policy, config = TabularPolicy(task, seed=1234), make_config("dapo", group_size=4)
    prompt_ids = np.repeat(np.arange(len(task.targets)), 4)
    rollout = policy.sample(prompt_ids, rng)
    correct = task.reward(prompt_ids, rollout.tokens, rollout.mask)
    kept, kept_correct, generated = informative_groups(config, policy, task, rng, rollout, correct)
    per_group = kept_correct.reshape(-1, 4).sum(1)
    assert np.all((per_group > 0) & (per_group < 4)) and len(kept_correct) <= len(correct)
    assert generated % len(correct) == 0 and generated >= len(correct)
    np.testing.assert_array_equal(task.reward(kept.prompt_ids, kept.tokens, kept.mask), kept_correct)
    assert np.all(kept.prompt_ids.reshape(-1, 4) == kept.prompt_ids.reshape(-1, 4)[:, :1])      # 一组 = 同一道题


def test_step_advantages_compare_tokens_that_start_from_the_same_state():
    # 一组 2 条回答：都从 (位置 0, 和 0) 出发；第 2 个 token 处的状态不同 → 没有同伴
    tokens = np.array([[1, 4, 4], [2, 1, 4]])
    mask = np.array([[1., 1., 0.], [1., 1., 1.]])
    partial = np.array([[0, 1, 0], [0, 2, 3]])
    rollout = Rollout(np.zeros(2, dtype=int), tokens, mask, partial, np.zeros((2, 3)))
    rewards, gamma = np.array([1., 0.]), .5
    adv, grouped = step_advantages(rollout, rewards, 2, gamma, "state", grpo_advantages)
    expected = grpo_advantages([gamma ** 1 * 1., 0.])                    # 第一条回答还剩 1 步到结尾
    np.testing.assert_allclose(adv[:, 0], expected)
    assert grouped.tolist() == [[True, False, False], [True, False, False]] and np.all(adv[:, 1:] == 0)
    # 按"完全相同的前缀"分组：位置 0 的前缀都是空的，结果相同
    np.testing.assert_allclose(step_advantages(rollout, rewards, 2, gamma, "history", grpo_advantages)[0], adv)


def test_success_probability_matches_monte_carlo():
    task = DigitSumTask(max_len=5, targets=(2, 4))
    policy = train(make_config("grpo", steps=15), verbose=False, task=task)[0]
    n = 40_000
    rollout = policy.sample(np.repeat(np.arange(2), n), np.random.default_rng(0))
    sampled = task.reward(rollout.prompt_ids, rollout.tokens, rollout.mask).reshape(2, n).mean(1)
    np.testing.assert_allclose(success_probability(policy), sampled, atol=.01)


@pytest.mark.parametrize("algo", ALL_ALGOS)
def test_every_algorithm_trains_and_logs(algo):
    history = train(make_config(algo, steps=6, group_size=4), verbose=False)[2]
    assert len(history) == 7 and history[-1]["generated"] >= 6 * 4 * 12
    assert all(0 <= record["exact_acc"] <= 1 and record["update_kl"] >= 0 for record in history[:-1])
    updated = [record for record in history[:-1] if "pg_loss" in record]
    for record in updated:
        assert record["pg_loss"] + record["kl_term"] + record["entropy_term"] == pytest.approx(record["actor_loss"])
    if algo == "gigpo":
        assert 0 < updated[0]["step_grouped"] <= 1
    if algo == "gspo":
        assert all(record["partial_clip_frac"] == 0 for record in updated)


def test_replay_reuses_recent_batches_and_default_is_unchanged():
    on_policy = train(make_config("gipo", steps=5), verbose=False)[2]
    replayed = train(make_config("gipo", steps=5, replay=3), verbose=False)[2]
    assert [r["generated"] for r in replayed] == [r["generated"] for r in on_policy]     # 采样量不变，只是多用旧数据
    assert replayed[0]["exact_acc"] == on_policy[0]["exact_acc"] and replayed[-1]["exact_acc"] != on_policy[-1]["exact_acc"]


def test_wandb_logger_sends_every_step(monkeypatch):
    logged = []
    stub = types.SimpleNamespace(init=lambda **kwargs: types.SimpleNamespace(
        log=lambda record, step: logged.append((step, record["exact_acc"])), finish=lambda: logged.append("finished")))
    monkeypatch.setitem(sys.modules, "wandb", stub)
    on_step, finish = wandb_logger("test", {"algo": "dapo"})
    train(make_config("dapo", steps=4, group_size=4), verbose=False, on_step=on_step)
    finish()
    assert [item[0] for item in logged[:-1]] == [0, 1, 2, 3] and logged[-1] == "finished"


# ---------------------------------------------------------------- experiments/group_po.py

TINY = {"task": {"max_len": 4, "targets": (1, 3)}, "prior": {}}


def test_digitsum_as_a_tabular_mdp_is_solved_by_dp_and_q_learning():
    accuracy, sweeps = group_po.dp_accuracy(TINY)
    assert accuracy == 1. and sweeps > 1
    curve = group_po.value_control("q-learning", TINY, seed=0, episodes_per_prompt=400)
    assert curve[0].tolist() == [0., 0.] and curve[-1].tolist() == [800., 1.]
    for method in ("sarsa", "mc"):
        assert group_po.value_control(method, TINY, seed=0, episodes_per_prompt=400)[-1, 1] == 1.


def test_lake_exact_scores_the_shortest_path_and_a_wall_bumping_policy():
    logits = np.zeros((16, 4))
    for state, action in ((0, 1), (4, 1), (8, 2), (9, 1), (13, 2), (14, 2)):       # 下 下 右 下 右 右
        logits[state, action] = 50.
    success, steps = group_po.lake_exact(logits, 50)
    assert success == pytest.approx(1.) and steps == pytest.approx(6.)
    assert group_po.lake_exact(logits, 50, greedy=True) == pytest.approx((1., 6.))
    assert group_po.lake_exact(np.zeros((16, 4)), 50, greedy=True)[0] == 0.          # argmax 恒为"左"：原地撞墙


def test_lake_run_records_groups_and_step_level_credit():
    grpo = group_po.lake_run("grpo", 0, iters=4)
    gigpo = group_po.lake_run("gigpo", 0, iters=4)
    unique = group_po.lake_run("gigpo", 0, iters=4, noise=10 ** 9)
    assert [r["episodes"] for r in grpo] == [0, 32, 64, 96, 128]
    assert all(r["grouped"] == 0 for r in grpo[:-1]) and gigpo[0]["grouped"] > .9 and unique[0]["grouped"] < .01
    assert grpo[0]["success"] == gigpo[0]["success"] == pytest.approx(group_po.lake_exact(np.zeros((16, 4)), 50)[0])


def test_replay_run_reports_how_much_gradient_old_data_keeps():
    result = group_po.replay_run(0, replay=4, steps=1024, rollout_steps=256)
    unlimited = group_po.replay_run(0, surrogate="none", replay=2, steps=1024, rollout_steps=256)
    assert len(result["records"]) == 4 and result["episodes"][-1, 0] <= 1024
    assert np.isnan(result["records"][0]["kept_old"]) and 0 <= result["records"][-1]["kept_old"] <= 1
    assert all(record["kept_new"] == 1 for record in unlimited["records"])


def test_small_helpers():
    index, values = group_po.rolling([[1., 3., np.nan, 5.]], 2)
    assert index.tolist() == [1, 2, 3] and values.tolist() == [[2., 3., 5.]]
    runs = [[{"generated": 8}, {"generated": 24}, {"generated": 24}]]
    assert group_po.samples_before(runs).tolist() == [[0., 8., 24.]]
    np.testing.assert_allclose(group_po.group_normalize([0., 1.]), grpo_advantages([0., 1.]))
    assert group_po.first_reaching([.1, .5, .9], .5) == 1 and group_po.first_reaching([.1], .5) is None


@pytest.mark.parametrize("part", list(group_po.PARTS))
def test_each_figure_from_a_tiny_budget(part, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(_common, "OUTPUT", tmp_path)
    monkeypatch.setattr(group_po, "_REPLAY_CACHE", {})
    budget = group_po.budget(seeds=(0, 1), steps=12, steps_long=12, lake_seeds=(0, 1), lake_iters=4, replay_seeds=(0,),
                             replay_steps=1024)
    collect, plot, report = group_po.PARTS[part]
    runner, pyplot = group_po.Runner(workers=1), _common.plt()
    group_po.setup(pyplot)
    data = collect(budget, runner)
    report(data, budget)
    path = plot(pyplot, data, budget)
    pyplot.close("all")
    assert path.parent == tmp_path and path.stat().st_size > 10_000 and capsys.readouterr().out
