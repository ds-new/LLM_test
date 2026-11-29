import asyncio

import pytest
from fakes import FakeSGLang, install_runtime, make_args, tool_call

from prompting import IM_END
from rewards import TurnScore, compute_advantages, group_returns, reward_post_process, reward_sql
from sqlrl_config import SQLRLConfig
from slime.utils.types import Sample

T = [
    TurnScore("execute", True, True, 0.5),
    TurnScore("execute", True, False, 0.0),
    TurnScore("execute", True, True, 0.8),
    TurnScore("submit", True, True, 1.0),
]


def cfg(**kw):
    return SQLRLConfig(**kw)


def test_group_A():
    out = group_returns("A", T, 1.0, cfg(group="A"))
    assert out["score"] == 1.0 and out["returns"] == [1.0] * 4


def test_group_B():
    out = group_returns("B", T, 1.0, cfg(group="B"))
    assert out["score"] == pytest.approx(1.0 + 3 * 0.02 + 0.045 * 2.3)
    assert out["returns"] == [out["score"]] * 4


def test_group_C_zero_policy():
    c = cfg(group="C")
    out = group_returns("C", T, 1.0, c)
    assert out["phi"] == [0.5, 0.0, 0.8, 1.0]
    assert out["turn_rewards"] == pytest.approx([0.2, -0.2, 0.32, 1.08])
    assert out["returns"] == pytest.approx([1.4, 1.2, 1.4, 1.08])
    # telescoping identity (gamma = 1): G_t = R_out + lambda * (Phi_K - Phi_{t-1})
    phi_prev = [0.0] + out["phi"][:-1]
    assert out["returns"] == pytest.approx([1.0 + 0.4 * (1.0 - p) for p in phi_prev])
    assert out["score"] == pytest.approx(1.0 + 0.4 * 1.0)


def test_group_C_hold_policy_and_gamma():
    out = group_returns("C", T, 1.0, cfg(group="C", c_phi_on_error="hold"))
    assert out["phi"] == [0.5, 0.5, 0.8, 1.0] and out["returns"] == pytest.approx([1.4, 1.2, 1.2, 1.08])
    out = group_returns("C", T, 1.0, cfg(group="C", c_gamma=0.5))
    assert out["returns"] == pytest.approx([0.315, 0.23, 0.86, 1.08])


def test_reward_bounds_success_dominates():
    c = cfg()
    caps = c.process_reward_cap()
    assert caps["B_max_process"] <= 0.4 + 1e-9 and caps["C_max_process"] <= 0.4 + 1e-9
    worst_success_B = c.r_correct  # process >= 0
    best_failure_B = c.r_wrong + caps["B_max_process"]
    assert worst_success_B > best_failure_B
    # C: success => Phi_K = 1 => R = 1 + lambda; failure <= lambda * Phi_K < lambda
    assert c.r_correct + c.c_lambda > c.r_wrong + c.c_lambda * 0.999


def _seg(idx, group, turn, reward, n_turns):
    s = Sample(index=idx, group_index=group, rollout_id=idx)
    s.reward = reward
    s.metadata = {"sqlrl_segment": {"turn": turn, "n_turns": n_turns}} if turn else {}
    return s


def test_compute_advantages_C_per_turn_mean_norm():
    c = cfg(group="C")
    r1 = {**group_returns("C", T, 1.0, c), "n_turns": 4}
    r2 = {**group_returns("C", [TurnScore("text", False, False, 0.0)], -0.1, c), "n_turns": 1}
    samples = [_seg(0, 0, t, r1, 4) for t in (1, 2, 3, 4)] + [_seg(1, 0, 1, r2, 1)]
    raw, adv = compute_advantages(samples, c, n_samples_per_prompt=2, rollout_batch_size=1)
    assert raw == pytest.approx([1.4] * 4 + [-0.1])
    assert adv == pytest.approx([0.75, 0.55, 0.75, 0.43, -0.75])


def test_C_requires_segments():
    c = cfg(group="C")
    r1 = {**group_returns("C", T, 1.0, c), "n_turns": 4, "turn": None}
    s = Sample(index=0, group_index=0)
    s.reward = r1
    with pytest.raises(ValueError, match="silently degrade"):
        compute_advantages([s, s], c, 2, 1)
    with pytest.raises(ValueError):
        SQLRLConfig(group="C", segment=False).validate()


@pytest.mark.parametrize("group", ["A", "B"])
@pytest.mark.parametrize("segmented", [False, True])
def test_A_B_match_slime_default_grpo(group, segmented):
    """With adv_norm=std and std_floor=0 our hook == slime's default GRPO (batch_builder.py:207-252)."""
    import random

    from slime_reference import slime_default_post_process

    rng = random.Random(1)
    c = cfg(group=group, adv_norm="std", std_floor=0.0)
    samples = []
    for g in range(3):
        for j in range(4):
            idx = g * 4 + j
            K = rng.randint(1, 4)
            ts = [TurnScore("execute", True, rng.random() < 0.7, rng.random()) for _ in range(K)]
            r = {**group_returns(group, ts, rng.choice([1.0, 0.0, -0.1]), c), "n_turns": K}
            if segmented:
                samples += [_seg(idx, g, t + 1, {**r, "turn": t + 1}, K) for t in range(K)]
            else:
                samples.append(_seg(idx, g, None, {**r, "turn": None}, K))
    args = make_args(reward_key="score", grpo_std_normalization=True, n_samples_per_prompt=4, rollout_batch_size=3)
    raw_ref, adv_ref = slime_default_post_process(samples, args)
    raw, adv = compute_advantages(samples, c, 4, 3)
    assert raw == pytest.approx(raw_ref) and adv == pytest.approx(adv_ref, abs=1e-9)
    # and the mean-only mode == slime with --disable-grpo-std-normalization
    args.grpo_std_normalization = False
    _, adv_ref = slime_default_post_process(samples, args)
    _, adv = compute_advantages(samples, cfg(group=group), 4, 3)
    assert adv == pytest.approx(adv_ref, abs=1e-12)


def test_std_floor_prevents_blowup_for_C():
    c = cfg(group="C", adv_norm="std", std_floor=0.1)
    # all trajectories succeed with the same score; later turns differ -> std = 0
    ts = [TurnScore("execute", True, True, 0.5), TurnScore("submit", True, True, 1.0)]
    r = {**group_returns("C", ts, 1.0, c), "n_turns": 2}
    samples = [_seg(i, 0, t, {**r, "turn": t}, 2) for i in range(4) for t in (1, 2)]
    _, adv = compute_advantages(samples, c, 4, 1)
    assert max(abs(a) for a in adv) <= 0.2 / 0.1 + 1e-6


# ------------------------------------------------------------------ reward_sql on a real (toy) DB
Q2 = "List the names and ages of singers from France."
GOLD2 = "SELECT name, age FROM singer WHERE country = 'France'"


def _traj(toy_root, group):
    fake = FakeSGLang({Q2: [
        tool_call("execute_sql", "SELECT name FROM singer WHERE country = 'France'"),
        tool_call("execute_sql", "SELECT name, age FROM singer"),
        tool_call("submit_sql", GOLD2),
    ]})
    gs = install_runtime(fake)
    args = make_args(sqlrl_db_root=toy_root, sqlrl_group=group)
    s = Sample(index=3, group_index=0, prompt=Q2, label=GOLD2, metadata={"db_id": "concert"})
    segs = asyncio.run(gs.generate(args, s, {"max_new_tokens": 2048}))
    rewards = asyncio.run(reward_sql(args, segs))
    return args, segs, rewards


def test_reward_sql_C_on_db(toy_root):
    _, segs, rw = _traj(toy_root, "C")
    assert [r["turn"] for r in rw] == [1, 2, 3]
    r = rw[0]
    assert r["correct"] == 1 and r["submitted"] == 1 and r["phi"] == pytest.approx([2 / 3, 2 / 3, 1.0])
    assert r["returns"] == pytest.approx([1.4, 1 + 0.4 / 3, 1 + 0.4 / 3])
    assert r["score"] == pytest.approx(1.4)


def test_reward_sql_B_and_A_on_db(toy_root):
    _, _, rw = _traj(toy_root, "B")
    assert rw[0]["score"] == pytest.approx(1.0 + 0.06 + 0.045 * (2 / 3 + 2 / 3 + 1))
    _, _, rw = _traj(toy_root, "A")
    assert rw[0]["score"] == 1.0 and rw[0]["exec_ok_rate"] == 1.0


def test_reward_sql_single_sample_and_wrong_submission(toy_root):
    fake = FakeSGLang({Q2: [tool_call("submit_sql", "SELECT name FROM singer")]})
    gs = install_runtime(fake)
    args = make_args(sqlrl_db_root=toy_root, sqlrl_group="A")
    s = Sample(index=0, group_index=0, prompt=Q2, label=GOLD2, metadata={"db_id": "concert"})
    out = asyncio.run(gs.generate(args, s, {"max_new_tokens": 2048}, evaluation=True))
    r = asyncio.run(reward_sql(args, out))
    assert r["correct"] == 0 and r["submitted"] == 1 and r["score"] == 0.0 and r["turn"] is None


def test_reward_sql_gold_error_marks_remove(toy_root):
    fake = FakeSGLang({Q2: [tool_call("submit_sql", GOLD2)]})
    gs = install_runtime(fake)
    args = make_args(sqlrl_db_root=toy_root)
    s = Sample(index=0, group_index=0, prompt=Q2, label="SELECT broken FROM nowhere", metadata={"db_id": "concert"})
    segs = asyncio.run(gs.generate(args, s, {"max_new_tokens": 2048}))
    r = asyncio.run(reward_sql(args, segs))
    assert r[0]["gold_error"] and all(x.remove_sample for x in segs)


def test_order_by_gold_requires_order(toy_root):
    gold = "SELECT name FROM singer WHERE country = 'France' ORDER BY age"
    fake = FakeSGLang({Q2: [tool_call("submit_sql", "SELECT name FROM singer WHERE country = 'France' ORDER BY age DESC")]})
    gs = install_runtime(fake)
    args = make_args(sqlrl_db_root=toy_root, sqlrl_group="C")
    s = Sample(index=0, group_index=0, prompt=Q2, label=gold, metadata={"db_id": "concert"})
    segs = asyncio.run(gs.generate(args, s, {"max_new_tokens": 2048}))
    r = asyncio.run(reward_sql(args, segs))[0]
    assert r["correct"] == 0 and r["phi"] == [1.0] and r["score"] == pytest.approx(0.0 + 0.4)
