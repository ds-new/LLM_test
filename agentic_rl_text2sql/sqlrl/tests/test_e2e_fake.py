"""End-to-end fake run through slime's *real* rollout and batching code (no GPU, no model):

  slime.rollout.sglang_rollout.generate_and_rm_group     (loads our hooks by path, list[Sample] branch)
  slime.observability.rollout_data_utils.validate_rollout_id_annotated + flattening (ray/rollout.py:559-568)
  slime.data.batch_builder.BatchBuilder.convert          (calls our --custom-reward-post-process-path)
  slime.utils.dp_schedule.build_dp_schedule              (with --balance-data and dynamic batch size)

and then the trainer math (GRPO returns + per-rollout loss reducer) in numpy (slime_reference.py).
"""

import asyncio
import itertools
import re

import numpy as np
import pytest
import slime_stubs

slime_stubs.install()

from fakes import FakeSGLang, FakeTokenizer, install_runtime, make_args, tool_call  # noqa: E402
from slime_reference import token_gradient_weights  # noqa: E402

from prompting import IM_END  # noqa: E402
from slime.utils.types import Sample  # noqa: E402

DATA = [
    ("How many singers are from France?", "SELECT count(*) FROM singer WHERE country = 'France'"),
    ("List the names and ages of singers from France.", "SELECT name, age FROM singer WHERE country = 'France'"),
    ("Which concerts were held in 2014? Give their names.", "SELECT concert_name FROM concert WHERE year = 2014"),
]
N = 4  # n_samples_per_prompt


def _variant_policy():
    """Each new trajectory takes the next behaviour variant; later turns read it back from the context."""
    counter = itertools.count()
    golds = dict(DATA)

    def pol(q, turn, ctx):
        m = re.findall(r"Plan v(\d)", ctx)
        v = int(m[0]) if m else next(counter) % 5
        gold = golds[q]
        plan = f"Plan v{v}."
        scripts = {
            0: [tool_call("submit_sql", gold, pre=plan)],
            1: [tool_call("execute_sql", "SELECT * FROM singer LIMIT 3", pre=plan),
                tool_call("execute_sql", gold), tool_call("submit_sql", gold)],
            2: [tool_call("execute_sql", "SELECT nope FROM singer", pre=plan), tool_call("submit_sql", "SELECT 1")],
            3: [plan + " I think the answer is 3." + IM_END],
            4: [tool_call("execute_sql", "SELECT name FROM singer", pre=plan)] * 10,
        }[v]
        return scripts[turn] if turn < len(scripts) else "done" + IM_END

    return pol


def _make_args(toy_root, group, segment=True, **extra):
    base = dict(
        sqlrl_db_root=toy_root,
        sqlrl_group=group,
        sqlrl_segment=segment,
        sqlrl_max_turns=4,
        custom_generate_function_path="generate_sql.generate",
        custom_rm_path="rewards.reward_sql",
        custom_reward_post_process_path="rewards.reward_post_process",
        custom_convert_samples_to_train_data_path=None,
        group_rm=False,
        mask_offpolicy_in_partial_rollout=False,
        rollout_sample_hook_path=[],
        sglang_enable_deterministic_inference=False,
        n_samples_per_prompt=N,
        rollout_batch_size=len(DATA),
        global_batch_size=len(DATA) * N,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=4096,
        balance_data=True,
        balance_by_flops=False,
        micro_batch_size=1,
        rollout_data_transport="object-store",
        # qwen3-4B shape for the FLOPs-based balancing (scripts/models/qwen3-4B.sh)
        hidden_size=2560, num_attention_heads=32, num_query_groups=8, vocab_size=151936,
        ffn_hidden_size=9728, num_layers=36, num_experts=None, kv_channels=128, swiglu=True,
    )
    base.update(extra)
    return make_args(**base)


def _run_rollout(toy_root, group, segment=True, **extra):
    from slime.rollout.sglang_rollout import generate_and_rm_group
    from slime_stubs import install_generate_state

    fake = FakeSGLang(_variant_policy())
    install_runtime(fake)
    args = _make_args(toy_root, group, segment, **extra)

    async def main():
        install_generate_state(args, fake.tok)
        groups = []
        idx = 0
        for gi, (q, gold) in enumerate(DATA):
            grp = []
            for _ in range(N):
                grp.append(Sample(index=idx, group_index=gi, prompt=q, label=gold, metadata={"db_id": "concert"}))
                idx += 1
            groups.append(grp)
        # sequential per group keeps the variant assignment deterministic
        out = []
        for g in groups:
            out.append(await generate_and_rm_group(args, g, {"max_new_tokens": 2048, "temperature": 1.0}))
        return out

    return args, asyncio.run(main())


def _flatten(args, data):
    from slime.observability.rollout_data_utils import validate_rollout_id_annotated

    validate_rollout_id_annotated(data)
    while data and isinstance(data[0], list):
        data = list(itertools.chain.from_iterable(data))
    return data


def _convert(args, flat):
    from slime.data.batch_builder import BatchBuilder

    bb = BatchBuilder(args)
    return bb.convert(flat)


@pytest.mark.parametrize("group", ["A", "B", "C"])
def test_e2e_rollout_convert_schedule(toy_root, group):
    args, data = _run_rollout(toy_root, group)
    assert all(isinstance(m, list) for g in data for m in g)  # list[Sample] per trajectory
    flat = _flatten(args, data)
    td = _convert(args, flat)
    n_traj = len(DATA) * N
    assert len(set(td["rollout_ids"])) == n_traj and len(flat) > n_traj  # several segments per trajectory

    # per-rollout denominators: total trainable tokens of the whole trajectory
    by_rid = {}
    for rid, m in zip(td["rollout_ids"], td["loss_masks"]):
        by_rid[rid] = by_rid.get(rid, 0) + sum(m)
    assert td["rollout_mask_sums"] == [by_rid[r] for r in td["rollout_ids"]]

    # schedule: real build_dp_schedule, dp=2, balance-data, dynamic batch
    from slime.utils.dp_schedule import build_dp_schedule

    total_lengths = [len(t) for t in td["tokens"]]
    parts, mbs, nmb, gbs = build_dp_schedule(
        args, {"dp_size": 2, "cp_size": 1, "vpp_size": 1, "microbatch_group_size_per_vp_stage": 1},
        total_lengths, global_batch_size=n_traj // 2, rollout_indices=td["rollout_ids"],
    )
    placed = sorted(i for p in parts for i in p)
    assert placed == list(range(len(flat)))  # every segment trained exactly once
    # siblings of one rollout land in the same training step
    step_of = {}
    for r in range(2):
        cursor = 0
        for step, n in enumerate(nmb):
            for mb in mbs[r][cursor : cursor + n]:
                for local in mb:
                    step_of[parts[r][local]] = step
            cursor += n
    for rid in set(td["rollout_ids"]):
        steps = {step_of[i] for i, x in enumerate(td["rollout_ids"]) if x == rid}
        assert len(steps) == 1

    # trainer-side weights per token == intended per-turn advantage / trajectory tokens / #rollouts
    w = token_gradient_weights(td, n_traj)
    for i, s in enumerate(flat):
        r = s.reward
        turn = s.metadata["sqlrl_segment"]["turn"]
        rid = td["rollout_ids"][i]
        grp = [x.reward["score"] for x in flat if x.group_index == s.group_index and x.metadata["sqlrl_segment"]["turn"] == 1]
        mu = float(np.mean(grp))
        expect = -(r["returns"][turn - 1] - mu) / by_rid[rid] / n_traj
        assert np.allclose(w[i], expect)
    # sanity of the behaviours
    acc = {}
    for s in flat:
        acc[s.rollout_id] = s.reward["correct"]
    # variants 0 and 1 are correct: exactly 2 of the first 5 variants per cycle
    assert 0 < sum(acc.values()) < n_traj


def _per_token_weights_by_trajectory(args, data):
    flat = _flatten(args, data)
    td = _convert(args, flat)
    w = token_gradient_weights(td, len(DATA) * N)
    out = {}
    for i, s in enumerate(flat):
        rid = td["rollout_ids"][i]
        out.setdefault(rid, []).append(w[i][np.asarray(td["loss_masks"][i]) > 0])
    return {k: np.concatenate(v) for k, v in out.items()}


@pytest.mark.parametrize("group", ["A", "B"])
def test_segmented_equals_unsplit_for_trajectory_level_groups(toy_root, group):
    a1, d1 = _run_rollout(toy_root, group, segment=True)
    a2, d2 = _run_rollout(toy_root, group, segment=False)
    w1 = _per_token_weights_by_trajectory(a1, d1)
    w2 = _per_token_weights_by_trajectory(a2, d2)
    assert w1.keys() == w2.keys()
    for k in w1:
        assert np.allclose(w1[k], w2[k], atol=1e-12)


def test_C_per_turn_differs_from_scalar(toy_root):
    """Per-turn credit is real: per-token weights differ from the telescoped scalar version."""
    a1, d1 = _run_rollout(toy_root, "C", segment=True)
    w_turn = _per_token_weights_by_trajectory(a1, d1)
    a2, d2 = _run_rollout(toy_root, "C", segment=False, sqlrl_allow_scalar_c=True)
    w_scalar = _per_token_weights_by_trajectory(a2, d2)
    differs = [k for k in w_turn if not np.allclose(w_turn[k], w_scalar[k])]
    assert differs, "expected multi-turn trajectories with non-constant per-turn credit"
    # but turn-1 tokens are identical (G_1 = scalar trajectory return)
    flat = _flatten(a1, d1)
    for s in flat:
        if s.metadata["sqlrl_segment"]["turn"] == 1:
            assert s.reward["returns"][0] == pytest.approx(s.reward["score"])


def test_token_channel_alternative_matches_segment_mode(toy_root):
    """alt_token_channel (unsplit samples, per-token advantages via teacher_log_probs) gives the same
    per-token gradient weights as the default segment mode."""
    from alt_token_channel import token_channel_advantages_numpy

    a1, d1 = _run_rollout(toy_root, "C", segment=True)
    w_seg = _per_token_weights_by_trajectory(a1, d1)

    a2, d2 = _run_rollout(
        toy_root, "C", segment=False, sqlrl_allow_scalar_c=True,
        custom_reward_post_process_path="alt_token_channel.reward_post_process_token_channel",
    )
    flat = _flatten(a2, d2)
    td = _convert(a2, flat)
    assert "teacher_log_probs" in td  # forwarded by slime's convert (batch_builder.py:437-438)
    advs = token_channel_advantages_numpy(td["teacher_log_probs"])
    n_traj = len(DATA) * N
    for i, rid in enumerate(td["rollout_ids"]):
        m = np.asarray(td["loss_masks"][i], dtype=np.float64)
        w = -advs[i] * m / td["rollout_mask_sums"][i] / n_traj
        assert np.allclose(w[m > 0], w_seg[rid])


def test_trajectory_metrics_count_each_trajectory_once(toy_root):
    import rewards

    args, data = _run_rollout(toy_root, "C")
    flat = _flatten(args, data)
    m = rewards.trajectory_metrics(flat)
    n_traj = len(DATA) * N
    assert m["sqlrl/trajectories"] == n_traj and m["sqlrl/segments"] == len(flat)
    per_traj = {}
    for s in flat:
        per_traj[(s.group_index, s.rollout_id)] = s.reward
    exp_acc = sum(r["correct"] for r in per_traj.values()) / n_traj
    exp_turns = sum(r["n_turns"] for r in per_traj.values()) / n_traj
    assert abs(m["sqlrl/acc"] - exp_acc) < 1e-12 and abs(m["sqlrl/n_turns"] - exp_turns) < 1e-12
    # the segment-weighted mean (what slime's own per-sample logging reports) differs when turn counts vary
    seg_acc = sum(s.reward["correct"] for s in flat) / len(flat)
    assert abs(sum(v for k, v in m.items() if k.startswith("sqlrl/turns_frac_")) - 1) < 1e-12
    args.use_tensorboard = False
    assert rewards.rollout_log(0, args, flat, None, 1.0) is False
    assert seg_acc is not None


def test_trace_one_line_per_trajectory(toy_root, tmp_path, monkeypatch):
    import json

    import rewards

    args, data = _run_rollout(toy_root, "B")
    flat = _flatten(args, data)
    monkeypatch.setenv("SQLRL_TRACE_DIR", str(tmp_path))
    args.use_tensorboard = False
    rewards.rollout_log(0, args, flat, None, 1.0)
    lines = [json.loads(l) for l in open(tmp_path / "trace.jsonl")]
    assert len(lines) == len(DATA) * N
    m = rewards.trajectory_metrics(flat)
    assert m["sqlrl/train_tokens"] == sum(len(s.tokens) for s in flat)
    assert all(l["n_tokens"] == max(len(s.tokens) for s in flat if s.rollout_id == l["sample_index"]) for l in lines)
