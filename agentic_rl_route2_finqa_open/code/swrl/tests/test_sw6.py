"""SW_BRANCH=2 + SW_CREDIT=branch: the prefix is trained too (two-level credit), half of the group runs from the start."""
import asyncio, json, os, sys, types  # noqa: E401

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_sw2 import G, sw_rewards  # noqa: E402,F401
from test_sw5 import ARGS, TEXTS, _mk, _run, cli, rig  # noqa: E402,F401

PA = types.SimpleNamespace(n_samples_per_prompt=4, rollout_batch_size=1, start_rollout_id=0,
                           custom_advantage_function_path="step_slime.token_advantages",
                           custom_pg_loss_reducer_function_path="x")


def test_roles_masks_and_generation_in_mode_2(rig, monkeypatch):
    tok, calls = rig
    monkeypatch.setenv("SW_BRANCH", "2")
    monkeypatch.setattr(G.Branch, "draw", staticmethod(lambda sample, gold_len: 3))
    out = _run([_mk(i) for i in (9, 11, 8, 10)])
    by = {s.index: s for s in out}
    b = {i: s.metadata["sw_ep"]["branch"] for i, s in by.items()}
    assert [b[i]["role"] for i in (8, 9, 10, 11)] == ["trunk", "scratch", "branch", "branch"]
    assert b[8]["t"] == 3 and b[9]["t"] == 0 and b[9]["fallback"] is None and b[10]["t"] == b[11]["t"] == 3
    trunk = by[8]
    L = trunk.metadata["sw_ep"]["turns"][3]["span"][0]
    assert b[8]["prefix_len"] == b[10]["prefix_len"] == b[11]["prefix_len"] == L and "prefix_len" not in b[9]
    n_gen = sum(len(tok.encode(x)) for x in TEXTS)
    assert sum(trunk.loss_mask) == n_gen and sum(trunk.loss_mask[:L]) > 0        # the trunk's prefix is trained
    assert sum(by[9].loss_mask) == n_gen and by[9].tokens == trunk.tokens        # an ordinary episode
    for i in (10, 11):
        assert by[i].tokens == trunk.tokens and by[i].loss_mask[:L] == [0] * L and by[i].loss_mask[L:] == trunk.loss_mask[L:]
    assert len(calls) == 6 + 6 + 3 + 3 and G.Branch.groups == {}
    m = sw_rewards.metrics(out)
    assert m["finrl/sw_branch_rate"] == 0.75 and m["finrl/sw_branch_scratch"] == 0.25


def test_scratch_count_and_mode_1_unchanged(rig, monkeypatch):
    a8 = types.SimpleNamespace(n_samples_per_prompt=8)
    assert G.Branch.scratch(a8) == 4
    monkeypatch.setenv("SW_BRANCH_SCRATCH", "2")
    assert G.Branch.scratch(a8) == 2
    monkeypatch.setenv("SW_BRANCH_SCRATCH", "99")
    assert G.Branch.scratch(a8) == 7
    monkeypatch.delenv("SW_BRANCH_SCRATCH")
    monkeypatch.setattr(G.Branch, "draw", staticmethod(lambda sample, gold_len: 2))
    out = _run([_mk(i) for i in (4, 5, 6, 7)])                                   # SW_BRANCH=1 (fixture)
    for s in out:
        bb = s.metadata["sw_ep"]["branch"]
        assert set(bb) == {"trunk", "t", "fallback"} and bb["t"] == 2
    L = out[0].metadata["sw_ep"]["turns"][2]["span"][0]
    assert all(s.loss_mask[:L] == [0] * L for s in out)                          # mode 1: nobody trains the prefix


def _s(i, R, role, t=0, prefix_len=None, L=10, fallback=None, ep=True):
    b = {"trunk": role == "trunk", "t": t, "fallback": fallback, "role": role}
    if prefix_len is not None:
        b["prefix_len"] = prefix_len
    return types.SimpleNamespace(index=i, label="x", group_index=None, response_length=L, loss_mask=[1, 0] * (L // 2),
                                 reward={"score": R}, remove_sample=not ep, teacher_log_probs=None,
                                 metadata={"sw_ep": {"branch": b}} if ep else {})


def test_two_level_credit(monkeypatch, tmp_path):
    monkeypatch.setenv("SW_CREDIT", "branch")
    monkeypatch.setenv("SW_TRACE_DIR", str(tmp_path))
    S = [_s(0, 1.0, "trunk", 3, 4), _s(1, 0.0, "scratch"), _s(2, 2.0, "branch", 3, 4), _s(3, 0.0, "branch", 3, 4),
         # second group: the trunk ended before its branch step -> ordinary
         _s(4, 1.0, "trunk", 0, None, fallback="trunk_ended"), _s(5, 0.0, "scratch"),
         _s(6, 2.0, "branch", 0, fallback="trunk_ended"), _s(7, 1.0, "branch", 0, fallback="trunk_ended"),
         # third group: one branch diverged (ran from the start), one sample aborted
         _s(8, 2.0, "trunk", 2, 6), _s(9, 0.0, "scratch", ep=False), _s(10, 0.0, "branch", 0, fallback="diverged"),
         _s(11, 1.0, "branch", 2, 6)]
    raw, scal = sw_rewards.reward_post_process(PA, S)
    assert raw == [1, 0, 2, 0, 1, 0, 2, 1, 2, 0, 0, 1]
    v0, vt = 0.5, 1.0                                                 # start: {trunk 1, scratch 0}; branch state: {1, 2, 0}
    assert S[0].teacher_log_probs == [vt - v0] * 4 + [1.0 - vt] * 6 and scal[0] == 1.0 - v0
    assert S[1].teacher_log_probs == [0.0 - v0] * 10
    assert S[2].teacher_log_probs == [0.0] * 4 + [2.0 - vt] * 6 and S[3].teacher_log_probs == [0.0] * 4 + [-vt] * 6
    assert [s.teacher_log_probs for s in S[4:8]] == [[r - 1.0] * 10 for r in (1.0, 0.0, 2.0, 1.0)]
    v0, vt = 1.0, 1.5                                                 # start: {trunk 2, diverged 0}; state: {2, 1}
    assert S[8].teacher_log_probs == [vt - v0] * 6 + [2.0 - vt] * 4
    assert S[9].teacher_log_probs == [0.0] * 10 and scal[9] == 0.0    # aborted: no credit, not in any mean
    assert S[10].teacher_log_probs == [-v0] * 10 and S[11].teacher_log_probs == [0.0] * 6 + [1.0 - vt] * 4
    for s in S:
        assert len(s.teacher_log_probs) == s.response_length
    rows = [json.loads(x) for x in open(tmp_path / "branch_adv.jsonl")]
    assert [(r["t"], r["n_start"], r["n_shared"]) for r in rows] == [(3, 2, 2), (0, 4, 0), (2, 2, 1)]
    tr = rows[0]["members"][0]
    assert tr["role"] == "trunk" and abs(tr["A_prefix"] + tr["A"] - (tr["R"] - rows[0]["V0"])) < 1e-12
    assert tr["prefix_train_tokens"] == 2 and rows[0]["members"][2]["prefix_train_tokens"] == 2  # fake masks, see _s


def test_nobody_followed_the_trunk_is_an_ordinary_group(monkeypatch):
    monkeypatch.setenv("SW_CREDIT", "branch")
    monkeypatch.delenv("SW_TRACE_DIR", raising=False)
    S = [_s(0, 1.0, "trunk", 3, 4), _s(1, 0.0, "scratch"), _s(2, 2.0, "branch", 0, fallback="diverged"),
         _s(3, 1.0, "branch", 0, fallback="timeout")]
    sw_rewards.reward_post_process(PA, S)
    assert [s.teacher_log_probs for s in S] == [[r - 1.0] * 10 for r in (1.0, 0.0, 2.0, 1.0)]


def test_branch_credit_refuses_a_run_without_the_token_advantage_hook(monkeypatch):
    monkeypatch.setenv("SW_CREDIT", "branch")
    bad = types.SimpleNamespace(n_samples_per_prompt=4, custom_advantage_function_path=None)
    with pytest.raises(ValueError):
        sw_rewards.reward_post_process(bad, [_s(0, 1.0, "trunk", 0)])


def test_end_to_end_generate_then_credit(rig, monkeypatch, tmp_path):
    tok, calls = rig
    monkeypatch.setenv("SW_BRANCH", "2")
    monkeypatch.setenv("SW_CREDIT", "branch")
    monkeypatch.setenv("SW_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(G.Branch, "draw", staticmethod(lambda sample, gold_len: 2))
    out = sorted(_run([_mk(i) for i in (0, 1, 2, 3)]), key=lambda s: s.index)
    for s, R in zip(out, (1.0, 0.0, 2.0, 0.0)):
        s.reward = {"score": R}
        s.response_length = len(s.loss_mask)
        s.teacher_log_probs = None
    raw, scal = sw_rewards.reward_post_process(PA, out)
    p = out[0].metadata["sw_ep"]["branch"]["prefix_len"]
    assert 0 < p < out[0].response_length
    a = out[0].teacher_log_probs
    assert a[:p] == [0.5] * p and a[p:] == [0.0] * (len(a) - p)      # V0 = .5, Vt = 1: prefix +.5, own continuation 0
    assert out[2].teacher_log_probs[p:] == [1.0] * (out[2].response_length - p)
    trained = [x for x, m in zip(out[2].teacher_log_probs, out[2].loss_mask) if m]
    assert trained and set(trained) == {1.0}                          # a branch is only trained after the prefix
    assert set(out[1].teacher_log_probs) == {-0.5}
