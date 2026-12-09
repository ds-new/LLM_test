"""Shared prefix, branching mid-way (SW_BRANCH=1): trunk publishes its first t steps, the other samples of the group
replay them (no generation, loss mask 0) and continue on their own."""
import asyncio, enum, os, sys, types  # noqa: E401

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_sw2 import GOLD_BOIL, FakeTokenizer, G, SWEpisode, assistant_text, cli, sw_rewards  # noqa: E402,F401

SPEC = {"task": "boil", "var": 0, "gold_len": 6, "step_limit": 12}
TEXTS = [assistant_text("t", "act", {"command": c}) for c in GOLD_BOIL]


class _St(enum.Enum):
    COMPLETED = 1; TRUNCATED = 2; ABORTED = 3  # noqa: E702


@pytest.fixture()
def rig(monkeypatch, cli):
    m = types.ModuleType("slime.utils.types"); m.Sample = type("S", (), {"Status": _St})  # noqa: E702
    for name in ("slime", "slime.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "slime.utils.types", m)
    tok = FakeTokenizer()
    calls = []

    async def post(url, payload):  # a deterministic policy: the k-th gold command after k tool responses
        k = tok.decode(payload["input_ids"]).count("<tool_response>")
        calls.append(k)
        await asyncio.sleep(0.001 * (1 + len(calls) % 3))
        ids = tok.encode(TEXTS[min(k, len(TEXTS) - 1)])
        return {"meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[-0.1, i, None] for i in ids]}}
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, post, "x"))
    monkeypatch.setenv("SW_BRANCH", "1")
    G.Branch.groups.clear()
    return tok, calls


def _mk(i, label="sw-train-boil-0"):
    return types.SimpleNamespace(index=i, label=label, metadata={"sw": dict(SPEC)}, rollout_id=None, status=None,
                                 remove_sample=False, group_index=None)


ARGS = types.SimpleNamespace(n_samples_per_prompt=4, rollout_max_context_len=12288)


def _run(samples, evaluation=False):
    async def go():
        return await asyncio.gather(*[G.generate(ARGS, s, {}, evaluation=evaluation) for s in samples])
    return asyncio.run(go())


def test_branches_share_the_prefix_and_only_train_after_it(rig, monkeypatch):
    tok, calls = rig
    monkeypatch.setattr(G.Branch, "draw", staticmethod(lambda sample, gold_len: 3))
    out = _run([_mk(i) for i in (9, 8, 10, 11)])  # the trunk (index 8) is not scheduled first
    by = {s.index: s for s in out}
    trunk = by[8]
    assert all(s.metadata["sw_ep"]["summary"]["success"] for s in out)
    infos = {i: s.metadata["sw_ep"]["branch"] for i, s in by.items()}
    assert infos[8] == {"trunk": True, "t": 3, "fallback": None}
    assert all(infos[i] == {"trunk": False, "t": 3, "fallback": None} for i in (9, 10, 11))
    L = trunk.metadata["sw_ep"]["turns"][3]["span"][0]          # first generated token of the 4th step
    for s in out:
        assert s.tokens == trunk.tokens and s.loss_mask[:L] == [0] * L   # same policy -> same episode
        assert s.loss_mask[L:] == trunk.loss_mask[L:] and sum(s.loss_mask[L:]) > 0
        assert [t["span"] for t in s.metadata["sw_ep"]["turns"]] == [t["span"] for t in trunk.metadata["sw_ep"]["turns"]]
        ep = s.metadata["sw_ep"]
        assert abs(sum(t["reward"] for t in ep["turns"]) - ep["summary"]["return"]) < 1e-12
    # the three branches did not generate the three shared steps: 6 calls for the trunk, 3 for each branch
    assert len(calls) == 6 + 3 * 3 and sorted(calls) == sorted([0, 1, 2] + [3, 4, 5] * 4)
    assert G.Branch.groups == {}
    m = sw_rewards.metrics(out)
    assert m["finrl/sw_branch_rate"] == 1.0 and m["finrl/sw_branch_t"] == 3.0 and m["finrl/sw_branch_diverged"] == 0.0


def test_branch_step_zero_and_short_trunk_are_ordinary_episodes(rig, monkeypatch):
    tok, calls = rig
    for t_star, why in ((0, "start"), (50, "trunk_ended")):
        calls.clear()
        monkeypatch.setattr(G.Branch, "draw", staticmethod(lambda sample, gold_len, t=t_star: t))
        out = _run([_mk(i) for i in (4, 5, 6, 7)])
        for s in out:
            b = s.metadata["sw_ep"]["branch"]
            assert b["t"] == 0 and b["fallback"] == why and s.metadata["sw_ep"]["summary"]["success"]
            gen = [m for m in s.loss_mask if m]
            assert len(gen) == sum(len(tok.encode(x)) for x in TEXTS)     # every generated token is trained
        assert len(calls) == 6 * 4 and G.Branch.groups == {}


def test_draw_is_uniform_over_the_gold_length_and_reproducible():
    d = [G.Branch.draw(_mk(i), 6) for i in range(0, 4000, 8)]
    assert set(d) == set(range(6)) and d == [G.Branch.draw(_mk(i), 6) for i in range(0, 4000, 8)]
    assert all(380 / 6 * 0.6 < d.count(k) < 500 / 6 * 1.4 for k in range(6))


def test_replay_that_the_environment_does_not_reproduce_is_reported(rig, cli):
    tok, calls = rig
    snaps = {}
    ep = SWEpisode(dict(SPEC), cli)
    asyncio.run(G.run_episode(G._RUNTIME, ep, {}, 12288, 256, on_step=lambda k, f: snaps.setdefault(k, f())))
    assert sorted(snaps) == [0, 1, 2, 3, 4, 5] and snaps[0]["len"] == 0 and len(snaps[3]["steps"]) == 3
    good = snaps[3]
    r = asyncio.run(G.run_episode(G._RUNTIME, SWEpisode(dict(SPEC), cli), {}, 12288, 256, prefix=good))
    assert not r.get("diverged") and r["resp_ids"][:good["len"]] == good["resp"] and r["mask"][:good["len"]] == [0] * good["len"]
    bad = dict(good, steps=[(t, f, ["something else"], *rest) for t, f, c, *rest in good["steps"]])
    ep2 = SWEpisode(dict(SPEC), cli)
    assert asyncio.run(G.run_episode(G._RUNTIME, ep2, {}, 12288, 256, prefix=bad)) == {"aborted": False, "diverged": True}
    assert ep2.done


def test_evaluation_and_switch_off_do_not_branch(rig, monkeypatch):
    out = _run([_mk(i) for i in (0, 1)], evaluation=True)
    assert all("branch" not in s.metadata["sw_ep"] for s in out)
    monkeypatch.setenv("SW_BRANCH", "0")
    out = _run([_mk(i) for i in (0, 1)])
    assert all("branch" not in s.metadata["sw_ep"] for s in out)
