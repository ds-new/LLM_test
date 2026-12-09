"""Round 8: demonstration mixing in sw_generate (replay of a gold demonstration in one slot of every prompt group)."""
import asyncio, enum, json, os, sys, types  # noqa: E401

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_sw2 import GOLD_BOIL, FakeTokenizer, G, SWEpisode, assistant_text, cli, scripted, sw_rewards  # noqa: E402,F401
from sw_env import IM_END  # noqa: E402

SPEC = {"task": "boil", "var": 0, "gold_len": 6, "step_limit": 12}
GOOD = [("t", "act", {"command": c}) for c in GOLD_BOIL]


class _Status(enum.Enum):
    COMPLETED = 1; TRUNCATED = 2; ABORTED = 3  # noqa: E702


class _Sample:
    Status = _Status


@pytest.fixture()
def slime_stub(monkeypatch):
    m = types.ModuleType("slime.utils.types"); m.Sample = _Sample  # noqa: E702
    for name in ("slime", "slime.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "slime.utils.types", m)


def _mk(idx, label="sw-train-boil-0"):
    return types.SimpleNamespace(index=idx, label=label, metadata={"sw": dict(SPEC)}, rollout_id=None, status=None,
                                 remove_sample=False, group_index=None)


def test_run_demo_equals_sampled_stream(cli):
    tok = FakeTokenizer()
    texts = [assistant_text(*t) for t in GOOD]
    ep1 = SWEpisode(dict(SPEC), cli)
    r1 = asyncio.run(G.run_episode(G.Runtime(tok, scripted(texts, tok), "x"), ep1, {}, 12288, 256))
    ep2 = SWEpisode(dict(SPEC), cli)
    r2 = asyncio.run(G.run_demo(G.Runtime(tok, None, "x"), ep2, GOOD, 12288))
    assert ep2.summary()["success"] and r2["prompt_ids"] == r1["prompt_ids"]
    assert r2["resp_ids"] == r1["resp_ids"] and r2["mask"] == r1["mask"]
    assert set(r2["logps"]) == {0.0} and r2["gen_s"] == 0.0
    assert [t["span"] for t in ep2.turns] == [t["span"] for t in ep1.turns]
    assert abs(sum(t["reward"] for t in ep2.turns) - ep2.summary()["return"]) < 1e-12


def test_run_demo_incomplete_or_too_long_returns_none(cli):
    tok = FakeTokenizer()
    ep = SWEpisode(dict(SPEC), cli)
    assert asyncio.run(G.run_demo(G.Runtime(tok, None, "x"), ep, GOOD[:3], 12288)) is None and ep.done
    ep = SWEpisode(dict(SPEC), cli)
    assert asyncio.run(G.run_demo(G.Runtime(tok, None, "x"), ep, GOOD, 300)) is None and ep.done


def test_generate_slots(cli, monkeypatch, tmp_path, slime_stub):
    tok = FakeTokenizer()
    demo = {"label": "sw-train-boil-0", "ok": True, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}] + [
        {"role": "assistant", "content": th, "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}}]}
        for th, n, a in GOOD]}
    f = tmp_path / "d.jsonl"
    f.write_text(json.dumps(demo) + "\n" + json.dumps(dict(demo, label="sw-train-boil-9", ok=False)) + "\n")
    monkeypatch.setenv("SW_DEMO_FILE", str(f)); monkeypatch.setenv("SW_DEMO_SLOT", "0")  # noqa: E702
    monkeypatch.setattr(G, "_DEMOS", None)
    bad = ["x" + IM_END] * 40
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, scripted(bad, tok), "x"))
    args = types.SimpleNamespace(n_samples_per_prompt=8, rollout_max_context_len=12288)
    s0 = asyncio.run(G.generate(args, _mk(16), {}))                      # slot 0 of a group -> the demonstration
    assert s0.metadata["sw_ep"].get("demo") is True and s0.metadata["sw_ep"]["summary"]["success"]
    assert len(s0.loss_mask) == s0.response_length == len(s0.rollout_log_probs) and set(s0.rollout_log_probs) == {0.0}
    assert s0.status is _Status.COMPLETED
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, scripted(bad, tok), "x"))
    s1 = asyncio.run(G.generate(args, _mk(17), {}))                      # other slots are sampled
    assert "demo" not in s1.metadata["sw_ep"] and not s1.metadata["sw_ep"]["summary"]["success"]
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, scripted(bad, tok), "x"))
    s2 = asyncio.run(G.generate(args, _mk(16), {}, evaluation=True))     # never in evaluation
    assert "demo" not in s2.metadata["sw_ep"]
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, scripted(bad, tok), "x"))
    s3 = asyncio.run(G.generate(args, _mk(16, "sw-train-boil-5"), {}))   # no demonstration for this label -> sampled
    assert "demo" not in s3.metadata["sw_ep"]
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, scripted(bad, tok), "x"))
    s4 = asyncio.run(G.generate(args, _mk(16, "sw-train-boil-9"), {}))   # a not-ok demonstration is not loaded
    assert "demo" not in s4.metadata["sw_ep"]
    monkeypatch.setenv("SW_DEMO_SLOT", "-1")                             # off
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, scripted(bad, tok), "x"))
    s5 = asyncio.run(G.generate(args, _mk(16), {}))
    assert "demo" not in s5.metadata["sw_ep"]
    # a demonstration whose replay fails falls back to sampling
    monkeypatch.setenv("SW_DEMO_SLOT", "0")
    monkeypatch.setattr(G, "_DEMOS", {"sw-train-boil-0": GOOD[:3]})
    good_texts = [assistant_text(*t) for t in GOOD]
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, scripted(good_texts, tok), "x"))
    s6 = asyncio.run(G.generate(args, _mk(8), {}))
    assert "demo" not in s6.metadata["sw_ep"] and s6.metadata["sw_ep"]["summary"]["success"] and {lp for lp, m in zip(s6.rollout_log_probs, s6.loss_mask) if m} == {-0.1}
    # metrics leave the demonstration out; the per-episode advantage uses it in the group mean
    for s in (s0, s1):
        s.reward = asyncio.run(sw_rewards.reward_sw(None, s))
    m = sw_rewards.metrics([s0, s1])
    assert m["finrl/sw_n"] == 1.0 and m["finrl/sw_n_demo"] == 1.0 and m["finrl/sw_success"] == 0.0
    monkeypatch.setenv("SW_CREDIT", "traj")
    raw, adv = sw_rewards.reward_post_process(types.SimpleNamespace(n_samples_per_prompt=2), [s0, s1])
    assert raw[0] > raw[1] and abs(adv[0] + adv[1]) < 1e-12 and adv[0] > 0


def test_run_demo_adds_wait_when_completion_lags(cli):
    """A demonstration cut at the step that completed the task when it was recorded may need one more environment
    tick on replay: up to DEMO_EXTRA_WAITS wait1 steps are appended, worded as the demonstrations' own wait1 steps."""
    assert GOLD_BOIL[-1] == "wait1" and GOOD[-1][2]["command"] == "wait1"
    tok = FakeTokenizer()
    short = GOOD[:-1]
    texts = [assistant_text(*t) for t in short] + [assistant_text(*G.DEMO_WAIT)]
    ep1 = SWEpisode(dict(SPEC), cli)
    r1 = asyncio.run(G.run_episode(G.Runtime(tok, scripted(texts, tok), "x"), ep1, {}, 12288, 256))
    ep2 = SWEpisode(dict(SPEC), cli)
    r2 = asyncio.run(G.run_demo(G.Runtime(tok, None, "x"), ep2, short, 12288))
    assert r2 is not None and ep2.summary()["success"] and len(ep2.turns) == len(short) + 1
    assert ep2.turns[-1]["cmd"] == "wait1" and r2["resp_ids"] == r1["resp_ids"] and r2["mask"] == r1["mask"]
    assert abs(sum(t["reward"] for t in ep2.turns) - ep2.summary()["return"]) < 1e-12
    # still unfinished after the extra waits -> None (the caller samples instead)
    ep3 = SWEpisode(dict(SPEC), cli)
    assert asyncio.run(G.run_demo(G.Runtime(tok, None, "x"), ep3, GOOD[:3], 12288)) is None
    assert len(ep3.turns) == 3 + G.DEMO_EXTRA_WAITS
