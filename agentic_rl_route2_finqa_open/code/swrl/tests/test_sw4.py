"""Spurious failures (SWEpisode fault_p): schedule, bookkeeping, replay of demonstrations, evaluation switch."""
import asyncio, os, sys  # noqa: E401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_sw2 import GOLD_BOIL, FakeTokenizer, G, SWEpisode, assistant_text, cli, scripted  # noqa: E402,F401
import sw_env  # noqa: E402

SPEC = {"task": "boil", "var": 0, "gold_len": 6, "step_limit": 40}
ACT = lambda c: assistant_text("t", "act", {"command": c})  # noqa: E731


def _play(cli, cmds, **kw):
    ep = SWEpisode(dict(SPEC), cli, **kw)
    ep.start()
    out = []
    for c in cmds:
        if ep.done:
            break
        out.append(ep.step(c if c.startswith("<") or "tool_call" in c else ACT(c)))
    return ep, out


def test_off_by_default_and_summary_field(cli):
    ep, out = _play(cli, GOLD_BOIL)
    assert ep.summary()["success"] and ep.summary()["n_fault"] == 0 and all("fault" not in r for r, _ in out)


def test_fault_is_not_executed_and_never_twice_in_a_row(cli):
    # p = 1: act steps fail, succeed, fail, succeed, ... (the step after a failure never fails)
    cmds = [c for c in GOLD_BOIL for _ in (0, 1)]
    ep, out = _play(cli, cmds, fault_p=1.0, fault_key="k")
    flags = [bool(r.get("fault")) for r, _ in out]
    assert flags == [True, False] * 6 and ep.summary()["success"] and ep.summary()["n_fault"] == 6
    for (r, cont), f in zip(out, flags):
        if f:
            assert r["score_after"] == r["score_before"] and r["reward"] == 0.0 and not r["invalid"]
            assert cont[0].startswith(sw_env.FAULT_MSG) and r["tool"] == "act" and r["cmd"]
    assert abs(sum(r["reward"] for r in ep.turns) - ep.ret()) < 1e-12 and len(ep.turns) == 12


def test_look_and_inventory_never_fail_and_do_not_reset_the_rule(cli):
    ep = SWEpisode(dict(SPEC), cli, fault_p=1.0, fault_key="k")
    ep.start()
    r1, _ = ep.step(ACT(GOLD_BOIL[0]))                      # fails
    r2, c2 = ep.step(assistant_text("", "look", {}))         # free observation, no draw
    r3, _ = ep.step(ACT(GOLD_BOIL[0]))                      # right after a failure (act-wise): executed
    assert r1.get("fault") and not r2.get("fault") and not r3.get("fault") and not c2[0].startswith(sw_env.FAULT_MSG)
    ep.stop("x")


def test_schedule_depends_only_on_seed_key_and_act_index(cli):
    cmds = ["look around"] * 30

    def sched(key, p=0.3):
        ep, out = _play(cli, cmds, fault_p=p, fault_key=key)
        ep.stop("x")
        return [bool(r.get("fault")) for r, _ in out]
    a, b, c = sched("sw-dev-boil-1"), sched("sw-dev-boil-1"), sched("sw-dev-boil-2")
    assert a == b and a != c and 2 <= sum(a) <= 14
    assert not any(x and y for x, y in zip(a, a[1:]))
    # a different sequence of commands meets the same schedule
    ep, out = _play(cli, ["wait1"] * 30, fault_p=0.3, fault_key="sw-dev-boil-1")
    ep.stop("x")
    assert [bool(r.get("fault")) for r, _ in out] == a


def test_replayed_demonstration_reissues_a_failed_step(cli):
    tok = FakeTokenizer()
    ep = SWEpisode(dict(SPEC), cli, fault_p=1.0, fault_key="k")
    good = [("t", "act", {"command": c}) for c in GOLD_BOIL]
    r = asyncio.run(G.run_demo(G.Runtime(tok, None, "x"), ep, good, 12288))
    assert r is not None and ep.summary()["success"] and len(ep.turns) == 12
    assert [t["cmd"] for t in ep.turns] == [c for c in GOLD_BOIL for _ in (0, 1)]
    assert abs(sum(t["reward"] for t in ep.turns) - ep.summary()["return"]) < 1e-12


def test_generate_reads_the_training_and_evaluation_switches(cli, monkeypatch):
    import types
    seen = []
    real = G.SWEpisode

    def spy(spec, client, **kw):
        seen.append(kw)
        return real(spec, client, **kw)
    monkeypatch.setattr(G, "SWEpisode", spy)
    monkeypatch.setenv("SW_FAULT_P", "0.1")
    monkeypatch.delenv("SW_FAULT_P_EVAL", raising=False)
    tok = FakeTokenizer()
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, scripted([ACT(c) for c in GOLD_BOIL] * 3, tok), "x"))
    import enum

    class St(enum.Enum):
        COMPLETED = 1; TRUNCATED = 2; ABORTED = 3  # noqa: E702
    m = types.ModuleType("slime.utils.types"); m.Sample = type("S", (), {"Status": St})  # noqa: E702
    for name in ("slime", "slime.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "slime.utils.types", m)
    args = types.SimpleNamespace(n_samples_per_prompt=8, rollout_max_context_len=12288)

    def mk(i):
        return types.SimpleNamespace(index=i, label="sw-train-boil-0", metadata={"sw": dict(SPEC)}, rollout_id=None,
                                     status=None, remove_sample=False, group_index=None)
    asyncio.run(G.generate(args, mk(3), {}, evaluation=False))
    asyncio.run(G.generate(args, mk(3), {}, evaluation=True))
    assert seen[0] == {"fault_p": 0.1, "fault_key": "sw-train-boil-0|3"}
    assert seen[1] == {"fault_p": 0.0, "fault_key": "sw-train-boil-0"}
