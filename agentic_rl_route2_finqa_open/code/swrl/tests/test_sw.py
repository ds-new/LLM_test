import json, os, sys, threading  # noqa: E401

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import sw_server, sw_data, sw_demos  # noqa: E401,E402
from sw_client import SWClient  # noqa: E402
from sw_env import SWEpisode, call_text, parse_call, step_limit, system_prompt, TEMPLATES  # noqa: E402


@pytest.fixture(scope="module", params=[1, 0])
def cli(request):
    srv, pool = sw_server.serve(0, 3, "fake_sw:make", request.param)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    c = SWClient(f"http://127.0.0.1:{srv.server_address[1]}", timeout=30)
    c.fast = request.param
    yield c
    srv.shutdown()
    for p in pool.procs:
        p.terminate()


def act(c):
    return call_text("act", {"command": c}, "ok")


def test_parse_and_prompt():
    assert parse_call(act("go to kitchen"))[:2] == ("act", {"command": "go to kitchen"})
    assert parse_call("nothing")[2].startswith("Error: no tool call")
    assert parse_call('<tool_call>{"name": "fly"}</tool_call>')[2].startswith("Error: invalid tool")
    assert parse_call('<tool_call>{"name": "act", "arguments": {}}</tool_call>')[2]
    assert step_limit(39) == 68 and step_limit(80) == 90 and len(TEMPLATES) == 26 and "68 steps" in system_prompt(68)


def test_gold_episode_rewards(cli):
    ep = SWEpisode({"task": "boil", "var": 0, "gold_len": 7}, cli)
    ep.start()
    for c in ["open door to kitchen", "go to kitchen", "pour metal pot into metal pot", "activate stove",
              "focus on water", "look around", "wait1"]:
        rec, cont = ep.step(act(c))
    assert cont is None and ep.end == "env_done" and ep.summary()["success"]
    rs = [r["reward"] for r in ep.turns]
    assert abs(sum(rs) - 1.0) < 1e-12 and rs[3] == 0.03 and rs[4] == 0.67
    assert [r["phase"] for r in ep.turns] == [0, 0, 0, 0, 1, 2, 2] and ep.turns[2]["invalid"]


def test_tools_limit_and_format(cli):
    ep = SWEpisode({"task": "find-plant", "var": 1, "gold_len": 2, "step_limit": 4}, cli)
    ep.start()
    _, c = ep.step(call_text("look", {}))
    assert c[0].startswith("Room: hallway") and "[step 1/4]" in c[0]
    _, c = ep.step(call_text("inventory", {}))
    assert "orange" in c[0]
    rec, c = ep.step("I think so.<|im_end|>")
    assert rec["invalid"] and rec["error"] == "format" and "no tool call" in c[0]
    rec, c = ep.step(act("eat the moon"), finish="stop")
    assert c is None and ep.end == "step_limit" and ep.summary()["return"] == 0.0


def test_context_budget(cli):
    n = [0]
    ep = SWEpisode({"task": "long-task", "var": 0, "gold_len": 60}, cli, n_tok=lambda s: len(s) // 2)
    ep.start()
    assert "chars omitted" in ep.user  # first observation capped
    for _ in range(80):
        rec, c = ep.step(act("look around"))
        if c is None:
            break
        n[0] = max(n[0], len(c[0]))
    s = ep.summary()
    cli.close(ep.sid)
    assert s["n_cut"] > 0 and s["n_compressed"] > 0 and n[0] < 1600
    ep2 = SWEpisode({"task": "long-task", "var": 0, "gold_len": 60}, cli, n_tok=lambda s: len(s) // 2)
    ep2.start()
    for _ in range(80):
        if ep2.step(act("look around"))[1] is None:
            break
    cli.close(ep2.sid)
    assert ep2.summary() == s  # deterministic


def test_fast_mode_skips_valid():
    import fake_sw
    env = sw_server.apply_fast(fake_sw.make())
    env.load("boil", 0)
    before = fake_sw.CALLS["valid"]
    env.reset()
    env.step("wait1")
    assert fake_sw.CALLS["valid"] == before and env.step("wait1")[3]["valid"] == []


def test_data_and_demos(cli, tmp_path):
    a = sw_data.argparse.Namespace(out=str(tmp_path), min_med=3, max_med=60, train_cap=4, dev_cap=1, seed=0, threads=2)
    st = sw_data.build(cli, a)
    assert st["selected"] == ["boil", "find-plant"] and st["tasks"]["long-task"]["median_gold_len"] == 80
    tr = [json.loads(l) for l in open(tmp_path / "sw_train.jsonl")]
    assert len(tr) == 7 and all(r["metadata"]["sw"]["split"] == "train" for r in tr)
    assert len([l for l in open(tmp_path / "sw_dev.jsonl")]) == 2
    out = tmp_path / "demos.jsonl"
    st = sw_demos.main(["--url", cli.url, "--data", str(tmp_path / "sw_train.jsonl"), "--out", str(out),
                        "--drop-invalid", "--threads", "2"])
    assert st["ok"] == 7 and st["invalid_gold_steps"] == 4 and st["dropped_ok"] == 4
    d = [json.loads(l) for l in open(out)]
    boil = [x for x in d if x["task"] == "boil"][0]
    assert boil["dropped"] and boil["steps"] == 6 and boil["messages"][2]["tool_calls"][0]["function"]["name"] == "act"
