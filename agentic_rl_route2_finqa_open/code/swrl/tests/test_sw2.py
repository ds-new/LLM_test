"""Step 2: sw_generate token stream, sw_sft consistency, sw_rewards (T / S with the real stepcredit), sw_eval, DRY."""
import asyncio, json, os, subprocess, sys, threading, types  # noqa: E401

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SW = os.path.dirname(HERE)
WORK = os.path.dirname(os.path.dirname(os.path.dirname(SW)))  # .../r2/work
FINRL = os.path.join(WORK, "env", "finrl")
ALGO = os.path.join(WORK, "algo", "sqlrl2")
sys.path[:0] = [HERE, SW, os.path.join(FINRL, "tests"), FINRL]
sys.path.append(ALGO)
from fakes import FakeTokenizer  # noqa: E402
import sw_server, sw_demos, sw_data, sw_sft, sw_eval, sw_rewards, sw_generate as G  # noqa: E401,E402
from sw_client import SWClient  # noqa: E402
from sw_env import IM_END, SWEpisode, assistant_text, tool_response_suffix, tool_specs  # noqa: E402

GOLD_BOIL = ["open door to kitchen", "go to kitchen", "activate stove", "focus on water", "look around", "wait1"]


@pytest.fixture(scope="module")
def cli():
    srv, pool = sw_server.serve(0, 4, "fake_sw:make", 1)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    c = SWClient(f"http://127.0.0.1:{srv.server_address[1]}", timeout=30)
    G._CLIENT = c
    yield c
    srv.shutdown()
    for p in pool.procs:
        p.terminate()


def scripted(texts, tok):
    st = {"i": 0}

    async def post(url, payload):
        t = texts[st["i"]] if st["i"] < len(texts) else "done." + IM_END
        st["i"] += 1
        ids = tok.encode(t)[: payload["sampling_params"]["max_new_tokens"]]
        fin = "length" if len(tok.encode(t)) > len(ids) else "stop"
        return {"meta_info": {"finish_reason": {"type": fin}, "output_token_logprobs": [[-0.1, i, None] for i in ids]}}
    return post


def episode(cli, texts, spec=None):
    tok = FakeTokenizer()
    rt = G.Runtime(tok, scripted(texts, tok), "x")
    ep = SWEpisode(spec or {"task": "boil", "var": 0, "gold_len": 6}, cli)
    return ep, asyncio.run(G.run_episode(rt, ep, {}, 12288, 256)), tok


def test_generate_token_stream(cli):
    texts = [assistant_text("t", "act", {"command": c}) for c in GOLD_BOIL[:2]] + ["no call" + IM_END] + \
        [assistant_text("", "look", {})] + [assistant_text("t", "act", {"command": c}) for c in GOLD_BOIL[2:]]
    ep, r, tok = episode(cli, texts)
    assert r["status"] == "completed" and ep.summary()["success"] and len(ep.turns) == len(texts)
    full = tok.decode(r["prompt_ids"] + r["resp_ids"])
    ref = tok.apply_chat_template(ep.messages(), tools=tool_specs(), tokenize=False, add_generation_prompt=True)
    assert full.startswith(ref) and full.endswith(texts[-1])
    gen = [tok.decode([t for t, m in zip(r["resp_ids"][a:b], r["mask"][a:b]) if m]) for a, b in
           (t["span"] for t in ep.turns)]
    assert gen == texts and sum(r["mask"]) == sum(len(tok.encode(t)) for t in texts)
    assert abs(sum(t["reward"] for t in ep.turns) - 1.0) < 1e-12 and ep.turns[2]["invalid"]


def test_generate_truncated_turn_recovers(cli):
    ep, r, tok = episode(cli, ["x" * 400 + IM_END] + [assistant_text("", "act", {"command": c}) for c in GOLD_BOIL])
    assert ep.turns[0]["n_gen_tokens"] == 256 and ep.turns[0]["error"] == "format" and ep.summary()["success"]
    s = ep.turns[0]["span"]
    assert tok.decode(r["resp_ids"][s[1]:s[1] + 1]) == IM_END  # cut turn closed by <|im_end|>, mask 0
    assert r["mask"][s[1]] == 0


def test_sft_equals_generate(cli, tmp_path):
    a = sw_data.argparse.Namespace(out=str(tmp_path), min_med=3, max_med=60, train_cap=3, dev_cap=1, seed=0, threads=2)
    sw_data.build(cli, a)
    demos = tmp_path / "demos.jsonl"
    sw_demos.main(["--url", cli.url, "--data", str(tmp_path / "sw_train.jsonl"), "--out", str(demos), "--drop-invalid"])
    out = tmp_path / "sft.jsonl"
    st = sw_sft.main(["--demos", str(demos), "--out", str(out)], tok=FakeTokenizer())
    assert st["accepted"] == st["demos"] == st["template_equal"] > 0
    rows = [json.loads(l) for l in open(out)]
    for d, row in zip([json.loads(l) for l in open(demos)], rows):
        texts = [assistant_text(m["content"], "act", m["tool_calls"][0]["function"]["arguments"])
                 for m in d["messages"] if m["role"] == "assistant"]
        spec = json.loads(open(tmp_path / "sw_train.jsonl").readline())  # any spec of the same label
        spec = [json.loads(l) for l in open(tmp_path / "sw_train.jsonl") if json.loads(l)["label"] == d["label"]][0]
        ep, r, _ = episode(cli, texts, spec["metadata"]["sw"])
        assert r["prompt_ids"] + r["resp_ids"] == row["metadata"]["finrl_sft"]["tokens"]
        assert r["mask"] == row["metadata"]["finrl_sft"]["loss_mask"]
    st = sw_sft.main(["--demos", str(demos), "--out", str(tmp_path / "s2.jsonl"), "--max-turn", "10"], tok=FakeTokenizer())
    assert st["rejected"]["turn_too_long"] == st["demos"]


def _sample(ep, r, idx, group):
    return types.SimpleNamespace(index=idx, group_index=group, response_length=len(r["resp_ids"]), remove_sample=False,
                                 metadata={"sw_ep": {"turns": ep.turns, "summary": ep.summary(), "task": "boil",
                                                     "env_s": 0.1, "gen_s": 1.0}}, reward=None)


def test_rewards_traj_and_step(cli, monkeypatch, capsys, tmp_path):
    good = [assistant_text("", "act", {"command": c}) for c in GOLD_BOIL]
    part = [assistant_text("", "act", {"command": c}) for c in GOLD_BOIL[:4]] + ["x" + IM_END] * 20
    ss = []
    for i, t in enumerate([good, part, good, part]):
        ep, r, _ = episode(cli, t, {"task": "boil", "var": 0, "gold_len": 6, "step_limit": 8})
        s = _sample(ep, r, i, i // 2)
        s.reward = asyncio.run(sw_rewards.reward_sw(None, s))
        ss.append(s)
    assert [s.reward["score"] for s in ss] == [1.0, 0.7, 1.0, 0.7]
    args = types.SimpleNamespace(n_samples_per_prompt=2, custom_advantage_function_path="step_slime.token_advantages",
                                 use_opd=False, normalize_advantages=False, calculate_per_token_loss=False,
                                 custom_pg_loss_reducer_function_path="x")
    monkeypatch.setenv("SW_CREDIT", "traj")
    raw, adv = sw_rewards.reward_post_process(args, ss)
    assert [round(x, 6) for x in adv] == [0.15, -0.15, 0.15, -0.15]
    monkeypatch.setenv("SW_CREDIT", "step")
    raw, adv = sw_rewards.reward_post_process(args, ss)
    assert all(len(s.teacher_log_probs) == s.response_length for s in ss)
    import stepcredit as SC
    tr = sw_rewards.build_traj(SC, ss[1].metadata["sw_ep"]["turns"], 0.7, 0)
    SC.compute([tr, sw_rewards.build_traj(SC, ss[0].metadata["sw_ep"]["turns"], 1.0, 0)], SC.StepParams(baseline="phase"))
    assert abs(SC.sum_check(tr)[0]) < 1e-12 and [r["phase"] for r in tr.rows][:5] == [0, 0, 0, 1, 2]
    m = sw_rewards.metrics(ss)
    assert m["finrl/sw_success"] == 0.5 and m["finrl/sw_env_over_gen"] == 0.1 and "finrl/sw_succ_boil" in m
    monkeypatch.setenv("SW_METRICS_JSONL", str(tmp_path / "m.jsonl"))
    assert sw_rewards.rollout_log(3, types.SimpleNamespace(), ss, None, 1.0) is False
    assert "SW_SPEED rollout=3 env/gen=0.100 slowdown=1.10x" in capsys.readouterr().out
    assert json.loads(open(tmp_path / "m.jsonl").readline())["finrl/sw_steps"] > 0


def test_eval(cli, tmp_path):
    tok = FakeTokenizer()
    dev = tmp_path / "sw_dev.jsonl"
    dev.write_text(json.dumps({"label": "sw-dev-boil-100", "metadata": {"sw": {"task": "boil", "var": 100, "split": "dev",
                                                                               "gold_len": 6}}}) + "\n")

    def post(url, body, timeout=0):
        n = body["prompt"].count("<|im_start|>assistant") - 1
        t = assistant_text("", "act", {"command": GOLD_BOIL[n]}) if n < len(GOLD_BOIL) else "x" + IM_END
        return {"choices": [{"text": t[:-len(IM_END)], "finish_reason": "stop"}]}
    s = sw_eval.main(["--base-url", "http://m", "--data", str(dev), "--out", str(tmp_path / "o")], post=post, tok=tok, sw=cli)
    assert s["macro_success"] == 1.0 and s["per_task"]["boil"]["score"] == 100
    row = json.loads(open(tmp_path / "o" / "rows.jsonl").readline())
    assert len(row["texts"]) == 6 and len(row["observations"]) == 5
    with pytest.raises(SystemExit):
        sw_eval.main(["--base-url", "x", "--data", str(tmp_path / "sw_test.jsonl"), "--out", "o"], post=post, tok=tok, sw=cli)


def test_dry(tmp_path):
    env = dict(os.environ, DRY="1", ARL_ROOT=str(tmp_path), SCRIPTS_DIR=str(tmp_path / "x"),
               SLIME_DIR=os.environ.get("SLIME_DIR", "/home/claude/arl/slime"), RUN_NAME="r")
    for script, extra, want in (("run_swrl.sh", {"CREDIT": "step"}, "step_slime.token_advantages"),
                                ("run_swrl.sh", {"MODE": "smoke"}, "--num-rollout 2"),
                                ("run_swsft.sh", {}, "fin_sft.generate_rollout")):
        r = subprocess.run(["bash", os.path.join(SW, script)], env=dict(env, **extra), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert want in r.stdout and "sw_generate.generate" in r.stdout and "sw_server.py" in r.stdout
        assert "pkill " not in r.stdout
    r = subprocess.run(["bash", os.path.join(SW, "posteval_sw.sh")], capture_output=True, text=True,
                       env=dict(env, SERVE_RUN=os.path.join(WORK, "env", "bench", "serve_run.sh"), LIB=str(tmp_path / "y"),
                                MODELS="base=/m"))
    assert r.returncode == 0, r.stderr + r.stdout
    assert "sw_eval.py --base-url" in r.stdout and "sw_server.py" in r.stdout
