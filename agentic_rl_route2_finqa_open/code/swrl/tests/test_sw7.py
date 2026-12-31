"""The smoke check / statistics scripts of the SW_BRANCH=2 run, on a run directory written by the real hooks
(sw_generate.generate -> sw_rewards.reward_sw / reward_post_process / rollout_log / eval_log) with a random policy."""
import asyncio, json, os, random, shutil, subprocess, sys, threading, types  # noqa: E401

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_sw2 import FakeTokenizer, G, SWClient, assistant_text, sw_rewards, sw_server  # noqa: E402,F401
from test_sw5 import SPEC, TEXTS, _St  # noqa: E402
import sw_env  # noqa: E402

UP = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))), "up35")
N = 8
ARGS = types.SimpleNamespace(n_samples_per_prompt=N, rollout_batch_size=3, rollout_max_context_len=12288, start_rollout_id=0,
                             custom_advantage_function_path="step_slime.token_advantages",
                             custom_pg_loss_reducer_function_path="x", use_tensorboard=False, use_wandb=False)


@pytest.fixture(scope="module")
def big_cli():
    srv, pool = sw_server.serve(0, 12, "fake_sw:make", 1)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    c = SWClient(f"http://127.0.0.1:{srv.server_address[1]}", timeout=30)
    old, G._CLIENT = G._CLIENT, c
    yield c
    G._CLIENT = old
    srv.shutdown()
    for p in pool.procs:
        p.terminate()


def _mk(i, label):
    return types.SimpleNamespace(index=i, label=label, metadata={"sw": dict(SPEC)}, rollout_id=None, status=None,
                                 remove_sample=False, group_index=None, reward=None, teacher_log_probs=None)


@pytest.fixture()
def run_dir(big_cli, monkeypatch, tmp_path):
    m = types.ModuleType("slime.utils.types"); m.Sample = type("S", (), {"Status": _St})  # noqa: E702
    for name in ("slime", "slime.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "slime.utils.types", m)
    tok, rng = FakeTokenizer(), random.Random(3)
    wrong = assistant_text("t", "inventory", {})

    async def post(url, payload):  # the next gold command, or (50%) a step that does not advance the task
        txt = tok.decode(payload["input_ids"])
        k = txt.count("<tool_response>") - txt.count("In your inventory")
        await asyncio.sleep(0.001 * rng.randrange(1, 4))
        ids = tok.encode(wrong if rng.random() < 0.5 else TEXTS[min(k, len(TEXTS) - 1)])
        return {"meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[-0.1, i, None] for i in ids]}}
    monkeypatch.setattr(G, "_RUNTIME", G.Runtime(tok, post, "x"))
    run = tmp_path / "run"
    for k, v in (("SW_BRANCH", "2"), ("SW_CREDIT", "branch"), ("SW_TRACE_DIR", str(run / "trace")),
                 ("SW_METRICS_JSONL", str(run / "metrics.jsonl"))):
        monkeypatch.setenv(k, v)
    G.Branch.groups.clear()

    async def roll(samples, evaluation=False):
        out = []
        for g in range(0, len(samples), N):     # one group at a time: 12 fake environments
            out += await asyncio.gather(*[G.generate(ARGS, s, {}, evaluation=evaluation) for s in samples[g:g + N]])
        for s in out:
            s.reward = await sw_rewards.reward_sw(ARGS, s)
        return out
    for rid in (0, 1):
        S = asyncio.run(roll([_mk(rid * 24 + i, f"sw-train-boil-{(rid * 24 + i) // N}") for i in range(24)]))
        sw_rewards.reward_post_process(ARGS, S)
        assert all(len(s.teacher_log_probs) == s.response_length for s in S)
        sw_rewards.rollout_log(rid, ARGS, S, {}, 1.0)
        E = asyncio.run(roll([_mk(1000 + i, f"sw-dev-boil-{i}") for i in range(4)], evaluation=True))
        sw_rewards.eval_log(rid, ARGS, {"dev": {"samples": E}})
    log = tmp_path / "smoke.out"
    log.write_text("... {'train/loss': 0.1, 'teacher_log_probs': -0.01} ...\n")
    bal = tmp_path / "bal.jsonl"
    bal.write_text("".join(json.dumps({"label": f"sw-train-boil-{g}", "metadata": {"sw": SPEC}}) + "\n" for g in range(6)))
    return run, log, bal


def _check(run, log):
    return subprocess.run([sys.executable, os.path.join(UP, "smoke_branch2_check.py"), str(run), str(N), str(log),
                           sw_env.REWARD_MODE], capture_output=True, text=True).stdout.strip()


def test_check_and_stats_on_a_real_run_directory(run_dir, tmp_path):
    run, log, bal = run_dir
    out = _check(run, log)
    assert out.startswith("OK "), out
    assert "groups=6" in out and "two-level credit in" in out
    rows = [json.loads(x) for x in open(run / "trace" / "branch_adv.jsonl")]
    assert len(rows) == 6 and any(r["n_shared"] for r in rows)
    assert any(abs(r["Vt"] - r["V0"]) > 0 for r in rows if r["n_shared"])       # the random policy gives a real spread
    assert any(abs(m["A"]) > 0 for r in rows if r["n_shared"] for m in r["members"] if m["role"] == "branch")
    st = subprocess.run([sys.executable, os.path.join(UP, "sw_branch2_stats.py"), str(run), str(bal)],
                        capture_output=True, text=True)
    lines = st.stdout.strip().splitlines()
    assert st.returncode == 0 and len(lines) == 3 and lines[2].startswith("groups 6: two-level credit in"), st.stdout + st.stderr
    # tampering is caught
    bad = tmp_path / "bad"
    shutil.copytree(run, bad)
    two = next(i for i, r in enumerate(rows) if r["n_shared"])
    rows[two]["members"][0]["A_prefix"] += 0.25
    (bad / "trace" / "branch_adv.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _check(bad, log).startswith("FAIL ") and "trunk credit" in _check(bad, log)
    empty = tmp_path / "empty.out"
    empty.write_text("nothing\n")
    assert "no per-token advantages" in _check(run, empty)
    os.remove(bad / "trace" / "branch_adv.jsonl")
    assert "no trace/branch_adv.jsonl" in _check(bad, log)
