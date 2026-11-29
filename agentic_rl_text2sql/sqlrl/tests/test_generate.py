import asyncio
import copy

import pytest
from fakes import FakeSGLang, FakeTokenizer, install_runtime, make_args, tool_call

from episode import EXTRA_CALL_MSG, LAST_TURN_NOTE
from prompting import IM_END, TOOLS, build_messages, render_qwen3
from sql_env import get_executor
from slime.utils.types import Sample

Q = "How many singers are from France?"
GOLD = "SELECT count(*) FROM singer WHERE country = 'France'"


def _sample(idx=0, group=0, q=Q):
    return Sample(index=idx, group_index=group, prompt=q, label=GOLD, metadata={"db_id": "concert"})


def _run(scripts, toy_root, sample=None, evaluation=False, **cfg):
    fake = FakeSGLang(scripts)
    gs = install_runtime(fake)
    args = make_args(sqlrl_db_root=toy_root, **{f"sqlrl_{k}": v for k, v in cfg.items()})
    out = asyncio.run(gs.generate(args, sample or _sample(), {"max_new_tokens": 4096, "temperature": 1.0}, evaluation=evaluation))
    return out, fake, gs


def _full_conversation(turn_texts, tool_contents, schema):
    """Messages that the trajectory should be byte-identical to when rendered by the template."""
    msgs = build_messages(Q, schema)
    import json
    import re

    for i, t in enumerate(turn_texts):
        body = t[: -len(IM_END)] if t.endswith(IM_END) else t
        m = re.search(r"<tool_call>\n(.*)\n</tool_call>", body, re.DOTALL)
        pre = body[: m.start()].rstrip("\n") if m else body
        call = json.loads(m.group(1)) if m else None
        msg = {"role": "assistant", "content": pre}
        if call:
            msg["tool_calls"] = [{"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}]
        msgs.append(msg)
        if i < len(tool_contents):
            msgs.append({"role": "tool", "content": tool_contents[i]})
    return msgs


def test_multiturn_tokens_mask_logprobs_and_segments(toy_root):
    turns = [
        tool_call("execute_sql", "SELECT count(*) FROM singers", pre="Let me count."),
        tool_call("execute_sql", "SELECT country, count(*) FROM singer GROUP BY country"),
        tool_call("submit_sql", GOLD),
    ]
    segs, fake, gs = _run({Q: turns}, toy_root)
    assert isinstance(segs, list) and len(segs) == 3
    full = segs[-1].metadata["sqlrl"]
    tok = FakeTokenizer()

    # reconstruct the unsplit trajectory from the last segment + its own span
    info = full
    assert [t["action"] for t in info["turns"]] == ["execute", "execute", "submit"]
    assert info["turns"][0]["exec_ok"] is False and "no such table" in info["turns"][0]["error"]
    assert info["turns"][1]["exec_ok"] is True and info["submitted_sql"] == GOLD

    last = segs[-1]
    P = info["prompt_len"]
    s3, e3 = info["turns"][2]["span"]
    assert len(last.tokens) == P + e3 and last.response_length == e3 - s3
    # whole context of the final segment == template rendering of the conversation
    env = get_executor()
    db = info["db_path"]
    from sql_env import format_result_for_model

    tool_contents = [
        env.execute(db, "SELECT count(*) FROM singers").error,
        format_result_for_model(env.execute(db, "SELECT country, count(*) FROM singer GROUP BY country"), env.cfg),
    ]
    expected = render_qwen3(_full_conversation(turns, tool_contents, env.get_schema(db)), TOOLS)
    assert tok.decode(last.tokens) + "\n" == expected  # template adds "\n" after the final <|im_end|>

    # every segment: response == that turn's model tokens, all trainable, logprobs aligned
    for k, (seg, text) in enumerate(zip(segs, turns)):
        s, e = info["turns"][k]["span"]
        assert seg.rollout_id == segs[0].rollout_id == 0 and seg.group_index == 0
        assert seg.loss_mask == [1] * (e - s)
        assert tok.decode(seg.tokens[-seg.response_length:]) == text
        assert len(seg.rollout_log_probs) == seg.response_length and all(lp < 0 for lp in seg.rollout_log_probs)
        assert seg.tokens == last.tokens[: P + e]
        assert seg.metadata["sqlrl_segment"] == {"turn": k + 1, "n_turns": 3}
    assert [s.status for s in segs] == [Sample.Status.COMPLETED] * 3


def test_unsplit_sample_mask_and_logprobs(toy_root):
    turns = [tool_call("execute_sql", "SELECT 1"), tool_call("submit_sql", GOLD)]
    s, _, _ = _run({Q: turns}, toy_root, segment=False)
    assert isinstance(s, Sample)
    tok = FakeTokenizer()
    resp = s.tokens[-s.response_length:]
    gen = [t for t, m in zip(resp, s.loss_mask) if m]
    assert tok.decode(gen) == "".join(turns)
    obs = tok.decode([t for t, m in zip(resp, s.loss_mask) if not m])
    assert obs.startswith("\n<|im_start|>user\n<tool_response>\n") and obs.endswith("<|im_start|>assistant\n")
    assert all((lp != 0.0) == bool(m) for lp, m in zip(s.rollout_log_probs, s.loss_mask))
    assert len(s.loss_mask) == len(s.rollout_log_probs) == s.response_length


def test_max_turns_and_last_turn_note(toy_root):
    turns = [tool_call("execute_sql", f"SELECT {i}") for i in range(10)]
    segs, fake, _ = _run({Q: turns}, toy_root, max_turns=3)
    info = segs[0].metadata["sqlrl"]
    assert len(segs) == 3 and info["submitted_sql"] is None and len(fake.calls) == 3
    tok = FakeTokenizer()
    ctx = tok.decode(segs[-1].tokens)
    assert ctx.count(LAST_TURN_NOTE.strip()) == 1  # note appears once, in the response to turn 2


def test_text_answer_is_not_a_submission(toy_root):
    segs, _, _ = _run({Q: ["The answer is:\n```sql\n" + GOLD + "\n```" + IM_END]}, toy_root)
    assert len(segs) == 1 and segs[0].metadata["sqlrl"]["submitted_sql"] is None
    assert segs[0].metadata["sqlrl"]["turns"][0]["action"] == "text"


def test_text_fallback_when_enabled(toy_root):
    segs, _, _ = _run({Q: ["```sql\n" + GOLD + "\n```" + IM_END]}, toy_root, allow_text_submit=True)
    assert segs[0].metadata["sqlrl"]["submitted_sql"] == GOLD


def test_multiple_calls_only_first_executed(toy_root):
    two = tool_call("execute_sql", "SELECT 1")[: -len(IM_END)] + "\n" + tool_call("execute_sql", "SELECT 2")
    segs, _, _ = _run({Q: [two, tool_call("submit_sql", GOLD)]}, toy_root)
    ctx = FakeTokenizer().decode(segs[-1].tokens)
    assert ctx.count("<tool_response>") == 2 and EXTRA_CALL_MSG in ctx
    assert segs[0].metadata["sqlrl"]["turns"][0]["n_tool_calls"] == 2


def test_malformed_call_gets_error_and_continues(toy_root):
    bad = '<tool_call>\n{"name": "execute_sql", "arguments": {"sql": }\n</tool_call>' + IM_END
    segs, _, _ = _run({Q: [bad, '<tool_call>\n{"name": "drop_db", "arguments": {}}\n</tool_call>' + IM_END,
                           tool_call("submit_sql", GOLD)]}, toy_root)
    acts = [t["action"] for t in segs[0].metadata["sqlrl"]["turns"]]
    assert acts == ["invalid_call", "invalid_call", "submit"]
    ctx = FakeTokenizer().decode(segs[-1].tokens)
    assert "Error: tool call is not valid JSON" in ctx and "Error: unknown tool 'drop_db'" in ctx


def test_length_truncation(toy_root):
    segs, _, _ = _run({Q: [tool_call("execute_sql", "SELECT 1" + " " * 300)]}, toy_root, max_tokens_per_turn=50)
    assert len(segs) == 1 and segs[0].status == Sample.Status.TRUNCATED
    assert segs[0].metadata["sqlrl"]["turns"][0]["action"] == "truncated" and segs[0].response_length == 50


def test_abort(toy_root):
    out, _, _ = _run({Q: ["__ABORT__"]}, toy_root)
    assert isinstance(out, list) and out[0].status == Sample.Status.ABORTED and out[0].rollout_id == 0


def test_missing_im_end_is_closed_with_masked_token(toy_root):
    t1 = tool_call("execute_sql", "SELECT 1")[: -len(IM_END)] + "<|endoftext|>"
    s, _, _ = _run({Q: [t1, tool_call("submit_sql", GOLD)]}, toy_root, segment=False)
    tok = FakeTokenizer()
    resp = s.tokens[-s.response_length:]
    i = resp.index(151643)  # <|endoftext|> generated by the model (trainable)
    assert s.loss_mask[i] == 1 and resp[i + 1] == 151645 and s.loss_mask[i + 1] == 0


def test_evaluation_returns_single_sample(toy_root):
    out, _, _ = _run({Q: [tool_call("submit_sql", GOLD)]}, toy_root, evaluation=True)
    assert isinstance(out, Sample) and out.metadata["sqlrl"]["submitted_sql"] == GOLD


def test_context_budget_clamps_turn(toy_root):
    fake = FakeSGLang({Q: [tool_call("execute_sql", "SELECT 1"), tool_call("submit_sql", GOLD)]})
    gs = install_runtime(fake)
    smp = _sample()
    # prompt length + small budget: the second turn must be clamped by the context limit
    args = make_args(sqlrl_db_root=toy_root)
    tok = FakeTokenizer()
    from generate_sql import render_prompt

    env = get_executor()
    plen = len(tok.encode(render_prompt(tok, build_messages(Q, env.get_schema(f"{toy_root}/concert/concert.sqlite")))))
    args.rollout_max_context_len = plen + 200
    out = asyncio.run(gs.generate(args, smp, {"max_new_tokens": 4096}))
    assert all(len(s.tokens) <= plen + 200 for s in out)
    assert fake.calls[0]["max_new_tokens"] == 200


def test_retry_resets_state(toy_root):
    smp = _sample()
    smp.response = "stale"
    smp.response_length = 3
    smp.loss_mask = [1, 1, 1]
    smp.rollout_log_probs = [0.0] * 3
    segs, _, _ = _run({Q: [tool_call("submit_sql", GOLD)]}, toy_root, sample=smp)
    assert segs[0].response_length == len(segs[0].loss_mask) == len(segs[0].rollout_log_probs)


def test_signature_matches_slime_contract():
    import inspect

    import generate_sql

    params = list(inspect.signature(generate_sql.generate).parameters)
    assert params[:3] == ["args", "sample", "sampling_params"] and "evaluation" in params
    assert inspect.iscoroutinefunction(generate_sql.generate)
