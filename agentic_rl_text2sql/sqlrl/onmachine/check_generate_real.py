#!/usr/bin/env python3
"""Real-tokenizer check of the token stream that generate_sql.generate builds (no GPU, no SGLang).

  python onmachine/check_generate_real.py --model /root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507 \
      --data /root/autodl-tmp/arl/data/spider_clean/train_nonempty.jsonl --n 60 --out OUT.json

A scripted policy (tests/fakes.FakeSGLang, tokenised with the REAL tokenizer) plays several multi-turn
patterns on real Spider samples and real databases. For every trajectory:
  * decode(sample.tokens) must equal tokenizer.apply_chat_template(messages, tools=TOOLS) character by
    character (minus the template's trailing "\\n"), where `messages` is the equivalent OpenAI-style
    conversation (assistant tool_calls + one `tool` message per tool response);
  * every request sent to /generate must equal apply_chat_template(prefix, add_generation_prompt=True);
  * tokens == tokenizer.encode(rendering) (one-shot tokenisation) -- informational;
  * mask==1 tokens decode to exactly the model's turns; logprobs aligned; segments consistent.
Also prints EOS / stop ids, generation_config and whether the template ever emits <think>.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

from fakes import FakeSGLang, install_runtime, make_args, tool_call  # noqa: E402

import generate_sql  # noqa: E402
from episode import EpisodeConfig, step  # noqa: E402
from prompting import IM_END, TOOLS, build_messages  # noqa: E402
from sql_env import get_executor  # noqa: E402
from slime.utils.types import Sample  # noqa: E402


def scripts_for(kind, gold, table):
    probe = f'SELECT * FROM "{table}" LIMIT 3'
    if kind == "exec_then_submit":
        return [tool_call("execute_sql", gold), tool_call("submit_sql", gold)]
    if kind == "content_error_submit":
        return [tool_call("execute_sql", probe, pre="Let me look at the data first."),
                tool_call("execute_sql", "SELEC broken FRM x", pre="Now the real query:"),
                tool_call("submit_sql", gold)]
    if kind == "two_calls_in_one_turn":
        a = tool_call("execute_sql", probe)[: -len(IM_END)]
        return [a + "\n" + tool_call("execute_sql", gold), tool_call("submit_sql", gold)]
    if kind == "six_executes_no_submit":
        return [tool_call("execute_sql", probe if i % 2 else gold) for i in range(6)]
    if kind == "text_answer":
        return ["The query is:\n```sql\n" + gold + "\n```" + IM_END]
    if kind == "unicode_and_quotes":
        return [tool_call("execute_sql", "SELECT 'café ✓ \"q\" \\\\ 中文' AS x, 1.5 AS y", pre="Unicode test — ok?"),
                tool_call("submit_sql", gold)]
    if kind == "malformed_json":
        return ['<tool_call>\n{"name": "execute_sql", "arguments": {"sql": "SELECT 1"\n</tool_call>' + IM_END,
                tool_call("submit_sql", gold)]
    raise ValueError(kind)


KINDS = ["exec_then_submit", "content_error_submit", "two_calls_in_one_turn", "six_executes_no_submit",
         "text_answer", "unicode_and_quotes", "malformed_json"]


def assistant_message(text):
    body = text[: -len(IM_END)] if text.endswith(IM_END) else text
    calls = list(re.finditer(r"<tool_call>\n(.*?)\n</tool_call>", body, re.DOTALL))
    parsed = []
    for m in calls:
        try:
            parsed.append(json.loads(m.group(1)))
        except json.JSONDecodeError:
            return {"role": "assistant", "content": body}  # raw text (template inserts content verbatim)
    if not parsed:
        return {"role": "assistant", "content": body}
    pre = body[: calls[0].start()]
    pre = pre[:-1] if pre.endswith("\n") else pre
    return {"role": "assistant", "content": pre,
            "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in parsed]}


async def tool_messages(env, db, text, turn, max_turns):
    out = await step(env, db, text, "stop", turn, EpisodeConfig(max_turns=max_turns))
    return [] if out.tool_contents is None else [{"role": "tool", "content": c} for c in out.tool_contents]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    rows = random.Random(0).sample(rows, min(a.n, len(rows)))
    env = get_executor()
    rep = {"n": 0, "fail_text": [], "fail_prefix": [], "token_mismatch": 0, "fail_mask": [], "by_kind": {}}

    gc = {}
    try:
        gc = json.load(open(os.path.join(a.model, "generation_config.json")))
    except Exception:
        pass
    rep["tokens"] = {
        "eos_token": tok.eos_token, "eos_token_id": tok.eos_token_id, "pad_token": tok.pad_token,
        "im_end": tok.convert_tokens_to_ids("<|im_end|>"), "endoftext": tok.convert_tokens_to_ids("<|endoftext|>"),
        "generation_config_eos": gc.get("eos_token_id"), "generation_config": gc,
        "think_in_vocab": tok.convert_tokens_to_ids("<think>"),
    }

    for i, row in enumerate(rows):
        kind = KINDS[i % len(KINDS)]
        md = row["metadata"]
        gold = md.get("gold_sql") or row["label"]
        table = re.findall(r'CREATE TABLE\s+[`"\[]?(\w+)', md.get("schema_ddl") or "", re.IGNORECASE)
        table = table[0] if table else "sqlite_master"
        turns = scripts_for(kind, gold, table)
        fake = FakeSGLang({md["question"].strip(): turns}, tokenizer=tok)
        seen = []
        orig = fake.post

        async def post(url, payload, _o=orig, _s=seen):
            _s.append(list(payload["input_ids"]))
            return await _o(url, payload)

        fake.post = post
        install_runtime(fake)
        generate_sql._RUNTIME = generate_sql.Runtime(tok, post, "http://fake/generate")
        args = make_args(sqlrl_max_turns=6, sqlrl_segment=False)
        s = Sample(index=i, group_index=i, prompt=row["prompt"], label=gold, metadata=dict(md))
        s = asyncio.run(generate_sql.generate(args, s, {"max_new_tokens": 6144, "temperature": 1.0}))
        info = s.metadata["sqlrl"]
        n_used = len(info["turns"])

        # equivalent conversation
        msgs = build_messages(md["question"], md.get("schema_ddl"))
        prefixes = [list(msgs)]
        for k in range(n_used):
            msgs.append(assistant_message(turns[k]))
            tm = asyncio.run(tool_messages(env, info["db_path"], turns[k], k + 1, 6))
            msgs += tm
            if tm:
                prefixes.append(list(msgs))
        ref = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=False)
        ref = ref[:-1] if ref.endswith("\n") else ref
        got = tok.decode(s.tokens)
        kd = rep["by_kind"].setdefault(kind, {"n": 0, "text_equal": 0, "prefix_equal": 0, "token_equal": 0, "turns": n_used})
        kd["n"] += 1
        rep["n"] += 1
        if got == ref:
            kd["text_equal"] += 1
        else:
            j = next((x for x in range(min(len(got), len(ref))) if got[x] != ref[x]), min(len(got), len(ref)))
            rep["fail_text"].append({"id": row["id"], "kind": kind, "pos": j, "got": got[max(0, j - 120): j + 120],
                                     "ref": ref[max(0, j - 120): j + 120]})
        ok_pref = len(seen) == len(prefixes) and all(
            tok.decode(ids) == tok.apply_chat_template(p, tools=TOOLS, tokenize=False, add_generation_prompt=True)
            for ids, p in zip(seen, prefixes))
        if ok_pref:
            kd["prefix_equal"] += 1
        else:
            rep["fail_prefix"].append({"id": row["id"], "kind": kind, "n_requests": len(seen), "n_prefixes": len(prefixes)})
        if s.tokens == tok.encode(ref, add_special_tokens=False):
            kd["token_equal"] += 1
        else:
            rep["token_mismatch"] += 1
        resp = s.tokens[-s.response_length:]
        gen = tok.decode([t for t, m in zip(resp, s.loss_mask) if m])
        if gen != "".join(turns[:n_used]) or len(s.rollout_log_probs) != s.response_length or \
                any((lp != 0.0) != bool(m) for lp, m in zip(s.rollout_log_probs, s.loss_mask)):
            rep["fail_mask"].append({"id": row["id"], "kind": kind})
        if i == 0:
            rep["example_rendering_head"] = ref[:1500]
            rep["example_rendering_tail"] = ref[-800:]
            rep["think_in_rendering"] = "<think>" in ref
    for k, v in rep["by_kind"].items():
        print(f"{k:26s} {v}")
    print("text mismatches:", len(rep["fail_text"]), " prefix mismatches:", len(rep["fail_prefix"]),
          " token(one-shot) mismatches:", rep["token_mismatch"], " mask/logprob failures:", len(rep["fail_mask"]))
    print("tokens:", json.dumps(rep["tokens"]))
    for f in rep["fail_text"][:3]:
        print("DIFF", f["id"], f["kind"], "at", f["pos"], "\n got:", repr(f["got"]), "\n ref:", repr(f["ref"]))
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    ok = not rep["fail_text"] and not rep["fail_prefix"] and not rep["fail_mask"]
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
