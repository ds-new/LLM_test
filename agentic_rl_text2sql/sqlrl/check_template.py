#!/usr/bin/env python3
"""On-machine checks that cannot be done in the cloud (no model files, no GPU).

  python check_template.py --model /root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507 \
      [--sglang-url http://127.0.0.1:30000]   # optional: a running SGLang server with that model

1. prompting.render_qwen3 == tokenizer.apply_chat_template for system+tools, user, assistant with
   tool_calls (with and without content), tool messages (single and consecutive).
2. Special tokens are single tokens: <|im_start|> <|im_end|> <tool_call> </tool_call>
   <tool_response> </tool_response>; prints their ids.
3. Token-boundary check: encode(prompt) + encode(assistant turn) + encode(tool suffix) + ...
   == encode(full rendering)  (what generate_sql builds incrementally vs. one-shot tokenisation).
4. (with --sglang-url) /generate with return_logprob: does output_token_logprobs end with the
   <|im_end|> id when finish_reason is "stop"?  generate_sql handles both cases, but if it is NOT
   included the stop decision is never trained (then add the token as trainable - see DESIGN.md).
Exit code 0 iff all checks pass.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prompting import IM_END, TOOLS, build_messages, render_qwen3, tool_response_suffix  # noqa: E402


def conversations():
    base = build_messages("How many singers are there?", "CREATE TABLE singer (id INTEGER, name TEXT);")
    call = lambda n, s: {"type": "function", "function": {"name": n, "arguments": {"sql": s}}}  # noqa: E731
    yield "prompt", base, True
    c1 = base + [
        {"role": "assistant", "content": "", "tool_calls": [call("execute_sql", "SELECT count(*) FROM singer")]},
        {"role": "tool", "content": "Columns: count(*)\nRows: 1 total\n6"},
    ]
    yield "one tool round", c1, True
    c2 = c1 + [
        {"role": "assistant", "content": "Let me check names.", "tool_calls": [call("execute_sql", "SELECT name FROM singer")]},
        {"role": "tool", "content": "Error: no such column: name"},
        {"role": "tool", "content": "Error: only one tool call per turn is processed; this call was ignored."},
    ]
    yield "content + consecutive tools", c2, True
    c3 = c2 + [{"role": "assistant", "content": "", "tool_calls": [call("submit_sql", "SELECT count(*) FROM singer")]}]
    yield "final submit", c3, False


def run_checks(tok, sglang_url=None) -> bool:
    ok = True

    print("== 1. template equality")
    for name, msgs, gen in conversations():
        ref = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=gen)
        mine = render_qwen3(msgs, TOOLS, add_generation_prompt=gen)
        same = ref == mine
        ok &= same
        print(f"  [{'OK' if same else 'DIFF'}] {name}")
        if not same:
            i = next((k for k in range(min(len(ref), len(mine))) if ref[k] != mine[k]), min(len(ref), len(mine)))
            print("    first diff at", i, "\n    ref :", repr(ref[max(0, i - 80): i + 80]), "\n    mine:", repr(mine[max(0, i - 80): i + 80]))

    print("== 2. special tokens")
    for t in ["<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]:
        ids = tok.encode(t, add_special_tokens=False)
        good = len(ids) == 1
        ok &= good
        print(f"  [{'OK' if good else 'BAD'}] {t} -> {ids}")
    print("  eos_token:", getattr(tok, "eos_token", None), getattr(tok, "eos_token_id", None))

    print("== 3. incremental tokenisation == one-shot tokenisation")
    msgs = list(conversations())[3][1]
    prompt = render_qwen3(msgs[:2], TOOLS, add_generation_prompt=True)
    inc = tok.encode(prompt, add_special_tokens=False)
    i = 2
    while i < len(msgs):
        am = msgs[i]
        turn_text = render_qwen3(msgs[: i + 1], TOOLS)[len(render_qwen3(msgs[:i], TOOLS) + "<|im_start|>assistant\n"):]
        turn_text = turn_text[: -1]  # drop the "\n" after <|im_end|>; it belongs to the tool suffix
        assert turn_text.endswith(IM_END), turn_text[-30:]
        inc += tok.encode(turn_text, add_special_tokens=False)
        i += 1
        tools = []
        while i < len(msgs) and msgs[i]["role"] == "tool":
            tools.append(msgs[i]["content"])
            i += 1
        if tools:
            inc += tok.encode(tool_response_suffix(tools), add_special_tokens=False)
    full = tok.encode(render_qwen3(msgs, TOOLS).rstrip("\n"), add_special_tokens=False)
    same = inc == full
    ok &= same
    print(f"  [{'OK' if same else 'DIFF'}] {len(inc)} vs {len(full)} tokens")

    if sglang_url:
        print("== 4. SGLang: is the stop token returned in output_token_logprobs?")
        p = tok.encode(render_qwen3(build_messages("Say hi.", None), TOOLS, add_generation_prompt=True), add_special_tokens=False)
        body = {"input_ids": p, "sampling_params": {"max_new_tokens": 64, "temperature": 0, "no_stop_trim": True,
                                                   "skip_special_tokens": False}, "return_logprob": True}
        req = urllib.request.Request(sglang_url.rstrip("/") + "/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        out = json.loads(urllib.request.urlopen(req, timeout=120).read())
        ids = [x[1] for x in out["meta_info"]["output_token_logprobs"]]
        im_end = tok.convert_tokens_to_ids(IM_END)
        print("  finish_reason:", out["meta_info"]["finish_reason"], " last ids:", ids[-3:], " im_end:", im_end)
        print("  stop token included:", bool(ids) and ids[-1] == im_end)
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sglang-url", default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    sys.exit(0 if run_checks(tok, a.sglang_url) else 1)


if __name__ == "__main__":
    main()
