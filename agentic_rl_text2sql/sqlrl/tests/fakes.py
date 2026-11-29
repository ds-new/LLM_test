"""Fake tokenizer and fake SGLang /generate endpoint for cloud tests."""

from __future__ import annotations

import json
import re
import sys
import types

from prompting import IM_END, IM_START, render_qwen3

SPECIALS = {
    "<|endoftext|>": 151643,
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<tool_call>": 151657,
    "</tool_call>": 151658,
    "<tool_response>": 151665,
    "</tool_response>": 151666,
}
_INV = {v: k for k, v in SPECIALS.items()}
_SPECIAL_RE = re.compile("|".join(re.escape(s) for s in sorted(SPECIALS, key=len, reverse=True)))
_OFF = 200_000


class FakeTokenizer:
    """Character-level tokenizer with Qwen special tokens; encode/decode are exact inverses."""

    def encode(self, text, add_special_tokens=False):
        ids, pos = [], 0
        for m in _SPECIAL_RE.finditer(text):
            ids += [ord(c) + _OFF for c in text[pos : m.start()]]
            ids.append(SPECIALS[m.group(0)])
            pos = m.end()
        ids += [ord(c) + _OFF for c in text[pos:]]
        return ids

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if i in _INV:
                if not skip_special_tokens:
                    out.append(_INV[i])
            else:
                out.append(chr(i - _OFF))
        return "".join(out)

    def convert_tokens_to_ids(self, tok):
        return SPECIALS.get(tok, -1)

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        text = render_qwen3(messages, tools, add_generation_prompt=add_generation_prompt)
        return self.encode(text) if tokenize else text


def tool_call(name: str, sql: str, pre: str = "") -> str:
    """Assistant message text exactly as the Qwen3 template renders a tool call (+ <|im_end|>)."""
    body = '<tool_call>\n{"name": "' + name + '", "arguments": ' + json.dumps({"sql": sql}, ensure_ascii=False) + "}\n</tool_call>"
    return (pre + "\n" + body if pre else body) + IM_END


def question_of(prompt_text: str) -> str:
    m = re.search(r"Question: (.*?)<\|im_end\|>", prompt_text, re.DOTALL)
    return m.group(1).strip() if m else ""


class FakeSGLang:
    """Scripted policy. ``scripts[question] = [turn1_text, turn2_text, ...]`` or a callable
    ``f(question, turn_idx, context_text) -> text``. Special texts: "__ABORT__"."""

    def __init__(self, scripts, tokenizer=None, logprob=-0.25):
        self.scripts = scripts
        self.tok = tokenizer or FakeTokenizer()
        self.calls = []
        self.logprob = logprob

    def policy(self, question, turn_idx, ctx):
        s = self.scripts.get(question) if isinstance(self.scripts, dict) else self.scripts
        if callable(s):
            return s(question, turn_idx, ctx)
        if s is None:
            return "I don't know." + IM_END
        return s[turn_idx] if turn_idx < len(s) else "I give up." + IM_END

    async def post(self, url, payload):
        ctx = self.tok.decode(payload["input_ids"])
        turn_idx = ctx.count(IM_START + "assistant") - 1
        q = question_of(ctx)
        text = self.policy(q, turn_idx, ctx)
        self.calls.append({"turn": turn_idx, "question": q, "max_new_tokens": payload["sampling_params"]["max_new_tokens"]})
        if text == "__ABORT__":
            return {"text": "", "meta_info": {"finish_reason": {"type": "abort"}}}
        ids = self.tok.encode(text)
        finish = "stop"
        mx = payload["sampling_params"]["max_new_tokens"]
        if len(ids) > mx:
            ids = ids[:mx]
            finish = "length"
        lps = [[self.logprob - 0.001 * (i % 7), t, None] for i, t in enumerate(ids)]
        return {
            "text": self.tok.decode(ids),
            "meta_info": {"output_token_logprobs": lps, "finish_reason": {"type": finish}, "weight_version": "1"},
        }


def make_args(**kw):
    a = types.SimpleNamespace(
        partial_rollout=False,
        use_score_centering=False,
        rollout_top_p=1.0,
        use_rollout_routing_replay=False,
        rollout_max_context_len=32768,
        context_parallel_size=1,
        max_tokens_per_gpu=32768,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=1,
        n_samples_per_prompt=4,
        rollout_batch_size=2,
        advantage_estimator="grpo",
        normalize_advantages=False,
        reward_key="score",
    )
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def install_runtime(fake: FakeSGLang):
    import generate_sql

    generate_sql._RUNTIME = generate_sql.Runtime(fake.tok, fake.post, "http://fake/generate")
    return generate_sql


def install_slime_import_stubs():
    """ray + torch.distributed stand-ins so slime.data.batch_builder / dp_schedule import on CPU."""
    if "ray" not in sys.modules:
        sys.modules["ray"] = types.ModuleType("ray")
    import torch

    if getattr(torch, "__sqlrl_stub__", False) and "torch.distributed" not in sys.modules:
        td = types.ModuleType("torch.distributed")
        sys.modules["torch.distributed"] = td
        torch.distributed = td
