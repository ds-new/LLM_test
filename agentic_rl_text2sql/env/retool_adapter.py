"""retool_adapter.py -- thin wrapper around slime examples/retool/generate_with_retool.py.

Why: our dapo/aime jsonl store `prompt` as [{"role": "user", "content": ...}].
generate_with_retool.generate() renders sample.prompt as the *user content* of its
own TOOL_TEMPLATE (system + tools + user + assistant). So
  * with --apply-chat-template the prompt is templated twice (upstream issue), and
  * without it the list would be rendered as a Python repr.
This adapter runs WITHOUT --apply-chat-template and turns the message list into the
plain user text before calling the original generate(), so exactly one chat template
(the example's TOOL_TEMPLATE) is applied. reward_func then sees a string prompt.
No slime source and no data file is modified.

Optional trace: if RETOOL_TRACE_PATH is set, every scored sample is appended to that
jsonl (prompt, response, label, score, pred, tool_call_count, status, lengths) for
trajectory inspection. (--save-debug-rollout-data cannot be used with model-only
checkpoints: it switches slime into trainer fault-tolerance mode, which requires
optimizer + RNG state.)
"""
import json
import os
import time

import generate_with_retool as _g

_TRACE = os.environ.get("RETOOL_TRACE_PATH")


async def reward_func(args, sample, **kwargs):
    result = await _g.reward_func(args, sample, **kwargs)
    if _TRACE:
        try:
            rec = {
                "t": time.time(), "pid": os.getpid(), "index": sample.index, "group_index": sample.group_index,
                "status": str(sample.status), "label": sample.label,
                "score": result.get("score") if isinstance(result, dict) else result,
                "pred": result.get("pred") if isinstance(result, dict) else None,
                "tool_call_count": getattr(sample, "tool_call_count", None),
                "response_length": sample.response_length,
                "n_interpreter": sample.response.count("<interpreter>"),
                "prompt": sample.prompt, "response": sample.response,
                "payload_text": getattr(sample, "payload_text", None),
            }
            with open(_TRACE, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as e:  # never break training for tracing
            print(f"retool_adapter trace error: {e}")
    return result


def _to_text(prompt):
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, (list, tuple)):
        users = [m["content"] for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
        if len(users) == 1 and len(users) == len(prompt):
            return users[0]
        raise ValueError(f"retool_adapter: expected a single user message, got roles {[m.get('role') for m in prompt]}")
    raise TypeError(f"retool_adapter: unsupported prompt type {type(prompt)}")


async def generate(args, sample, sampling_params):
    sample.prompt = _to_text(sample.prompt)
    return await _g.generate(args, sample, sampling_params)
