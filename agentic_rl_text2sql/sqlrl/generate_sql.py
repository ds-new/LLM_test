"""slime hook: ``--custom-generate-function-path generate_sql.generate``.

Multi-turn Text-to-SQL rollout with Qwen3 native tool calls (execute_sql / submit_sql).

Token bookkeeping (one trajectory):
    tokens   = prompt_ids + response_ids
    response = [turn1 model tokens | tool turn 1 | turn2 model tokens | tool turn 2 | ... | turnK model tokens]
    loss_mask: 1 on model tokens, 0 on tool turns (incl. the "\\n<|im_start|>user ... <|im_start|>assistant\\n"
               glue and any <|im_end|> we had to add ourselves)
    rollout_log_probs: SGLang logprobs on model tokens, 0.0 on tool tokens
    metadata["sqlrl"]["turns"][k]["span"] = [s, e) model-token span of turn k+1 in response coordinates

Segment mode (default, required for group C): the trajectory is returned as ``list[Sample]``, one per
assistant turn: segment k has tokens = prompt + response[:e_k], response = response[s_k:e_k] (all
trainable), and every segment carries the same ``rollout_id`` and ``group_index``. This is slime's
documented multi-segment contract (docs/en/get_started/customization.md, "Returning multiple training
samples for one prompt"); the loss reducer normalises per rollout via ``rollout_mask_sums``
(slime/data/batch_builder.py:316-321), so for a trajectory-constant advantage the gradient is exactly
that of the unsplit sample, and with per-turn advantages each turn's tokens get their own value.
In evaluation (``evaluation=True``) a single Sample is always returned.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from episode import EpisodeConfig, step, summarize
from prompting import IM_END, TOOLS, build_messages, render_qwen3, tool_response_suffix
from sql_env import get_executor
from sqlrl_config import SQLRLConfig, resolve_db_path

from slime.utils.types import Sample

logger = logging.getLogger(__name__)


@dataclass
class Runtime:
    tokenizer: Any
    post: Callable[[str, dict], Awaitable[dict]]
    url: str


# Tests (and eval tools) inject a runtime here; on the machine it is built from slime's GenerateState.
_RUNTIME: Runtime | None = None


def _runtime(args) -> Runtime:
    if _RUNTIME is not None:
        return _RUNTIME
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post

    state = GenerateState(args)
    return Runtime(state.tokenizer, post, f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate")


def render_prompt(tokenizer, messages) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False, add_generation_prompt=True)
    return render_qwen3(messages, TOOLS, add_generation_prompt=True)


def _encode(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _im_end_id(tokenizer) -> int:
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        i = tokenizer.convert_tokens_to_ids(IM_END)
        if isinstance(i, int) and i >= 0:
            return i
    ids = _encode(tokenizer, IM_END)
    assert len(ids) == 1, f"{IM_END} is not a single token: {ids}"
    return ids[0]


def _check_args(args):
    assert not getattr(args, "partial_rollout", False), "partial rollout is not supported by generate_sql"
    assert not getattr(args, "use_score_centering", False), "score centering replay is not sliced per segment"
    assert getattr(args, "rollout_top_p", 1.0) == 1.0, "top-p replay data is not sliced per segment; use top_p=1"
    assert not getattr(args, "use_rollout_routing_replay", False), "R3 not supported (dense model)"


def _max_context(args) -> int:
    v = getattr(args, "rollout_max_context_len", None)
    if v:
        return int(v)
    return int(getattr(args, "context_parallel_size", 1) * getattr(args, "max_tokens_per_gpu", 1 << 30))


async def generate(args, sample: Sample, sampling_params: dict, evaluation: bool = False):
    _check_args(args)
    cfg = SQLRLConfig.from_args(args)
    rt = _runtime(args)
    tok = rt.tokenizer
    env = get_executor(cfg.env_config())
    ep_cfg = EpisodeConfig(max_turns=cfg.max_turns, allow_text_submit=cfg.allow_text_submit)

    # retried samples carry stale state from the first attempt (same reset as examples/retool)
    sample.rollout_log_probs = None
    sample.rollout_top_p_token_ids = None
    sample.rollout_top_p_token_offsets = None
    sample.response = ""
    sample.response_length = 0
    sample.loss_mask = []
    sample.reward = None
    sample.status = Sample.Status.PENDING
    if sample.metadata is None:
        sample.metadata = {}
    md = sample.metadata

    db_path = resolve_db_path(md, cfg.db_root)
    question = md.get("question") or (sample.prompt if isinstance(sample.prompt, str) else None)
    if question is None:
        raise ValueError("sample needs metadata.question or a string prompt")
    schema = None
    if cfg.schema_in_prompt:  # metadata.schema_ddl comes from the data agent (same format as get_schema)
        schema = md.get("schema_ddl") or md.get("schema") or env.get_schema(db_path)
    messages = build_messages(question, schema)
    prompt_text = render_prompt(tok, messages)
    prompt_ids = _encode(tok, prompt_text)
    im_end = _im_end_id(tok)

    resp_ids: list[int] = []
    logps: list[float] = []
    mask: list[int] = []
    turns: list[dict] = []
    turn_texts: list[str] = []
    submitted_sql = None
    status = Sample.Status.COMPLETED
    max_ctx = _max_context(args)
    total_budget = int(sampling_params.get("max_new_tokens", 1 << 30))

    for turn in range(1, cfg.max_turns + 1):
        used = len(prompt_ids) + len(resp_ids)
        per_turn = min(cfg.max_tokens_per_turn, max_ctx - used, total_budget - len(resp_ids))
        if per_turn <= 0:
            status = Sample.Status.TRUNCATED
            break
        sp = dict(sampling_params)
        sp["max_new_tokens"] = per_turn
        payload = {"input_ids": prompt_ids + resp_ids, "sampling_params": sp, "return_logprob": True}
        output = await rt.post(rt.url, payload)
        meta = output["meta_info"]
        finish = meta["finish_reason"]["type"]
        if finish == "abort" or "output_token_logprobs" not in meta:
            sample.status = Sample.Status.ABORTED
            return sample if (evaluation or not cfg.segment) else [_as_rollout(sample)]
        new_ids = [int(x[1]) for x in meta["output_token_logprobs"]]
        new_lps = [float(x[0]) for x in meta["output_token_logprobs"]]
        if "weight_version" in meta:
            sample.weight_versions.append(meta["weight_version"])
        text = tok.decode(new_ids)
        s = len(resp_ids)
        resp_ids += new_ids
        logps += new_lps
        mask += [1] * len(new_ids)
        e = len(resp_ids)
        turn_texts.append(text)

        out = await step(env, db_path, text, finish, turn, ep_cfg)
        rec = out.record
        rec["span"] = [s, e]
        rec["n_gen_tokens"] = e - s
        turns.append(rec)
        if finish == "length":
            status = Sample.Status.TRUNCATED
        if out.done:
            submitted_sql = out.submitted_sql
            break

        glue: list[int] = []
        if not new_ids or new_ids[-1] != im_end:
            glue.append(im_end)  # model stopped on another stop token: close the turn ourselves (masked)
        glue += _encode(tok, tool_response_suffix(out.tool_contents))
        overflow = len(prompt_ids) + len(resp_ids) + len(glue) - max_ctx
        if overflow > 0:
            glue = glue[: max(0, len(glue) - overflow)]
        resp_ids += glue
        logps += [0.0] * len(glue)
        mask += [0] * len(glue)
        rec["n_obs_tokens"] = len(glue)
        if overflow > 0:
            status = Sample.Status.TRUNCATED
            break

    if not resp_ids:
        # prompt alone exhausts the budget: keep shapes valid, exclude from loss
        resp_ids, logps, mask = [im_end], [0.0], [0]
        sample.remove_sample = True
        status = Sample.Status.TRUNCATED

    sample.tokens = prompt_ids + resp_ids
    sample.response_length = len(resp_ids)
    sample.response = tok.decode(resp_ids)
    sample.loss_mask = mask
    sample.rollout_log_probs = logps
    sample.status = status
    md["sqlrl"] = {
        "db_path": db_path,
        "prompt_len": len(prompt_ids),
        "turns": turns,
        "submitted_sql": submitted_sql,
        "summary": summarize(turns, submitted_sql),
        "status": status.value,
    }
    if evaluation or not cfg.segment:
        return sample
    return split_into_segments(sample, turn_texts)


def _as_rollout(sample: Sample) -> Sample:
    if sample.rollout_id is None:
        sample.rollout_id = sample.index
    return sample


def split_into_segments(sample: Sample, turn_texts: list[str] | None = None) -> list[Sample]:
    """One training Sample per assistant turn, sharing rollout_id/group_index (see module docstring)."""
    info = sample.metadata["sqlrl"]
    turns = info["turns"]
    rid = sample.rollout_id if sample.rollout_id is not None else sample.index
    sample.rollout_id = rid
    if not turns:
        return [sample]
    P = len(sample.tokens) - sample.response_length
    segs = []
    for k, t in enumerate(turns):
        s, e = t["span"]
        if e <= s:
            continue
        assert all(sample.loss_mask[s:e]), "turn span must be all trainable tokens"
        seg = copy.copy(sample)
        seg.tokens = sample.tokens[: P + e]
        seg.response_length = e - s
        seg.loss_mask = [1] * (e - s)
        seg.rollout_log_probs = sample.rollout_log_probs[s:e]
        seg.response = turn_texts[k] if turn_texts else ""
        seg.status = Sample.Status.COMPLETED if k < len(turns) - 1 else sample.status
        seg.rollout_id = rid
        seg.weight_versions = list(sample.weight_versions)
        seg.metadata = dict(sample.metadata)
        seg.metadata["sqlrl_segment"] = {"turn": t["turn"], "n_turns": len(turns)}
        seg.reward = None
        segs.append(seg)
    return segs or [sample]
