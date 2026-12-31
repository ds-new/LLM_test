"""slime hook: --custom-generate-function-path fin_generate.generate  (FinQA-Open).

Token bookkeeping identical to v2 work/sqlrl2/generate_sql.py (verified there against the real chat template):
    tokens   = prompt_ids + response_ids
    response = [turn1 model tokens | tool turn 1 | turn2 model tokens | ... | turnK model tokens]
    loss_mask 1 on model tokens, 0 on tool turns; rollout_log_probs from SGLang, 0.0 on tool tokens.
finrl_rob: TRAIN_FAULT_P / TRAIN_FAULT_SEED (fin_trainfault; 0 = finrl_v11 behaviour).
One Sample per trajectory. Each turn record gets span = [start, end) of its generated tokens inside the
response (per-step credit puts A_t on exactly these tokens), n_gen_tokens, n_obs_tokens, ctx_before.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from fin_config import FinConfig
from fin_corpus import get_corpus
from fin_episode import Episode, episode_info, task_from_metadata
from fin_prompting import IM_END, render_qwen3, tool_response_suffix
from fin_trainfault import make_train_episode, mark

logger = logging.getLogger(__name__)


@dataclass
class Runtime:
    tokenizer: Any
    post: Callable[[str, dict], Awaitable[dict]]
    url: str


_RUNTIME: Runtime | None = None  # tests inject a runtime; on the machine it is built from slime's GenerateState


def _runtime(args) -> Runtime:
    if _RUNTIME is not None:
        return _RUNTIME
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post

    state = GenerateState(args)
    return Runtime(state.tokenizer, post, f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate")


def render_prompt(tokenizer, messages, tools) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
    return render_qwen3(messages, tools, add_generation_prompt=True)


def _encode(tokenizer, text: str) -> list:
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
    assert not getattr(args, "partial_rollout", False), "partial rollout is not supported"
    assert not getattr(args, "use_score_centering", False), "score centering is not supported"
    assert getattr(args, "rollout_top_p", 1.0) == 1.0, "use top_p=1 (top-p replay is not handled for tool turns)"
    assert not getattr(args, "use_rollout_routing_replay", False), "R3 not supported (dense model)"


def _max_context(args) -> int:
    v = getattr(args, "rollout_max_context_len", None)
    if v:
        return int(v)
    return int(getattr(args, "context_parallel_size", 1) * getattr(args, "max_tokens_per_gpu", 1 << 30))


async def run_episode(rt: Runtime, ep: Episode, sampling_params: dict, max_ctx: int, max_tokens_per_turn: int,
                      weight_versions: list | None = None, keep_text: str | None = None) -> dict:
    """keep_text (v1.1 TRACE_TEXT): None; "abn" = record["gen_text"] on truncated / text / invalid turns;
    "all" = gen_text on every turn + record["tool_text"] (the tool returns shown to the model)."""
    tok = rt.tokenizer
    tools = ep.tool_specs()
    prompt_ids = _encode(tok, render_prompt(tok, ep.messages(), tools))
    im_end = _im_end_id(tok)
    resp_ids: list = []
    logps: list = []
    mask: list = []
    status = "completed"
    total_budget = int(sampling_params.get("max_new_tokens", 1 << 30))
    turn = 0
    while not ep.done:
        turn += 1
        used = len(prompt_ids) + len(resp_ids)
        per_turn = min(max_tokens_per_turn, max_ctx - used, total_budget - len(resp_ids))
        if per_turn <= 0:
            status = "truncated"
            ep.stop("context")
            break
        sp = dict(sampling_params)
        sp["max_new_tokens"] = per_turn
        out = await rt.post(rt.url, {"input_ids": prompt_ids + resp_ids, "sampling_params": sp, "return_logprob": True})
        meta = out["meta_info"]
        finish = meta["finish_reason"]["type"]
        if finish == "abort" or "output_token_logprobs" not in meta:
            ep.stop("abort")
            return {"aborted": True}
        new_ids = [int(x[1]) for x in meta["output_token_logprobs"]]
        new_lps = [float(x[0]) for x in meta["output_token_logprobs"]]
        if weight_versions is not None and "weight_version" in meta:
            weight_versions.append(meta["weight_version"])
        text = tok.decode(new_ids)
        s = len(resp_ids)
        resp_ids += new_ids
        logps += new_lps
        mask += [1] * len(new_ids)
        so = await ep.step(text, finish, turn, len(new_ids))
        rec = so.record
        if keep_text == "all" or (keep_text == "abn" and rec.get("action") in ("truncated", "text", "invalid")):
            rec["gen_text"] = text
            if keep_text == "all":
                rec["tool_text"] = so.tool_contents
        rec["span"] = [s, len(resp_ids)]
        rec["n_gen_tokens"] = len(new_ids)
        rec["n_obs_tokens"] = 0
        rec["ctx_before"] = used
        rec["state"]["ctx_frac"] = used / max_ctx
        if finish == "length" and so.done:  # a recovered truncation (v1.1) does not end the episode
            status = "truncated"
        if so.done:
            break
        glue: list = []
        if not new_ids or new_ids[-1] != im_end:
            glue.append(im_end)
        glue += _encode(tok, tool_response_suffix(so.tool_contents))
        overflow = len(prompt_ids) + len(resp_ids) + len(glue) - max_ctx
        if overflow > 0:
            glue = glue[: max(0, len(glue) - overflow)]
        resp_ids += glue
        logps += [0.0] * len(glue)
        mask += [0] * len(glue)
        rec["n_obs_tokens"] = len(glue)
        if overflow > 0:
            status = "truncated"
            ep.stop("context")
            break
    return {"aborted": False, "prompt_ids": prompt_ids, "resp_ids": resp_ids, "logps": logps, "mask": mask,
            "status": status, "im_end": im_end}


def keep_text_mode(cfg, index) -> str | None:
    """TRACE_TEXT: 0 -> None; 1 -> "abn" (abnormal turns only); 2 -> "all" for every trace_text_every-th sample
    (slime Sample.index; 16 -> about 4 of 64 trajectories per step), "abn" for the others."""
    if cfg.trace_text == 1:
        return "abn"
    if cfg.trace_text == 2:
        return "all" if int(index or 0) % cfg.trace_text_every == 0 else "abn"
    return None


async def generate(args, sample, sampling_params: dict, evaluation: bool = False):
    from slime.utils.types import Sample

    _check_args(args)
    cfg = FinConfig.from_args(args)
    rt = _runtime(args)
    corpus = get_corpus(cfg.pages_path)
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
    ep = make_train_episode(task_from_metadata(md), cfg, corpus, sample, evaluation)  # TRAIN_FAULT_P (0 = v11)
    keep = keep_text_mode(cfg, sample.index)
    r = await run_episode(rt, ep, sampling_params, _max_context(args), cfg.max_tokens_per_turn, sample.weight_versions,
                          keep)
    if r["aborted"]:
        sample.status = Sample.Status.ABORTED
        if sample.rollout_id is None:
            sample.rollout_id = sample.index
        return sample
    resp_ids, logps, mask = r["resp_ids"], r["logps"], r["mask"]
    status = Sample.Status.TRUNCATED if r["status"] == "truncated" else Sample.Status.COMPLETED
    if not resp_ids:
        resp_ids, logps, mask = [r["im_end"]], [0.0], [0]
        sample.remove_sample = True
        status = Sample.Status.TRUNCATED
    tok = rt.tokenizer
    sample.tokens = r["prompt_ids"] + resp_ids
    sample.response_length = len(resp_ids)
    sample.response = tok.decode(resp_ids)
    sample.loss_mask = mask
    sample.rollout_log_probs = logps
    sample.status = status
    if sample.rollout_id is None:
        sample.rollout_id = sample.index
    md["finrl_ep"] = mark(ep, episode_info(ep, len(r["prompt_ids"]), status.value))
    return sample
