"""slime hook: --custom-generate-function-path sw_generate.generate  (ScienceWorld; same token bookkeeping as
finrl fin_generate: tokens = prompt_ids + [turn 1 | tool turn 1 | turn 2 | ...], loss mask 1 on model tokens, 0 on
tool turns, rollout_log_probs from SGLang, 0.0 on tool tokens). Environment = sw_server pool via sw_client
(URL from env SW_URL, default http://127.0.0.1:8765); blocking calls run in a thread. Per turn record: span,
n_gen_tokens, n_obs_tokens, ctx_before, reward, phase, invalid, cmd; md["sw_ep"] = turns + summary + timings.
SW_MAX_TURN_TOKENS (default 256) = generation cap per turn.
"""
import asyncio, os, time  # noqa: E401
from dataclasses import dataclass
from typing import Any

from sw_client import SWClient
from sw_env import IM_END, SWEpisode, tool_response_suffix, tool_specs


@dataclass
class Runtime:
    tokenizer: Any
    post: Any
    url: str


_RUNTIME = None  # tests inject one
_CLIENT = None


def _runtime(args):
    if _RUNTIME is not None:
        return _RUNTIME
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post
    st = GenerateState(args)
    return Runtime(st.tokenizer, post, f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate")


def client():
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = SWClient(os.environ.get("SW_URL", "http://127.0.0.1:8765"))
    return _CLIENT


def _enc(tok, text):
    return list(tok.encode(text, add_special_tokens=False))


def _im_end(tok):
    i = tok.convert_tokens_to_ids(IM_END) if hasattr(tok, "convert_tokens_to_ids") else -1
    return i if isinstance(i, int) and i >= 0 else _enc(tok, IM_END)[0]


async def run_episode(rt, ep: SWEpisode, sampling_params: dict, max_ctx: int, max_turn: int) -> dict:
    tok = rt.tokenizer
    t_env = time.time()
    msgs = await asyncio.to_thread(ep.start)
    env_s, gen_s = time.time() - t_env, 0.0
    prompt_ids = _enc(tok, tok.apply_chat_template(msgs, tools=tool_specs(), tokenize=False, add_generation_prompt=True))
    im_end = _im_end(tok)
    resp, logps, mask = [], [], []
    status = "completed"
    while not ep.done:
        used = len(prompt_ids) + len(resp)
        per = min(max_turn, max_ctx - used)
        if per <= 0:
            ep.stop("context"); status = "truncated"; break  # noqa: E702
        sp = dict(sampling_params, max_new_tokens=per)
        t0 = time.time()
        out = await rt.post(rt.url, {"input_ids": prompt_ids + resp, "sampling_params": sp, "return_logprob": True})
        gen_s += time.time() - t0
        meta = out["meta_info"]
        fin = meta["finish_reason"]["type"]
        if fin == "abort" or "output_token_logprobs" not in meta:
            ep.stop("abort")
            return {"aborted": True}
        ids = [int(x[1]) for x in meta["output_token_logprobs"]]
        s = len(resp)
        resp += ids; logps += [float(x[0]) for x in meta["output_token_logprobs"]]; mask += [1] * len(ids)  # noqa: E702
        t0 = time.time()
        rec, cont = await asyncio.to_thread(ep.step, tok.decode(ids), fin)
        env_s += time.time() - t0
        rec.update(span=[s, len(resp)], n_gen_tokens=len(ids), n_obs_tokens=0, ctx_before=used)
        if cont is None:
            break
        glue = ([] if ids and ids[-1] == im_end else [im_end]) + _enc(tok, tool_response_suffix(cont))
        over = len(prompt_ids) + len(resp) + len(glue) - max_ctx
        if over > 0:
            glue = glue[: max(0, len(glue) - over)]
        resp += glue; logps += [0.0] * len(glue); mask += [0] * len(glue)  # noqa: E702
        rec["n_obs_tokens"] = len(glue)
        if over > 0:
            ep.stop("context"); status = "truncated"; break  # noqa: E702
    return {"aborted": False, "prompt_ids": prompt_ids, "resp_ids": resp, "logps": logps, "mask": mask,
            "status": status, "im_end": im_end, "env_s": env_s, "gen_s": gen_s}


async def generate(args, sample, sampling_params: dict, evaluation: bool = False):
    from slime.utils.types import Sample

    rt = _runtime(args)
    md = sample.metadata if sample.metadata is not None else {}
    sample.metadata = md
    ep = SWEpisode(md["sw"], client())
    r = await run_episode(rt, ep, sampling_params, int(getattr(args, "rollout_max_context_len", None) or 12288),
                          int(os.environ.get("SW_MAX_TURN_TOKENS", 256)))
    if r["aborted"]:
        sample.status = Sample.Status.ABORTED
        if sample.rollout_id is None:
            sample.rollout_id = sample.index
        return sample
    resp, logps, mask = r["resp_ids"], r["logps"], r["mask"]
    if not resp:
        resp, logps, mask = [r["im_end"]], [0.0], [0]
        sample.remove_sample = True
    sample.tokens = r["prompt_ids"] + resp
    sample.response_length = len(resp)
    sample.response = rt.tokenizer.decode(resp)
    sample.loss_mask = mask
    sample.rollout_log_probs = logps
    sample.status = Sample.Status.TRUNCATED if r["status"] == "truncated" else Sample.Status.COMPLETED
    if sample.rollout_id is None:
        sample.rollout_id = sample.index
    md["sw_ep"] = {"label": sample.label, "task": md["sw"]["task"], "turns": ep.turns, "summary": ep.summary(),
                   "status": r["status"], "env_s": round(r["env_s"], 3), "gen_s": round(r["gen_s"], 3),
                   "prompt_len": len(r["prompt_ids"])}
    return sample
