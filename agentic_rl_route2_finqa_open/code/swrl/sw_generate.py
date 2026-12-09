"""slime hook: --custom-generate-function-path sw_generate.generate  (ScienceWorld; same token bookkeeping as
finrl fin_generate: tokens = prompt_ids + [turn 1 | tool turn 1 | turn 2 | ...], loss mask 1 on model tokens, 0 on
tool turns, rollout_log_probs from SGLang, 0.0 on tool tokens). Environment = sw_server pool via sw_client
(URL from env SW_URL, default http://127.0.0.1:8765); blocking calls run in a thread. Per turn record: span,
n_gen_tokens, n_obs_tokens, ctx_before, reward, phase, invalid, cmd; md["sw_ep"] = turns + summary + timings.
SW_MAX_TURN_TOKENS (default 256) = generation cap per turn.
Demonstration mixing (round 8, 12-08): with SW_DEMO_FILE (sw_demos.jsonl) and SW_DEMO_SLOT=k set, in training the
k-th sample of every prompt group (sample.index % n_samples_per_prompt == k) is not sampled from the model: the gold
demonstration of that variation (when the file has one) is replayed through the environment, turn by turn, with the
same token bookkeeping (log-probs 0.0, they were not sampled). It is kept only when the replay completes the task;
otherwise that sample is sampled as usual. md["sw_ep"]["demo"] = True marks it; sw_rewards leaves such samples out
of the sampled-rollout metrics. Never in evaluation.
"""
import asyncio, json, logging, os, time  # noqa: E401
from dataclasses import dataclass
from typing import Any

from sw_client import SWClient
from sw_env import IM_END, SWEpisode, assistant_text, tool_response_suffix, tool_specs

logger = logging.getLogger(__name__)


@dataclass
class Runtime:
    tokenizer: Any
    post: Any
    url: str


_RUNTIME = None  # tests inject one
_CLIENT = None
_DEMOS = None


def demos():
    """label -> [(thought, tool name, arguments), ...] of the demonstration in SW_DEMO_FILE; {} when unset."""
    global _DEMOS
    if _DEMOS is None:
        _DEMOS = {}
        p = os.environ.get("SW_DEMO_FILE", "")
        if p:
            for line in open(p):
                d = json.loads(line)
                if d.get("ok"):
                    _DEMOS[d["label"]] = [(m.get("content") or "", m["tool_calls"][0]["function"]["name"],
                                           m["tool_calls"][0]["function"]["arguments"])
                                          for m in d["messages"] if m["role"] == "assistant"]
            logger.info("sw demonstration mixing: %d demonstrations from %s, slot %s", len(_DEMOS), p,
                        os.environ.get("SW_DEMO_SLOT", "-1"))
    return _DEMOS


def demo_turns(args, sample, evaluation):
    """The demonstration to replay for this sample, or None."""
    slot = int(os.environ.get("SW_DEMO_SLOT", "-1"))
    if evaluation or slot < 0 or sample.index is None:
        return None
    n = int(getattr(args, "n_samples_per_prompt", 1) or 1)
    if n < 2 or sample.index % n != slot:
        return None
    return demos().get(sample.label)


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


async def run_episode(rt, ep: SWEpisode, sampling_params: dict, max_ctx: int, max_turn: int, prefix=None,
                      on_step=None) -> dict:
    """prefix: the first steps of another episode of the same task (see Branch) -- replayed through the environment
    instead of generated, loss mask 0; returns {"diverged": True} when the replay does not reproduce them.
    on_step(k, snapshot_fn): called after step k (and once with k = 0 before the first step) while the episode goes on."""
    tok = rt.tokenizer
    t_env = time.time()
    msgs = await asyncio.to_thread(ep.start)
    env_s, gen_s = time.time() - t_env, 0.0
    prompt_ids = _enc(tok, tok.apply_chat_template(msgs, tools=tool_specs(), tokenize=False, add_generation_prompt=True))
    im_end = _im_end(tok)
    resp, logps, mask = [], [], []
    status = "completed"
    steps = []  # per step: (text, finish, tool contents, span, n_gen, n_obs, ctx_before, end of its tokens in resp)
    if prefix:
        t0 = time.time()
        for text, fin, cont0, span, n_gen, n_obs, ctx0, _end in prefix["steps"]:
            rec, cont = await asyncio.to_thread(ep.step, text, fin)
            if cont != cont0:  # the environment did not repeat itself (or the episode ended): not a shared prefix
                if not ep.done:
                    await asyncio.to_thread(ep.stop, "diverged")
                return {"aborted": False, "diverged": True}
            rec.update(span=list(span), n_gen_tokens=n_gen, n_obs_tokens=n_obs, ctx_before=ctx0)
        env_s += time.time() - t0
        L = prefix["len"]
        resp, logps, mask = list(prefix["resp"][:L]), list(prefix["logps"][:L]), [0] * L
        steps = list(prefix["steps"])

    def snap():
        return {"steps": list(steps), "resp": list(resp), "logps": list(logps), "len": len(resp), "score": ep.score}
    if on_step and not ep.done:
        on_step(len(steps), snap)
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
        text = tok.decode(ids)
        rec, cont = await asyncio.to_thread(ep.step, text, fin)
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
        steps.append((text, fin, cont, [s, s + len(ids)], len(ids), len(glue), used, len(resp)))
        if on_step:
            on_step(len(steps), snap)
    return {"aborted": False, "prompt_ids": prompt_ids, "resp_ids": resp, "logps": logps, "mask": mask,
            "status": status, "im_end": im_end, "env_s": env_s, "gen_s": gen_s}


class Branch:
    """Shared prefix, branching mid-way (SW_BRANCH=1, training rollouts only; EVAL_PLAN deviation 17 addendum 17).
    In every prompt group sample 0 is the trunk: it draws a branch step t (uniform over 0 .. gold_len - 1) and, when
    it has taken t steps and the episode still goes on, publishes those steps.  The other samples of the group replay
    them through the environment (no generation, loss mask 0) and sample their own continuation from there; the trunk's
    first t steps get loss mask 0 as well.  So only decisions after the branch point are trained, and the group mean
    return is a baseline for exactly that state.  t = 0, a trunk that ends before step t, a replay the environment does
    not reproduce, or a trunk that does not publish within SW_BRANCH_WAIT_S seconds: an ordinary independent episode.
    SW_BRANCH=2 (12-09, EVAL_PLAN deviation 17 addendum 20): the prefix is trained as well.  Samples 1 .. k-1 of the
    group (k = SW_BRANCH_SCRATCH, default half the group) are ordinary independent episodes, samples k .. n-1 branch
    from the trunk as above, and the trunk keeps loss mask 1 on its first t steps.  With SW_CREDIT=branch,
    sw_rewards gives the trunk's prefix the advantage V(branch state) - V(start) and every continuation from the
    branch state R - V(branch state), V(start) = mean return of the episodes that ran from the start, V(branch state)
    = mean return of the trunk and the branches."""
    groups = {}

    @staticmethod
    def mode():
        return os.environ.get("SW_BRANCH", "0")

    @staticmethod
    def scratch(args):
        """SW_BRANCH=2: how many samples of a group run from the start (the trunk included)."""
        n = int(getattr(args, "n_samples_per_prompt", 1) or 1)
        return max(1, min(n - 1, int(os.environ.get("SW_BRANCH_SCRATCH", n // 2))))

    @classmethod
    def on(cls, args, sample, evaluation):
        n = int(getattr(args, "n_samples_per_prompt", 1) or 1)
        return (not evaluation and cls.mode() in ("1", "2") and n >= 2 and sample.index is not None)

    @classmethod
    def group(cls, args, sample):
        n = int(getattr(args, "n_samples_per_prompt", 1) or 1)
        key = (sample.label, sample.index // n)
        g = cls.groups.get(key)
        if g is None:
            g = cls.groups[key] = {"fut": asyncio.get_running_loop().create_future(), "left": n}
        return key, g, sample.index % n == 0

    @classmethod
    def leave(cls, key, g):
        g["left"] -= 1
        if g["left"] <= 0:
            cls.groups.pop(key, None)

    @staticmethod
    def draw(sample, gold_len):
        import random
        return random.Random(f"{os.environ.get('SW_BRANCH_SEED', '0')}|{sample.label}|{sample.index}").randrange(max(1, int(gold_len)))


DEMO_WAIT = ("I will wait1.", "act", {"command": "wait1"})  # wording of the demonstrations' own wait1 steps
DEMO_EXTRA_WAITS = 2  # as many as the gold paths carry after the last connection


async def run_demo(rt, ep: SWEpisode, turns, max_ctx: int):
    """Replay a demonstration through the environment; same result dict as run_episode, or None when the replay
    does not complete the task or does not fit the context (the caller then samples as usual)."""
    tok = rt.tokenizer
    t_env = time.time()
    msgs = await asyncio.to_thread(ep.start)
    prompt_ids = _enc(tok, tok.apply_chat_template(msgs, tools=tool_specs(), tokenize=False, add_generation_prompt=True))
    resp, logps, mask = [], [], []
    # Some tasks (electrical circuits) only register completion on the environment's next tick, and whether that
    # falls on the last demonstrated step varies from run to run; the gold paths end in "wait1" steps for this.
    queue = list(turns) + [DEMO_WAIT] * DEMO_EXTRA_WAITS
    i = 0
    while i < len(queue):
        thought, name, a = queue[i]
        if ep.done:
            break
        used = len(prompt_ids) + len(resp)
        text = assistant_text(thought, name, a)
        ids = _enc(tok, text)
        if used + len(ids) > max_ctx:
            break
        s = len(resp)
        resp += ids; logps += [0.0] * len(ids); mask += [1] * len(ids)  # noqa: E702
        rec, cont = await asyncio.to_thread(ep.step, text, "stop")
        rec.update(span=[s, len(resp)], n_gen_tokens=len(ids), n_obs_tokens=0, ctx_before=used)
        if cont is None:
            break
        glue = _enc(tok, tool_response_suffix(cont))
        if len(prompt_ids) + len(resp) + len(glue) > max_ctx:
            break
        resp += glue; logps += [0.0] * len(glue); mask += [0] * len(glue)  # noqa: E702
        rec["n_obs_tokens"] = len(glue)
        if not rec.get("fault"):  # a spuriously failed step is issued again
            i += 1
    if not ep.done:
        await asyncio.to_thread(ep.stop, "demo_incomplete")
    if ep.score < 100:
        return None
    return {"aborted": False, "prompt_ids": prompt_ids, "resp_ids": resp, "logps": logps, "mask": mask,
            "status": "completed", "im_end": _im_end(tok), "env_s": time.time() - t_env, "gen_s": 0.0}


async def generate(args, sample, sampling_params: dict, evaluation: bool = False):
    from slime.utils.types import Sample

    rt = _runtime(args)
    md = sample.metadata if sample.metadata is not None else {}
    sample.metadata = md
    max_ctx = int(getattr(args, "rollout_max_context_len", None) or 12288)
    r, is_demo = None, False
    # spurious failures: SW_FAULT_P in training rollouts, SW_FAULT_P_EVAL in evaluation (both default 0)
    fp = float(os.environ.get("SW_FAULT_P_EVAL" if evaluation else "SW_FAULT_P", "0") or 0)
    fkey = sample.label if evaluation else f"{sample.label}|{sample.index}"
    turns = demo_turns(args, sample, evaluation)
    if turns:
        ep = SWEpisode(md["sw"], client(), fault_p=fp, fault_key=fkey)
        r = await run_demo(rt, ep, turns, max_ctx)
        is_demo = r is not None
        if r is None:
            logger.warning("sw demonstration replay of %s did not complete the task (score %s); sampling instead",
                           sample.label, ep.score)
    max_turn = int(os.environ.get("SW_MAX_TURN_TOKENS", 256))
    br = None
    if r is None and Branch.on(args, sample, evaluation):
        key, g, trunk = Branch.group(args, sample)
        br = {"trunk": trunk, "t": 0, "fallback": None}
        mode2 = Branch.mode() == "2"
        if mode2:
            n_grp = int(getattr(args, "n_samples_per_prompt", 1) or 1)
            br["role"] = "trunk" if trunk else ("scratch" if sample.index % n_grp < Branch.scratch(args) else "branch")
        try:
            if trunk:
                t_star = Branch.draw(sample, md["sw"].get("gold_len") or 1)

                def publish(k, snap):
                    if k == t_star and not g["fut"].done():
                        g["fut"].set_result(snap() if k > 0 else "start")
                ep = SWEpisode(md["sw"], client())
                r = await run_episode(rt, ep, sampling_params, max_ctx, max_turn, on_step=publish)
                pub = g["fut"].result() if g["fut"].done() else None
                if isinstance(pub, dict) and not r["aborted"]:
                    if mode2:  # the prefix stays trained; sw_rewards needs its length
                        br["prefix_len"] = pub["len"]
                    else:
                        r["mask"][:pub["len"]] = [0] * pub["len"]
                    br["t"] = t_star
                else:
                    br["fallback"] = "start" if t_star == 0 else "trunk_ended"
            elif br.get("role") == "scratch":
                pass  # an ordinary independent episode (below)
            else:
                try:
                    pre = await asyncio.wait_for(asyncio.shield(g["fut"]), float(os.environ.get("SW_BRANCH_WAIT_S", 900)))
                except asyncio.TimeoutError:
                    pre = "timeout"
                if isinstance(pre, dict):
                    ep = SWEpisode(md["sw"], client())
                    r = await run_episode(rt, ep, sampling_params, max_ctx, max_turn, prefix=pre)
                    if r.get("diverged"):
                        r, br["fallback"] = None, "diverged"
                    else:
                        br["t"] = len(pre["steps"])
                        if mode2:
                            br["prefix_len"] = pre["len"]
                else:
                    br["fallback"] = pre  # "start" | "trunk_ended" | "timeout"
        finally:
            if trunk and not g["fut"].done():
                g["fut"].set_result("trunk_ended")  # the trunk ended (or failed) before its branch step
            Branch.leave(key, g)
    if r is None:
        ep = SWEpisode(md["sw"], client(), fault_p=fp, fault_key=fkey)
        r = await run_episode(rt, ep, sampling_params, max_ctx, max_turn)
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
    if is_demo:
        md["sw_ep"]["demo"] = True
    if br is not None:
        md["sw_ep"]["branch"] = br
    return sample
