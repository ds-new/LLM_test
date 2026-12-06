"""ScienceWorld reward / post-process / logging hooks for slime.
  --custom-rm-path sw_rewards.reward_sw  --custom-reward-post-process-path sw_rewards.reward_post_process
  --custom-rollout-log-function-path sw_rewards.rollout_log  --custom-eval-rollout-log-function-path sw_rewards.eval_log
  --reward-key score  --eval-reward-key score
SW_CREDIT=traj (T): one scalar per trajectory, A = R - group mean (GRPO, no std).
SW_CREDIT=step (S): work/algo stepcredit (unchanged) through this adapter: each turn = Step(cost 0, r_out = the turn's
reward); a positive score increment = "answering" the next of K=5 pseudo-questions, so stepcredit's phase (number of
answered questions) = number of positive increments so far (cap 4; the 5th+ increments carry no submit); phi = ();
StepParams(baseline=SW_BASELINE [phase], proc_scale 0). Needs --custom-advantage-function-path
step_slime.token_advantages (ALGO_DIR on PYTHONPATH). Metrics: $SW_METRICS_JSONL (keys finrl/sw_* so that finrl's
fin_metrics_export maps them to rollout/fin_sw_*), tensorboard / wandb through slime's logging_utils.
"""
import json, logging, os, time  # noqa: E401

logger = logging.getLogger(__name__)
K = 5


def score_of(info):
    s = info["summary"]
    return {"score": float(s["return"]), "raw_score": s["score"], "success": float(s["success"]),
            "steps": s["steps"], "invalid": s["n_invalid"], "compressed": s["n_compressed"], "cut": s["n_cut"]}


async def reward_sw(args, sample, **kw):
    samples = sample if isinstance(sample, list) else [sample]
    out = []
    for s in samples:
        info = (s.metadata or {}).get("sw_ep")
        if info is None:
            s.remove_sample = True
            out.append({"score": 0.0, "aborted": True})
        else:
            out.append(score_of(info))
    return out if isinstance(sample, list) else out[0]


def _score(s):
    return float(s.reward["score"]) if isinstance(s.reward, dict) else float(s.reward)


def _keys(samples, args):
    n = getattr(args, "n_samples_per_prompt", 1)
    has = any(s.group_index is not None for s in samples)
    return [s.group_index if has else i // n for i, s in enumerate(samples)]


def build_traj(SC, turns, score, group, key=None):
    steps, n_pos = [], 0
    for t in turns:
        q = None
        if t["reward"] > 0 and t["score_after"] > t["score_before"] and n_pos < K:
            q, n_pos = n_pos, n_pos + 1
        sp = t.get("span")
        steps.append(SC.Step(cost=0.0, r_out=float(t["reward"]), submit_q=q, submit_correct=True if q is not None else None,
                             tags={"kind": t.get("tool") or "invalid", "invalid": bool(t.get("invalid"))},
                             span=tuple(sp) if sp else None))
    return SC.Traj(group=group, steps=steps, k=K, score=float(score), key=key)


def reward_post_process(args, samples):
    raw = [_score(s) for s in samples]
    keys = _keys(samples, args)
    if os.environ.get("SW_CREDIT", "traj") != "step":
        g = {}
        for k, r in zip(keys, raw):
            g.setdefault(k, []).append(r)
        return raw, [r - sum(g[k]) / len(g[k]) for k, r in zip(keys, raw)]
    import step_slime
    import stepcredit as SC
    step_slime.check_args(args)
    trajs, owner = [], []
    for i, (s, k) in enumerate(zip(samples, keys)):
        info = (s.metadata or {}).get("sw_ep")
        if info and info["turns"] and not getattr(s, "remove_sample", False):
            trajs.append(build_traj(SC, info["turns"], raw[i], k, s.index))
            owner.append(i)
    p = SC.StepParams(baseline=os.environ.get("SW_BASELINE", "phase"), proc_scale=0.0)
    res = SC.compute(trajs, p) if trajs else {"A": []}
    pos = {i: n for n, i in enumerate(owner)}
    scal = []
    for i, s in enumerate(samples):
        L = int(s.response_length or 0)
        n = pos.get(i)
        if n is None:
            s.teacher_log_probs = [0.0] * L
            scal.append(0.0)
        else:
            s.teacher_log_probs = SC.token_advantages([st.span for st in trajs[n].steps], res["A"][n], L)
            scal.append(float(res["A"][n][0]) if res["A"][n] else 0.0)
    err = max((abs(SC.sum_check(t)[0]) for t in trajs), default=0.0)
    if err > 1e-6:
        logger.error("sw step rewards do not add up to the return: %s", err)
    return raw, scal


def metrics(samples, prefix="finrl/sw_"):
    rows = [(s.metadata or {}).get("sw_ep") for s in samples]
    rows = [r for r in rows if r]
    if not rows:
        return {}
    n = len(rows)
    S = [r["summary"] for r in rows]
    steps = sum(x["steps"] for x in S)
    env_s, gen_s = sum(r["env_s"] for r in rows), sum(r["gen_s"] for r in rows)
    m = {"score": sum(x["score"] if x["score"] > 0 else 0 for x in S) / n, "success": sum(x["success"] for x in S) / n,
         "steps": steps / n, "invalid_rate": sum(x["n_invalid"] for x in S) / max(1, steps),
         "compressed_rate": sum(1 for x in S if x["n_compressed"]) / n, "cut_rate": sum(1 for x in S if x["n_cut"]) / n,
         "step_limit_rate": sum(1 for x in S if x["end"] == "step_limit") / n,
         "context_end_rate": sum(1 for x in S if x["end"] == "context") / n,
         "env_over_gen": env_s / gen_s if gen_s > 0 else 0.0, "n": float(n)}
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r["summary"]["success"])
    m.update({f"succ_{t}": sum(v) / len(v) for t, v in by.items()})
    return {prefix + k: v for k, v in m.items()}


def _emit(args, m, kind, rollout_id, step_key):
    path = os.environ.get("SW_METRICS_JSONL")
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps({"kind": kind, "rollout_id": int(rollout_id), "time": time.time(), **m}) + "\n")
    logger.info("sw %s %s: %s", kind, rollout_id, {k: round(v, 4) for k, v in m.items()})
    r = m.get("finrl/sw_env_over_gen")
    if r is not None:  # speed criterion: sampling slowdown = 1 + env/gen must stay <= 2
        print(f"SW_SPEED rollout={rollout_id} env/gen={r:.3f} slowdown={1 + r:.2f}x", flush=True)
    if getattr(args, "use_tensorboard", False) or getattr(args, "use_wandb", False):
        from slime.observability import logging_utils
        from slime.observability.metric_utils import compute_rollout_step
        logging_utils.log(args, dict(m, **{step_key: compute_rollout_step(args, rollout_id)}), step_key=step_key)


def rollout_log(rollout_id, args, samples, extra, rollout_time) -> bool:
    try:
        m = metrics(samples)
        if m:
            m["finrl/sw_rollout_time_s"] = float(rollout_time or 0.0)
            _emit(args, m, "rollout", rollout_id, "rollout/step")
        tdir = os.environ.get("SW_TRACE_DIR")
        if tdir:
            os.makedirs(tdir, exist_ok=True)
            with open(os.path.join(tdir, "trace.jsonl"), "a") as f:
                for s in samples:
                    if (s.metadata or {}).get("sw_ep"):
                        f.write(json.dumps({"rollout_id": rollout_id, "sample_index": s.index, **s.metadata["sw_ep"]}) + "\n")
    except Exception as e:  # never break training
        logger.warning("sw rollout_log failed: %r", e)
    return False


def eval_log(rollout_id, args, data, extra=None) -> bool:
    try:
        m = {}
        for key, d in (data or {}).items():
            if isinstance(d, dict) and d.get("samples"):
                m.update({k.replace("finrl/sw_", f"eval/sw_{key}/"): v for k, v in metrics(d["samples"]).items()})
        if m:
            _emit(args, m, "eval", rollout_id, "eval/step")
    except Exception as e:
        logger.warning("sw eval_log failed: %r", e)
    return False


def macro(rows):
    """rows of sw_eval: per-task mean score (negative -> 0) / success, macro average over tasks."""
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r["summary"])
    per = {t: {"n": len(v), "score": sum(max(0, x["score"]) for x in v) / len(v),
               "success": sum(x["success"] for x in v) / len(v)} for t, v in sorted(by.items())}
    return {"per_task": per, "macro_score": sum(v["score"] for v in per.values()) / max(1, len(per)),
            "macro_success": sum(v["success"] for v in per.values()) / max(1, len(per)),
            "micro_score": sum(max(0, r["summary"]["score"]) for r in rows) / max(1, len(rows)), "n": len(rows)}
