"""FinQA-Open reward / post-process / logging hooks for slime.

  --custom-rm-path                     fin_rewards.reward_fin
  --custom-reward-post-process-path    fin_rewards.reward_post_process
  --custom-rollout-log-function-path   fin_rewards.rollout_log
  --reward-key score    --eval-reward-key correct
  (credit = step additionally: --custom-advantage-function-path step_slime.token_advantages  [work/algo])

Definitions (K questions):
  o_q   = r_correct (1) if submitted and judged correct; r_wrong (0) if submitted and wrong;
          r_nosubmit (-0.1) if never submitted (text end, budget, truncation)
  R_out = mean_q o_q ;  C = min(cost_cap, sum of charged per-call costs) ;  score R = R_out - C
  credit = traj: A_i = R_i - mean_group R  (v2 behaviour; adv_norm std optional)
  credit = step: per-turn rewards / Phi / baseline / GAE by work/algo stepcredit via fin_credit (the per-token
                 array travels in Sample.teacher_log_probs; see work/algo/sqlrl2/step_slime.py)

Logging (never breaks training):
  $FINRL_TRACE_DIR/trace.jsonl   one record per trajectory (turns with state features, Phi, costs)
  $FINRL_METRICS_JSONL           one line per rollout step: every finrl/* metric (+ finrl_step/* when credit=step)
                                 written and flushed immediately -> tailed by the wandb forwarder
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time

from fin_config import FinConfig

logger = logging.getLogger(__name__)
TOOLS = ("search_filings", "read_page", "table_schema", "lookup_table", "calculate", "submit_answer")


def score_info(info: dict, cfg: FinConfig) -> dict:
    pq = info["per_question"]
    k = len(pq)
    outs = [(cfg.r_correct if q["correct"] else cfg.r_wrong) if q["submitted"] else cfg.r_nosubmit for q in pq]
    r_out = sum(outs) / k
    raw = math.fsum(float(t.get("cost") or 0.0) for t in info["turns"])
    cost = min(raw, cfg.cost_cap)
    s = info["summary"]
    return {"score": r_out - cost, "outcome": r_out, "cost": cost, "cost_raw": raw,
            "correct": sum(q["correct"] for q in pq) / k, "strict": sum(q["strict"] for q in pq) / k,
            "ignore_sign": sum(q["ignore_sign"] for q in pq) / k, "submitted": sum(q["submitted"] for q in pq) / k,
            "per_question": pq, "n_calls": s["n_calls"], "n_turns": s["n_turns"], "phi_final": s["phi_final"]}


async def reward_fin(args, sample, **kwargs):
    cfg = FinConfig.from_args(args)
    samples = sample if isinstance(sample, list) else [sample]
    outs = []
    for s in samples:
        info = (s.metadata or {}).get("finrl_ep")
        if info is None:
            outs.append({"score": 0.0, "correct": 0, "submitted": 0, "outcome": 0.0, "cost": 0.0, "aborted": True})
            s.remove_sample = True
            continue
        outs.append(score_info(info, cfg))
    return outs if isinstance(sample, list) else outs[0]


def _score(sample) -> float:
    r = sample.reward
    return float(r["score"]) if isinstance(r, dict) else float(r)


def group_keys(samples, n_samples_per_prompt: int, rollout_batch_size: int) -> list:
    has = any(s.group_index is not None for s in samples)
    if has and any(s.group_index is None for s in samples):
        raise ValueError("group_index must be set on all samples or none")
    complete = len(samples) == n_samples_per_prompt * rollout_batch_size
    return [s.group_index if has else (pos // n_samples_per_prompt if complete else 0) for pos, s in enumerate(samples)]


def traj_advantages(samples, cfg: FinConfig, n: int, b: int):
    raw = [_score(s) for s in samples]
    keys = group_keys(samples, n, b)
    groups: dict = {}
    for k, r in zip(keys, raw):
        groups.setdefault(k, []).append(r)
    stats = {}
    for k, v in groups.items():
        mu = sum(v) / len(v)
        sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
        stats[k] = (mu, sd)
    adv = []
    for k, r in zip(keys, raw):
        mu, sd = stats[k]
        a = r - mu
        if cfg.adv_norm == "std" and sd is not None:
            a = a / (max(sd, cfg.std_floor) + 1e-6)
        adv.append(a)
    return raw, adv


def reward_post_process(args, samples):
    cfg = FinConfig.from_args(args)
    if getattr(args, "normalize_advantages", False):
        logger.warning("finrl: --normalize-advantages re-whitens advantages per DP rank; not intended")
    if cfg.credit == "step":
        import fin_credit

        return fin_credit.step_post_process(args, samples, cfg)
    raw, adv = traj_advantages(samples, cfg, getattr(args, "n_samples_per_prompt", 1),
                               getattr(args, "rollout_batch_size", 1))
    try:
        _traj_adv_log(args, samples, raw, adv)
    except Exception as e:
        logger.warning("finrl traj advantage log failed: %r", e)
    return raw, adv


_POST_CALLS = {"n": 0}


def traj_adv_stats(samples, raw, adv) -> dict:
    """credit/* statistics for CREDIT=traj (sequence-level advantages; same keys as the step adapter where they exist)."""
    n = len(adv)
    if not n:
        return {}
    mu = sum(adv) / n
    groups: dict = {}
    for s, r in zip(samples, raw):
        groups.setdefault(getattr(s, "group_index", None), []).append(r)
    zero = sum(1 for v in groups.values() if max(v) - min(v) < 1e-12)
    return {"credit/adv_mean": mu, "credit/adv_std": math.sqrt(sum((a - mu) ** 2 for a in adv) / n),
            "credit/adv_abs_mean": sum(abs(a) for a in adv) / n, "credit/adv_max": max(adv), "credit/adv_min": min(adv),
            "credit/zero_var_group_frac": zero / max(1, len(groups)), "credit/n_groups": float(len(groups))}


def _traj_adv_log(args, samples, raw, adv):
    step = _POST_CALLS["n"] + int(getattr(args, "start_rollout_id", 0) or 0)
    _POST_CALLS["n"] += 1
    mpath = os.environ.get("FINRL_METRICS_JSONL")
    m = traj_adv_stats(samples, raw, adv)
    if mpath and m:
        append_jsonl(mpath, [{"kind": "traj_credit", "post_call": step, "time": time.time(), **m}])


# ----------------------------------------------------------------------------- metrics
def trajectory_metrics(samples) -> dict:
    rows = []
    loss_tokens = train_tokens = 0
    for s in samples:
        train_tokens += len(s.tokens or [])
        loss_tokens += sum(s.loss_mask or [])
        info = (s.metadata or {}).get("finrl_ep")
        if isinstance(s.reward, dict) and info is not None and not s.reward.get("aborted"):
            rows.append((s.reward, info, len(s.tokens or [])))
    n = len(rows)
    if not n:
        return {}

    def mean(f):
        return sum(f(r, i) for r, i, _ in rows) / n

    calls = sum(i["summary"]["n_calls"] for _, i, _ in rows)
    ntok = sorted(L for _, _, L in rows)
    out = {
        "finrl/trajectories": n, "finrl/train_tokens": train_tokens, "finrl/loss_tokens": loss_tokens,
        "finrl/acc": mean(lambda r, i: float(r["correct"])), "finrl/acc_strict": mean(lambda r, i: float(r["strict"])),
        "finrl/submitted": mean(lambda r, i: float(r["submitted"])), "finrl/score": mean(lambda r, i: float(r["score"])),
        "finrl/outcome": mean(lambda r, i: float(r["outcome"])), "finrl/cost": mean(lambda r, i: float(r["cost"])),
        "finrl/n_calls": calls / n, "finrl/n_turns": mean(lambda r, i: float(i["summary"]["n_turns"])),
        "finrl/excess_calls": mean(lambda r, i: float(i["summary"]["excess"] or 0.0)),
        "finrl/phi_final": mean(lambda r, i: float(i["summary"]["phi_final"])),
        "finrl/budget_use": mean(lambda r, i: float(i["summary"]["budget_use"])),
        "finrl/budget_exhausted": mean(lambda r, i: float(i["summary"]["end_reason"] == "budget")),
        "finrl/truncated": mean(lambda r, i: float(i["status"] == "truncated")),
        "finrl/text_end": mean(lambda r, i: float(i["summary"]["end_reason"] == "text")),
        "finrl/blind_submit": mean(lambda r, i: float(i["summary"]["blind_submit"])),
        "finrl/dup_rate": sum(i["summary"]["n_duplicate"] for _, i, _ in rows) / max(1, calls),
        "finrl/invalid_rate": sum(i["summary"]["n_invalid"] for _, i, _ in rows) / max(1, calls),
        "finrl/tool_error_rate": sum(i["summary"]["n_tool_errors"] for _, i, _ in rows) / max(1, calls),
        "finrl/gold_page_open_rate": mean(lambda r, i: i["summary"]["gold_pages_opened"] / i["summary"]["k"]),
        "finrl/gold_page_hit_rate": mean(lambda r, i: i["summary"]["gold_pages_hit"] / i["summary"]["k"]),
        "finrl/nongold_pages_opened": mean(lambda r, i: float(i["summary"]["nongold_pages_opened"])),
        "finrl/gen_tokens": mean(lambda r, i: float(sum(t.get("n_gen_tokens", 0) for t in i["turns"]))),
        "finrl/obs_tokens": mean(lambda r, i: float(sum(t.get("n_obs_tokens", 0) for t in i["turns"]))),
        "finrl/tokens_p50": float(ntok[n // 2]), "finrl/tokens_p95": float(ntok[min(n - 1, int(0.95 * n))]),
        "finrl/tokens_max": float(ntok[-1]),
    }
    for t in TOOLS:
        out[f"finrl/calls_{t}"] = mean(lambda r, i, t=t: float(i["summary"]["tool_counts"].get(t, 0)))
    out.update(v11_metrics([i for _, i, _ in rows], "finrl/"))
    return out


def v11_metrics(infos: list, prefix: str) -> dict:
    """Extra metrics that exist only when a v1.1 switch is on (keys absent otherwise: v1.0 output unchanged)."""
    out = {}
    n = len(infos)
    if not n:
        return out
    if any("n_recovered" in i["summary"] for i in infos):
        turns = [t for i in infos for t in i["turns"]]
        out[prefix + "recovered_per_traj"] = sum(i["summary"].get("n_recovered", 0) for i in infos) / n
        out[prefix + "traj_with_recovery"] = sum(1 for i in infos if i["summary"].get("n_recovered", 0)) / n
        rec = [t for t in turns if t.get("recovered") is True]
        out[prefix + "recovered_truncated_per_traj"] = sum(1 for t in rec if t.get("action") == "truncated") / n
        out[prefix + "recovered_text_per_traj"] = sum(1 for t in rec if t.get("action") == "text") / n
        out[prefix + "excess_tool_calls"] = sum((i["summary"].get("excess") or 0) - i["summary"].get("n_recovered", 0)
                                                for i in infos) / n
    if any("cost_overlong" in i["summary"] for i in infos):
        turns = [t for i in infos for t in i["turns"]]
        out[prefix + "cost_overlong"] = sum(i["summary"].get("cost_overlong", 0.0) for i in infos) / n
        out[prefix + "overlong_turn_rate"] = sum(1 for t in turns if t.get("cost_overlong")) / max(1, len(turns))
    if any("train_fault" in i for i in infos):  # finrl_rob TRAIN_FAULT_P > 0 (absent otherwise)
        import fin_tools as FT
        nf, same, after = 0, 0, 0
        for i in infos:
            ts = i["turns"]
            for j, t in enumerate(ts):
                if t.get("action") != "fault":
                    continue
                nf += 1
                if j + 1 < len(ts):
                    after += 1
                    x = ts[j + 1]
                    same += int(isinstance(x.get("args"), dict) and x.get("tool") in FT.TOOLS and
                                FT.canonical_key(x["tool"], x["args"]) == t.get("fault_key"))
        out[prefix + "fault_calls"] = nf / n
        out[prefix + "retry_same_rate"] = same / after if after else 0.0
    return out


def trace_record(rollout_id, s) -> dict:
    r = s.reward if isinstance(s.reward, dict) else {"score": s.reward}
    info = (s.metadata or {}).get("finrl_ep", {})
    return {"rollout_id": rollout_id, "group_index": s.group_index, "sample_index": s.index,
            "sid": info.get("sid"), "qids": info.get("qids"), "company": info.get("company"),
            "tokens_sha1": hashlib.sha1(str(list(s.tokens or [])).encode()).hexdigest(),
            "n_tokens": len(s.tokens or []), "prompt_len": info.get("prompt_len"),
            "loss_tokens": sum(s.loss_mask or []), "score": r.get("score"), "outcome": r.get("outcome"),
            "cost": r.get("cost"), "correct": r.get("correct"), "submitted": r.get("submitted"),
            "per_question": r.get("per_question"), "status": info.get("status"), "summary": info.get("summary"),
            "turns": info.get("turns")}


def append_jsonl(path: str, rows: list):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def rollout_log(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """Writes trace + per-step metrics JSONL, logs finrl/* to tensorboard/wandb; returns False so slime's default
    rollout logging still runs."""
    try:
        tdir = os.environ.get("FINRL_TRACE_DIR")
        if tdir:
            append_jsonl(os.path.join(tdir, "trace.jsonl"), [trace_record(rollout_id, s) for s in samples])
    except Exception as e:
        logger.warning("finrl trace failed: %r", e)
    try:
        m = trajectory_metrics(samples)
        if not m:
            return False
        m["finrl/rollout_time_s"] = float(rollout_time or 0.0)
        mpath = os.environ.get("FINRL_METRICS_JSONL")
        if mpath:
            append_jsonl(mpath, [{"kind": "rollout", "rollout_id": int(rollout_id), "time": time.time(), **m}])
        logger.info("finrl rollout %s: %s", rollout_id, {k: round(v, 4) for k, v in m.items()})
        if getattr(args, "use_tensorboard", False) or getattr(args, "use_wandb", False):
            from slime.observability import logging_utils
            from slime.observability.metric_utils import compute_rollout_step

            m["rollout/step"] = compute_rollout_step(args, rollout_id)
            logging_utils.log(args, m, step_key="rollout/step")
    except Exception as e:
        logger.warning("finrl rollout_log failed: %r", e)
    return False


def eval_rollout_log(rollout_id, args, data, extra_metrics=None) -> bool:
    """--custom-eval-rollout-log-function-path hook: appends eval/fin_<set>/* (finrl trajectory metrics of the eval
    samples) to $FINRL_METRICS_JSONL as kind=eval and to tensorboard; returns False so slime's default eval logging
    (eval/<set> = mean reward) still runs."""
    try:
        out = {}
        for key, d in (data or {}).items():
            samples = d.get("samples") if isinstance(d, dict) else None
            if not samples:
                continue
            for k, v in trajectory_metrics(samples).items():
                out[f"eval/fin_{key}/" + k[len("finrl/"):]] = v
        if not out:
            return False
        mpath = os.environ.get("FINRL_METRICS_JSONL")
        if mpath:
            append_jsonl(mpath, [{"kind": "eval", "rollout_id": int(rollout_id), "time": time.time(), **out}])
        logger.info("finrl eval %s: %s", rollout_id, {k: round(v, 4) for k, v in out.items()})
        if getattr(args, "use_tensorboard", False) or getattr(args, "use_wandb", False):
            from slime.observability import logging_utils
            from slime.observability.metric_utils import compute_rollout_step

            out["eval/step"] = compute_rollout_step(args, rollout_id)
            logging_utils.log(args, out, step_key="eval/step")
    except Exception as e:
        logger.warning("finrl eval_rollout_log failed: %r", e)
    return False
