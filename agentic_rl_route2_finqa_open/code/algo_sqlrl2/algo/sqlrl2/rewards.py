"""v2 reward: outcome reward minus per-call costs, shared by the whole trajectory.

slime hooks
  --custom-rm-path                     rewards.reward_sql
  --custom-reward-post-process-path    rewards.reward_post_process
  --custom-rollout-log-function-path   rewards.rollout_log
  --reward-key score     --eval-reward-key correct

Definitions (K questions in the episode; K = 1 except in session mode)
  o_q   = r_correct (1.0)   if question q was submitted and results_equal(pred, gold)
          r_wrong   (0.0)   if submitted but wrong / not executable / constant SQL (reads no table)
          r_nosubmit(-0.1)  if not submitted (text answer, budget exhausted, truncated, context overflow)
  R_out = mean_q o_q
  C     = min(cost_cap, sum over calls of cost_scale * cost[tool])      (duplicates and invalid calls included)
  R     = R_out - C            (one scalar per trajectory; NO per-turn / process reward)
Advantage (all arms identical): A_i = R_i - mean_{j in group(i)} R_j   ("mean"; "std" optional, not advised)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os

import result_match
from sql_env import ExecResult, get_executor
from sqlrl_config import SQLRL2Config

logger = logging.getLogger(__name__)


def _load(path):
    import importlib

    mod, fn = path.rsplit(".", 1)
    return getattr(importlib.import_module(mod), fn)


def outcome_value(submitted: bool, correct: bool, cfg: SQLRL2Config) -> float:
    if not submitted:
        return cfg.r_nosubmit
    return cfg.r_correct if correct else cfg.r_wrong


def trajectory_cost(turns: list[dict], cfg: SQLRL2Config) -> tuple[float, float]:
    """(raw cost, clipped cost) recomputed from the per-turn log (each record carries the charged cost)."""
    raw = sum(float(t.get("cost", 0.0)) for t in turns)
    return raw, min(raw, cfg.cost_cap)


def score_trajectory(info: dict, cfg: SQLRL2Config, env=None) -> dict:
    """Execute (normally cache hits) and score one episode. Synchronous; run it in a thread."""
    env = env or get_executor(cfg.env_config())
    eq = _load(cfg.results_equal_path) if cfg.results_equal_path else result_match.results_equal
    db = info["db_path"]
    golds, subs = info["golds"], info["submitted_sqls"]
    per_q = []
    gold_tables = []
    gold_error = None
    for gsql, psql in zip(golds, subs):
        g = env.execute(db, gsql)
        gold_tables.append(sorted(g.tables_read) if g.ok else [])
        if not g.ok or g.truncated:
            gold_error = g.error or "gold result truncated"
            per_q.append({"submitted": psql is not None, "correct": 0, "constant": False})
            continue
        if psql is None:
            per_q.append({"submitted": False, "correct": 0, "constant": False})
            continue
        p: ExecResult = env.execute(db, psql)
        const = bool(p.ok and not p.tables_read and g.tables_read)
        ok = bool(eq(p, g, result_match.order_matters_for(gsql))) if p.ok else False
        if const and cfg.constant_sql_is_wrong:
            ok = False
        per_q.append({"submitted": True, "correct": int(ok), "constant": const, "exec_ok": p.ok})
    outs = [outcome_value(q["submitted"], bool(q["correct"]), cfg) for q in per_q]
    r_out = sum(outs) / len(outs)
    raw_cost, cost = trajectory_cost(info["turns"], cfg)
    summ = info.get("summary") or {}
    k = len(per_q)
    out = {
        "score": r_out - cost,
        "outcome": r_out,
        "cost": cost,
        "cost_raw": raw_cost,
        "correct": sum(q["correct"] for q in per_q) / k,
        "submitted": sum(q["submitted"] for q in per_q) / k,
        "per_question": per_q,
        "n_calls": summ.get("n_calls", 0),
        "n_turns": summ.get("n_turns", len(info["turns"])),
        "constant_submit": sum(q["constant"] for q in per_q),
        "gold_tables": gold_tables,  # r2: required tables for the process reward (stepcredit.py); not in score
    }
    if gold_error:
        out["gold_error"] = gold_error
        out["score"] = 0.0
    return out


# ----------------------------------------------------------------------------- slime: --custom-rm-path
async def reward_sql(args, sample, **kwargs):
    """Single Sample -> dict; list[Sample] (batched rm) -> list[dict]."""
    cfg = SQLRL2Config.from_args(args)
    env = get_executor(cfg.env_config())
    samples = sample if isinstance(sample, list) else [sample]
    loop = asyncio.get_running_loop()
    outs = []
    for s in samples:
        info = (s.metadata or {}).get("sqlrl2")
        if info is None:  # aborted before any turn
            outs.append({"score": 0.0, "correct": 0, "submitted": 0, "outcome": 0.0, "cost": 0.0, "aborted": True})
            s.remove_sample = True
            continue
        d = await loop.run_in_executor(env._pool, score_trajectory, info, cfg, env)
        if d.get("gold_error"):
            s.remove_sample = True
        outs.append(d)
    return outs if isinstance(sample, list) else outs[0]


# ----------------------------------------------------------------------------- slime: post-process
def _score(sample) -> float:
    r = sample.reward
    return float(r["score"]) if isinstance(r, dict) else float(r)


def compute_advantages(samples, cfg: SQLRL2Config, n_samples_per_prompt: int, rollout_batch_size: int):
    """(raw_rewards, advantages), one trajectory-constant value per Sample (one Sample per trajectory)."""
    raw = [_score(s) for s in samples]
    has_groups = any(s.group_index is not None for s in samples)
    if has_groups and any(s.group_index is None for s in samples):
        raise ValueError("group_index must be set on all samples or none")
    complete = len(samples) == n_samples_per_prompt * rollout_batch_size
    keys = []
    for pos, s in enumerate(samples):
        if has_groups:
            keys.append(s.group_index)
        else:
            keys.append(pos // n_samples_per_prompt if complete else 0)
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
    cfg = SQLRL2Config.from_args(args)
    if getattr(args, "normalize_advantages", False):
        logger.warning("sqlrl2: --normalize-advantages re-whitens our advantages per DP rank; not intended")
    if cfg.credit == "step":  # r2: per-step credit (stepcredit.py); "traj" below is v2 unchanged
        import step_slime

        return step_slime.step_post_process(args, samples, cfg)
    raw, adv = compute_advantages(samples, cfg, getattr(args, "n_samples_per_prompt", 1),
                                  getattr(args, "rollout_batch_size", 1))
    return raw, adv


# ----------------------------------------------------------------------------- metrics / trace
def trajectory_metrics(samples) -> dict:
    """Per-trajectory statistics of one rollout batch (prefix sqlrl2/)."""
    rows = []
    loss_tokens = train_tokens = 0
    for s in samples:
        train_tokens += len(s.tokens or [])
        loss_tokens += sum(s.loss_mask or [])
        r = s.reward
        info = (s.metadata or {}).get("sqlrl2")
        if not isinstance(r, dict) or info is None:
            continue
        rows.append((r, info))
    n = len(rows)
    if n == 0:
        return {}

    def mean(f):
        return sum(f(r, i) for r, i in rows) / n

    calls = sum(i["summary"]["n_calls"] for _, i in rows)
    out = {
        "sqlrl2/trajectories": n,
        "sqlrl2/train_tokens": train_tokens,
        "sqlrl2/loss_tokens": loss_tokens,
        "sqlrl2/acc": mean(lambda r, i: float(r.get("correct", 0))),
        "sqlrl2/submitted": mean(lambda r, i: float(r.get("submitted", 0))),
        "sqlrl2/score": mean(lambda r, i: float(r.get("score", 0))),
        "sqlrl2/outcome": mean(lambda r, i: float(r.get("outcome", 0))),
        "sqlrl2/cost": mean(lambda r, i: float(r.get("cost", 0))),
        "sqlrl2/n_calls": calls / n,
        "sqlrl2/n_turns": mean(lambda r, i: float(i["summary"]["n_turns"])),
        "sqlrl2/budget_use": mean(lambda r, i: float(i["summary"]["budget_use"])),
        "sqlrl2/budget_exhausted": mean(lambda r, i: float(i["summary"]["end_reason"] == "budget")),
        "sqlrl2/truncated": mean(lambda r, i: float(i["status"] == "truncated")),
        "sqlrl2/text_end": mean(lambda r, i: float(i["summary"]["end_reason"] == "text")),
        "sqlrl2/blind_submit": mean(lambda r, i: float(i["summary"]["blind_submit"])),
        "sqlrl2/constant_submit": mean(lambda r, i: float(r.get("constant_submit", 0) > 0)),
        "sqlrl2/dup_rate": sum(i["summary"]["n_duplicate"] for _, i in rows) / max(1, calls),
        "sqlrl2/invalid_rate": sum(i["summary"]["n_invalid"] for _, i in rows) / max(1, calls),
        "sqlrl2/tool_error_rate": sum(i["summary"]["n_tool_errors"] for _, i in rows) / max(1, calls),
        "sqlrl2/meta_denied": mean(lambda r, i: float(i["summary"]["n_meta_denied"])),
        "sqlrl2/gen_tokens": mean(lambda r, i: float(sum(t.get("n_gen_tokens", 0) for t in i["turns"]))),
        "sqlrl2/obs_tokens": mean(lambda r, i: float(sum(t.get("n_obs_tokens", 0) for t in i["turns"]))),
    }
    tools = ("list_tables", "describe_table", "sample_rows", "search_values", "execute_sql", "submit_sql")
    for t in tools:
        out[f"sqlrl2/calls_{t}"] = mean(lambda r, i, t=t: float(i["summary"]["tool_counts"].get(t, 0)))
    hist = {}
    for _, i in rows:
        b = min(i["summary"]["n_calls"], 20)
        hist[b] = hist.get(b, 0) + 1
    for b, c in sorted(hist.items()):
        out[f"sqlrl2/calls_frac_{b}"] = c / n
    return out


def trace_record(rollout_id, s) -> dict:
    """One json object per trajectory: everything needed for offline attribution (v1 lacked per-turn data)."""
    r = s.reward if isinstance(s.reward, dict) else {"score": s.reward}
    info = (s.metadata or {}).get("sqlrl2", {})
    turns = []
    for t in info.get("turns", []):
        turns.append({k: t.get(k) for k in (
            "turn", "action", "tool", "args", "ok", "error_type", "duplicate_of", "result_chars", "result_truncated",
            "tables", "n_gen_tokens", "n_obs_tokens", "cost", "cum_cost", "question", "finish_reason", "n_tool_calls",
            "span", "calls_used")})
    return {
        "rollout_id": rollout_id, "group_index": s.group_index, "sample_index": s.index,
        "ids": info.get("ids"), "db_id": info.get("db_id"),
        "tokens_sha1": hashlib.sha1(str(list(s.tokens or [])).encode()).hexdigest(), "n_tokens": len(s.tokens or []),
        "prompt_len": info.get("prompt_len"), "loss_tokens": sum(s.loss_mask or []),
        "score": r.get("score"), "outcome": r.get("outcome"), "cost": r.get("cost"), "correct": r.get("correct"),
        "submitted": r.get("submitted"), "per_question": r.get("per_question"), "status": info.get("status"),
        "summary": info.get("summary"), "turns": turns, "submitted_sqls": info.get("submitted_sqls"),
        "gold_tables": r.get("gold_tables"),
    }


def write_trace(path, rollout_id, samples):
    with open(path, "a") as f:
        for s in samples:
            f.write(json.dumps(trace_record(rollout_id, s), ensure_ascii=False) + "\n")


def rollout_log(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """``--custom-rollout-log-function-path rewards.rollout_log``: sqlrl2/* metrics to tensorboard and, when
    env SQLRL2_TRACE_DIR is set, per-trajectory records to $SQLRL2_TRACE_DIR/trace.jsonl. Returns False so
    slime's default rollout logging still runs."""
    try:
        tdir = os.environ.get("SQLRL2_TRACE_DIR")
        if tdir:
            os.makedirs(tdir, exist_ok=True)
            write_trace(os.path.join(tdir, "trace.jsonl"), rollout_id, samples)
    except Exception as e:  # never break training
        logger.warning("sqlrl2 trace failed: %r", e)
    try:
        m = trajectory_metrics(samples)
        if not m:
            return False
        logger.info("sqlrl2 rollout %s: %s", rollout_id, {k: round(v, 4) for k, v in m.items()})
        tdir = os.environ.get("SQLRL2_TRACE_DIR")
        if tdir:  # r2: per-step metrics written as they happen (wandb-independent record)
            with open(os.path.join(tdir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps({"rollout_id": rollout_id, **m}) + "\n")
        if getattr(args, "use_tensorboard", False) or getattr(args, "use_wandb", False):
            from slime.observability import logging_utils
            from slime.observability.metric_utils import compute_rollout_step

            m["rollout/step"] = compute_rollout_step(args, rollout_id)
            logging_utils.log(args, m, step_key="rollout/step")
    except Exception as e:
        logger.warning("sqlrl2 rollout_log failed: %r", e)
    return False
