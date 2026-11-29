"""Rewards for the three groups + per-turn credit assignment.

slime hooks
  --custom-rm-path                     rewards.reward_sql
  --custom-reward-post-process-path    rewards.reward_post_process
  --reward-key score    (slime's own logging / dynamic filters read the trajectory scalar)
  --eval-reward-key correct

Definitions (K = number of assistant turns, t = 1..K; see DESIGN.md section 3 for the rationale)
  Phi_t   = partial_match(result of the SQL issued in turn t, gold result)   (execute or submit turns)
            turns without an executable query: 0 ("zero", default) or Phi_{t-1} ("hold");  Phi_0 = 0
  R_out   = r_correct (1.0) if a submission exists and results_equal(pred, gold)
            r_wrong   (0.0) if a submission exists but is wrong / not executable
            r_nosubmit(-0.1) if nothing was submitted (text answer, malformed, truncated, out of turns)
  A:  R = R_out;                                         every turn's return G_t = R
  B:  R = R_out + sum_{query turns} (b_exec*1[exec ok] + b_phi*Phi_t);   G_t = R
  C:  r_t = c_lambda*(Phi_t - Phi_{t-1}) + 1[t=K]*R_out;  G_t = sum_{k>=t} c_gamma^(k-t) r_k;  R = G_1
      (gamma=1:  G_t = R_out + c_lambda*(Phi_K - Phi_{t-1}),  R = R_out + c_lambda*Phi_K)
Advantage (identical rule for all groups; computed over the whole rollout batch, prompt group g):
  mu_g = mean over trajectories j in g of R_j ;  sigma_g = unbiased std of R_j
  A_{i,t} = G_{i,t} - mu_g                                   (adv_norm="mean", default)
  A_{i,t} = (G_{i,t} - mu_g) / (max(sigma_g, std_floor) + 1e-6)  (adv_norm="std"; std_floor=0 == slime GRPO)
  Each segment (turn) of trajectory i gets A_{i,t}; for A/B this equals slime's GRPO advantage.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass

import result_match
from sql_env import ExecResult, get_executor
from sqlrl_config import SQLRLConfig

logger = logging.getLogger(__name__)

QUERY_ACTIONS = ("execute", "submit", "submit_text")
SUBMIT_ACTIONS = ("submit", "submit_text")


def _load(path):
    import importlib

    mod, fn = path.rsplit(".", 1)
    return getattr(importlib.import_module(mod), fn)


def get_matchers(cfg: SQLRLConfig):
    eq = _load(cfg.results_equal_path) if cfg.results_equal_path else result_match.results_equal
    pm = _load(cfg.partial_match_path) if cfg.partial_match_path else result_match.partial_match
    return eq, pm


# ----------------------------------------------------------------------------- pure reward math
@dataclass
class TurnScore:
    action: str
    is_query: bool
    exec_ok: bool
    phi: float


def outcome_reward(submitted: bool, correct: bool, cfg: SQLRLConfig) -> float:
    if not submitted:
        return cfg.r_nosubmit
    return cfg.r_correct if correct else cfg.r_wrong


def phis_with_policy(turns: list[TurnScore], policy: str) -> list[float]:
    out, prev = [], 0.0
    for t in turns:
        if t.is_query and t.exec_ok:
            v = t.phi
        else:
            v = 0.0 if policy == "zero" else prev
        out.append(v)
        prev = v
    return out


def group_returns(group: str, turns: list[TurnScore], r_out: float, cfg: SQLRLConfig) -> dict:
    """Trajectory scalar R, per-turn rewards r_t and per-turn returns G_t for one trajectory."""
    K = len(turns)
    phi = phis_with_policy(turns, cfg.c_phi_on_error)
    if group == "A":
        R = r_out
        return {"score": R, "returns": [R] * K, "turn_rewards": [0.0] * (K - 1) + [R] if K else [], "phi": phi}
    if group == "B":
        proc = sum(cfg.b_exec * float(t.exec_ok) + cfg.b_phi * t.phi for t in turns if t.is_query)
        R = r_out + proc
        return {"score": R, "returns": [R] * K, "turn_rewards": None, "phi": phi, "process": proc}
    if group == "C":
        if K == 0:
            return {"score": r_out, "returns": [], "turn_rewards": [], "phi": []}
        r = []
        prev = 0.0
        for k in range(K):
            r.append(cfg.c_lambda * (phi[k] - prev))
            prev = phi[k]
        r[-1] += r_out
        G = [0.0] * K
        acc = 0.0
        for k in range(K - 1, -1, -1):
            acc = r[k] + cfg.c_gamma * acc
            G[k] = acc
        return {"score": G[0], "returns": G, "turn_rewards": r, "phi": phi, "process": G[0] - r_out}
    raise ValueError(group)


def score_trajectory(info: dict, gold_sql: str, cfg: SQLRLConfig, env=None) -> dict:
    """Execute (cache hits, normally) and score one trajectory. Synchronous; run it in a thread."""
    env = env or get_executor(cfg.env_config())
    eq, pm = get_matchers(cfg)
    db = info["db_path"]
    gold = env.execute(db, gold_sql)
    base = {"group": cfg.group, "n_turns": len(info["turns"])}
    if not gold.ok or gold.truncated:
        return {**base, "score": 0.0, "returns": [0.0] * len(info["turns"]), "correct": 0, "submitted": 0,
                "gold_error": gold.error or "gold result truncated", "phi": []}
    turn_scores = []
    for t in info["turns"]:
        a = t["action"]
        if a in QUERY_ACTIONS and t.get("sql"):
            res: ExecResult = env.execute(db, t["sql"])
            turn_scores.append(TurnScore(a, True, bool(res.ok), float(pm(res, gold)) if res.ok else 0.0))
        else:
            turn_scores.append(TurnScore(a or "none", False, False, 0.0))
    submitted = info.get("submitted_sql") is not None
    correct = False
    if submitted:
        pred = env.execute(db, info["submitted_sql"])
        correct = bool(eq(pred, gold, result_match.order_matters_for(gold_sql)))
    r_out = outcome_reward(submitted, correct, cfg)
    out = group_returns(cfg.group, turn_scores, r_out, cfg)
    q = [t for t in turn_scores if t.is_query]
    out.update(base)
    out.update(
        correct=int(correct),
        submitted=int(submitted),
        outcome=r_out,
        phi_final=out["phi"][-1] if out["phi"] else 0.0,
        exec_ok_rate=(sum(t.exec_ok for t in q) / len(q)) if q else 0.0,
    )
    return out


# ----------------------------------------------------------------------------- slime: --custom-rm-path
def _gold_sql(sample) -> str:
    md = sample.metadata or {}
    g = md.get("gold_sql") or sample.label
    if isinstance(g, dict):
        g = g.get("sql") or g.get("query")
    if not g:
        raise ValueError("sample needs label (gold SQL) or metadata.gold_sql")
    return g


async def reward_sql(args, sample, **kwargs):
    """Single Sample -> dict; list[Sample] (segments of one trajectory, or a batch with --group-rm)
    -> list[dict]. Every dict has 'score' (trajectory scalar) and 'returns' (per-turn G_t)."""
    cfg = SQLRLConfig.from_args(args)
    env = get_executor(cfg.env_config())
    samples = sample if isinstance(sample, list) else [sample]
    loop = asyncio.get_running_loop()

    # segments of the same trajectory share metadata["sqlrl"]; score each trajectory once
    by_traj: dict[int, dict] = {}
    for s in samples:
        info = s.metadata["sqlrl"]
        if id(info) not in by_traj:
            by_traj[id(info)] = await loop.run_in_executor(
                env._pool, score_trajectory, info, _gold_sql(s), cfg, env
            )
    outs = []
    for s in samples:
        d = dict(by_traj[id(s.metadata["sqlrl"])])
        seg = (s.metadata or {}).get("sqlrl_segment")
        d["turn"] = seg["turn"] if seg else None
        if d.get("gold_error"):
            s.remove_sample = True
        outs.append(d)
    return outs if isinstance(sample, list) else outs[0]


# ----------------------------------------------------------------------------- slime: post-process
def _sample_return(sample, cfg: SQLRLConfig) -> float:
    r = sample.reward
    if not isinstance(r, dict):  # foreign reward: treat as trajectory scalar
        return float(r)
    seg = (sample.metadata or {}).get("sqlrl_segment")
    turn = seg["turn"] if seg else r.get("turn")
    if turn is None:
        if cfg.group == "C" and r.get("n_turns", 0) > 1 and not cfg.allow_scalar_c:
            raise ValueError("group C sample without segment info: per-turn credit would silently degrade")
        return float(r["score"])
    return float(r["returns"][turn - 1])


def _score(sample) -> float:
    r = sample.reward
    return float(r["score"]) if isinstance(r, dict) else float(r)


def compute_advantages(samples, cfg: SQLRLConfig, n_samples_per_prompt: int, rollout_batch_size: int):
    """Pure function behind reward_post_process; returns (raw_rewards, advantages) per sample."""
    raw = [_score(s) for s in samples]
    has_groups = any(s.group_index is not None for s in samples)
    if has_groups and any(s.group_index is None for s in samples):
        raise ValueError("group_index must be set on all samples or none")
    rollouts: dict = {}
    for pos, s in enumerate(samples):
        rid = s.rollout_id if s.rollout_id is not None else s.index
        key = ("r", rid) if rid is not None else ("p", pos)
        if key in rollouts:
            g, sc, _ = rollouts[key]
            if g != s.group_index or abs(sc - raw[pos]) > 1e-9:
                raise ValueError(f"segments of rollout {rid} disagree on group or trajectory score")
        else:
            rollouts[key] = (s.group_index, raw[pos], len(rollouts))
    complete = len(rollouts) == n_samples_per_prompt * rollout_batch_size
    groups: dict = {}
    for g, sc, position in rollouts.values():
        if not has_groups:
            g = position // n_samples_per_prompt if complete else 0
        groups.setdefault(g, []).append(sc)
    stats = {}
    for g, vals in groups.items():
        mu = sum(vals) / len(vals)
        if len(vals) > 1:
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))
        else:
            sd = None
        stats[g] = (mu, sd)
    adv = []
    for pos, s in enumerate(samples):
        rid = s.rollout_id if s.rollout_id is not None else s.index
        key = ("r", rid) if rid is not None else ("p", pos)
        g, _, position = rollouts[key]
        if not has_groups:
            g = position // n_samples_per_prompt if complete else 0
        mu, sd = stats[g]
        a = _sample_return(s, cfg) - mu
        if cfg.adv_norm == "std" and sd is not None:
            a = a / (max(sd, cfg.std_floor) + 1e-6)
        adv.append(a)
    return raw, adv


def reward_post_process(args, samples):
    cfg = SQLRLConfig.from_args(args)
    if getattr(args, "advantage_estimator", "grpo") not in ("grpo", "gspo", "cispo"):
        logger.warning("sqlrl: reward_post_process returns final advantages; use --advantage-estimator grpo")
    if getattr(args, "normalize_advantages", False):
        logger.warning("sqlrl: --normalize-advantages re-whitens our advantages per DP rank; not intended")
    raw, adv = compute_advantages(
        samples, cfg, getattr(args, "n_samples_per_prompt", 1), getattr(args, "rollout_batch_size", 1)
    )
    try:
        trajs = {}
        for s in samples:
            if isinstance(s.reward, dict):
                trajs[s.rollout_id if s.rollout_id is not None else s.index] = s.reward
        n = max(1, len(trajs))
        logger.info(
            "sqlrl batch: group=%s trajectories=%d segments=%d acc=%.3f submitted=%.3f mean_turns=%.2f "
            "mean_score=%.3f",
            cfg.group, len(trajs), len(samples),
            sum(r.get("correct", 0) for r in trajs.values()) / n,
            sum(r.get("submitted", 0) for r in trajs.values()) / n,
            sum(r.get("n_turns", 0) for r in trajs.values()) / n,
            sum(r.get("score", 0.0) for r in trajs.values()) / n,
        )
    except Exception:  # logging must never break training
        pass
    return raw, adv


# ----------------------------------------------------------------------------- slime: rollout log
def trajectory_metrics(samples) -> dict:
    """Per-TRAJECTORY statistics of one rollout batch (segments of a trajectory counted once).

    slime's own rollout metrics (response_len/*, and on the train side rollout/raw_reward, rollout/rewards)
    are averaged over training samples, i.e. over *segments* in segment mode: a 4-turn trajectory weighs
    4x a 1-turn one. These are the unbiased per-trajectory numbers the analysis should use."""
    trajs = {}
    n_seg = 0
    train_tokens = 0
    loss_tokens = 0
    for s in samples:
        n_seg += 1
        train_tokens += len(s.tokens or [])
        loss_tokens += sum(s.loss_mask or [])
        r = s.reward
        if not isinstance(r, dict):
            continue
        key = (s.group_index, s.rollout_id if s.rollout_id is not None else s.index)
        if key not in trajs:
            info = (s.metadata or {}).get("sqlrl", {})
            trajs[key] = (r, info.get("summary") or {}, info.get("status"))  # trajectory status (segments differ)
    n = len(trajs)
    if n == 0:
        return {}
    vals = list(trajs.values())

    def mean(f):
        return sum(f(r, sm, st) for r, sm, st in vals) / n

    out = {
        "sqlrl/trajectories": n,
        "sqlrl/segments": n_seg,
        "sqlrl/segments_per_traj": n_seg / n,
        "sqlrl/train_tokens": train_tokens,  # sum of sequence lengths the trainer processes (all segments)
        "sqlrl/loss_tokens": loss_tokens,
        "sqlrl/acc": mean(lambda r, sm, st: float(r.get("correct", 0))),
        "sqlrl/submitted": mean(lambda r, sm, st: float(r.get("submitted", 0))),
        "sqlrl/score": mean(lambda r, sm, st: float(r.get("score", 0.0))),
        "sqlrl/outcome": mean(lambda r, sm, st: float(r.get("outcome", 0.0))),
        "sqlrl/phi_final": mean(lambda r, sm, st: float(r.get("phi_final", 0.0))),
        "sqlrl/exec_ok_rate": mean(lambda r, sm, st: float(r.get("exec_ok_rate", 0.0))),
        "sqlrl/n_turns": mean(lambda r, sm, st: float(r.get("n_turns", 0))),
        "sqlrl/n_tool_errors": mean(lambda r, sm, st: float(sm.get("n_tool_errors", 0))),
        "sqlrl/truncated": mean(lambda r, sm, st: float(st == "truncated")),
        "sqlrl/gold_error": mean(lambda r, sm, st: float(bool(r.get("gold_error")))),
    }
    hist = {}
    for r, _, _ in vals:
        k = int(r.get("n_turns", 0))
        hist[k] = hist.get(k, 0) + 1
    for k, c in sorted(hist.items()):
        out[f"sqlrl/turns_frac_{k}"] = c / n
    return out


def write_trace(path, rollout_id, samples):
    """One json line per trajectory (segments merged): ids, full token sha1, reward, turns. Used to check
    that groups A/B/C sample identical trajectories at step 0 and for offline trajectory inspection."""
    import hashlib
    import json

    seen = {}
    for s in samples:  # the longest segment of a trajectory carries its full token sequence
        key = (s.group_index, s.rollout_id if s.rollout_id is not None else s.index)
        if key not in seen or len(s.tokens) > len(seen[key].tokens):
            seen[key] = s
    with open(path, "a") as f:
        for (g, rid), s in sorted(seen.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1] or 0)):
            r = s.reward if isinstance(s.reward, dict) else {"score": s.reward}
            info = (s.metadata or {}).get("sqlrl", {})
            f.write(json.dumps({
                "rollout_id": rollout_id, "group_index": g, "sample_index": rid, "id": (s.metadata or {}).get("id"),
                "tokens_sha1": hashlib.sha1(str(list(s.tokens)).encode()).hexdigest(), "n_tokens": len(s.tokens),
                "score": r.get("score"), "correct": r.get("correct"), "n_turns": r.get("n_turns"),
                "returns": r.get("returns"), "phi": r.get("phi"), "status": info.get("status"),
                "actions": [t.get("action") for t in info.get("turns", [])], "submitted_sql": info.get("submitted_sql"),
            }, ensure_ascii=False) + "\n")


def rollout_log(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    """slime hook ``--custom-rollout-log-function-path rewards.rollout_log``.

    Adds per-trajectory metrics under ``sqlrl/*`` and returns False, so slime's default rollout logging
    still runs (slime/observability/rollout_metrics.py:273-286). If env SQLRL_TRACE_DIR is set, also
    appends per-trajectory records to $SQLRL_TRACE_DIR/trace.jsonl."""
    import os

    try:
        tdir = os.environ.get("SQLRL_TRACE_DIR")
        if tdir:
            os.makedirs(tdir, exist_ok=True)
            write_trace(os.path.join(tdir, "trace.jsonl"), rollout_id, samples)
    except Exception as e:  # never break training
        logger.warning("sqlrl trace failed: %r", e)
    try:
        m = trajectory_metrics(samples)
        if not m:
            return False
        logger.info("sqlrl rollout %s: %s", rollout_id, {k: round(v, 4) for k, v in m.items()})
        if getattr(args, "use_tensorboard", False) or getattr(args, "use_wandb", False):
            from slime.observability import logging_utils
            from slime.observability.metric_utils import compute_rollout_step

            m["rollout/step"] = compute_rollout_step(args, rollout_id)
            logging_utils.log(args, m, step_key="rollout/step")
    except Exception as e:  # logging must never break training
        logger.warning("sqlrl rollout_log failed: %r", e)
    return False
