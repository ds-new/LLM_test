"""slime glue for per-step credit (sqlrl2_credit: step). slime commit 79aa41a8.

How a per-token advantage reaches the policy loss without splitting a trajectory into per-turn Samples:
  1. rewards.reward_post_process (--custom-reward-post-process-path, called by BatchBuilder.convert,
     batch_builder.py:207-209, 263) computes A_t per turn (stepcredit.compute) and writes the per-response-token
     array into Sample.teacher_log_probs (types.py:146; list[float], len = response_length).
  2. BatchBuilder.convert copies it to train_data["teacher_log_probs"] (batch_builder.py:437-438); split_by_dp
     keeps the key (field list, batch_builder.py:484); tensorize turns it into float32 (rollout_data_utils.py:23,
     35-41); the actor slices it with the same CP rule as rollout_log_probs and moves it to GPU
     (actor.py:260-273, cp_utils.slice_log_prob_with_cp asserts len == response_length).
  3. --custom-advantage-function-path step_slime.token_advantages replaces the advantage estimator
     (loss.py:779-782): advantages = returns = that array. Nothing else reads teacher_log_probs unless --use-opd
     (loss.py:830, placement_group.py:196); OPD is refused here. train_metric_utils.py:188 logs its per-rollout
     mean under the name "teacher_log_probs" -- that is our mean token advantage, not a teacher.
Cost: zero extra training tokens (one Sample per trajectory, as in v2). Per-token loss weight with
loss_reducer.constant_denominator_reducer = A_t / (C * B): no length bias (tests/test_step_slime.py).
"""

from __future__ import annotations

import json
import logging
import os

import sqlrl_adapter
import stepcredit as SC

logger = logging.getLogger(__name__)
ADV_FN = "step_slime.token_advantages"
_CALLS = {"n": 0}


def _score(sample) -> float:
    r = sample.reward
    return float(r["score"]) if isinstance(r, dict) else float(r)


def check_args(args):
    path = getattr(args, "custom_advantage_function_path", None)
    if path != ADV_FN:
        raise ValueError(f"sqlrl2_credit=step needs --custom-advantage-function-path {ADV_FN} (got {path!r}); "
                         "otherwise slime would silently train on one scalar per trajectory")
    if getattr(args, "use_opd", False):
        raise ValueError("sqlrl2_credit=step carries advantages in teacher_log_probs: incompatible with --use-opd")
    if getattr(args, "normalize_advantages", False):
        raise ValueError("sqlrl2_credit=step: do not combine with --normalize-advantages")
    if getattr(args, "calculate_per_token_loss", False) is False and \
            getattr(args, "custom_pg_loss_reducer_function_path", None) is None:
        logger.warning("sqlrl2 step credit with slime's default per-rollout-mean reducer: per-token weight "
                       "A_t / L_i (length bias); use loss_reducer.constant_denominator_reducer")


def group_keys(samples, n_samples_per_prompt, rollout_batch_size):
    """Same grouping as rewards.compute_advantages."""
    has_groups = any(s.group_index is not None for s in samples)
    complete = len(samples) == n_samples_per_prompt * rollout_batch_size
    keys = []
    for pos, s in enumerate(samples):
        keys.append(s.group_index if has_groups else (pos // n_samples_per_prompt if complete else 0))
    return keys


def traj_from_sample(s, group, cfg=None):
    return sqlrl_adapter.from_sample(s, group, cfg)


def step_post_process(args, samples, cfg):
    check_args(args)
    raw = [_score(s) for s in samples]
    keys = group_keys(samples, getattr(args, "n_samples_per_prompt", 1), getattr(args, "rollout_batch_size", 1))
    trajs, owner = [], []
    for i, (s, k) in enumerate(zip(samples, keys)):
        tr = traj_from_sample(s, k, cfg)
        if tr is not None and tr.steps:
            trajs.append(tr)
            owner.append(i)
    p = cfg.step_params()
    if p.note() and not _CALLS.get("noted"):
        _CALLS["noted"] = True
        logger.warning("sqlrl2 step credit: %s", p.note())
    res = SC.compute(trajs, p) if trajs else {"A": [], "V": [], "G": [], "Gfit": [], "diag": {}}
    per_sample = {i: n for n, i in enumerate(owner)}
    scalar = []
    for i, s in enumerate(samples):
        L = int(s.response_length or 0)
        n = per_sample.get(i)
        if n is None:
            s.teacher_log_probs = [0.0] * L
            scalar.append(0.0)
            continue
        spans = [st.span for st in trajs[n].steps]
        s.teacher_log_probs = SC.token_advantages(spans, res["A"][n], L)
        scalar.append(float(res["A"][n][0]) if res["A"][n] else 0.0)
    try:
        _log(args, trajs, res, p)
    except Exception as e:  # never break training
        logger.warning("sqlrl2 step log failed: %r", e)
    return raw, scalar


def step_metrics(trajs, res) -> dict:
    cls = {}

    def add(name, a):
        c = cls.setdefault(name, [0.0, 0])
        c[0] += a
        c[1] += 1

    for tr, As in zip(trajs, res["A"]):
        for st, r, a in zip(tr.steps, tr.rows, As):
            add("all", a)
            add(f"phase{r['phase']}", a)
            if st.tags.get("dup"):
                add("dup", a)
            if st.tags.get("irrelevant"):
                add("irrelevant", a)
            if r["new_info"]:
                add("new_info", a)
            if r["submit_correct"] is True:
                add("submit_correct", a)
            if r["submit_correct"] is False:
                add("submit_wrong", a)
            if r["full_any"]:
                add("full_" + ("submit" if r["submit"] else "continue"), a)
    out = {f"sqlrl2_step/adv_{k}": v[0] / v[1] for k, v in cls.items() if v[1]}
    out.update({f"sqlrl2_step/n_{k}": float(v[1]) for k, v in cls.items()})
    ev = SC.explained_variance(res["Gfit"], res["V"]) if res.get("Gfit") else None
    if ev is not None:
        out["sqlrl2_step/explained_variance"] = ev
    allA = [a for As in res["A"] for a in As]
    if allA:
        out["sqlrl2_step/adv_abs_mean"] = sum(abs(a) for a in allA) / len(allA)
        out["sqlrl2_step/adv_pos_frac"] = sum(a > 0 for a in allA) / len(allA)
    proc = [r["r_proc"] for tr in trajs for r in tr.rows]
    if proc:
        out["sqlrl2_step/proc_sum_mean"] = sum(proc) / max(1, len(trajs))
    sums = [SC.sum_check(tr) for tr in trajs]
    if sums:
        out["sqlrl2_step/max_abs_sum_err"] = max(abs(a) for a, _ in sums)
    return out


def _log(args, trajs, res, p):
    step = _CALLS["n"] + int(getattr(args, "start_rollout_id", 0) or 0)
    _CALLS["n"] += 1
    m = step_metrics(trajs, res)
    if m.get("sqlrl2_step/max_abs_sum_err", 0.0) > 1e-6:
        logger.error("sqlrl2 step rewards do not add up to the trajectory score: %s", m["sqlrl2_step/max_abs_sum_err"])
    logger.info("sqlrl2 step-credit %s: %s", step, {k: round(v, 4) for k, v in m.items()})
    tdir = os.environ.get("SQLRL2_TRACE_DIR")
    if tdir:
        os.makedirs(tdir, exist_ok=True)
        with open(os.path.join(tdir, "step_adv.jsonl"), "a") as f:
            for tr, A, V in zip(trajs, res["A"], res["V"]):
                f.write(json.dumps({"post_call": step, "group": str(tr.group), "sample_index": tr.key,
                                    "A": [round(a, 5) for a in A], "V": [round(v, 5) for v in V],
                                    "r": [round(r["r"], 5) for r in tr.rows],
                                    "r_proc": [round(r["r_proc"], 5) for r in tr.rows],
                                    "psi": [round(r["psi"], 4) for r in tr.rows]}) + "\n")
            f.write(json.dumps({"post_call": step, "metrics": m, "diag": {k: v for k, v in res["diag"].items()
                                                                           if k != "beta_all"},
                                "beta": res["diag"].get("beta_all")}) + "\n")
    if getattr(args, "use_tensorboard", False) or getattr(args, "use_wandb", False):
        from slime.observability import logging_utils
        from slime.observability.metric_utils import compute_rollout_step

        m["rollout/step"] = compute_rollout_step(args, step)
        logging_utils.log(args, m, step_key="rollout/step")


# ----------------------------------------------------------------------------- actor side
def token_advantages(args, rollout_data) -> None:
    """--custom-advantage-function-path step_slime.token_advantages (runs in every Megatron actor, after KL).
    advantages = returns = the per-token array carried in teacher_log_probs (already CP-sliced, on GPU)."""
    if getattr(args, "use_opd", False):
        raise ValueError("step_slime.token_advantages: --use-opd would consume teacher_log_probs")
    tl = rollout_data.get("teacher_log_probs")
    if tl is None:
        raise RuntimeError("step_slime.token_advantages: no per-token advantages in rollout_data['teacher_log_probs'] "
                           "(is sqlrl2_credit=step set in the hook YAML?)")
    kl = rollout_data["kl"]
    assert len(tl) == len(kl), (len(tl), len(kl))
    adv = []
    for a, k in zip(tl, kl):
        assert tuple(a.shape) == tuple(k.shape), (tuple(a.shape), tuple(k.shape))
        adv.append(a.to(device=k.device, dtype=k.dtype))
    rollout_data["advantages"] = adv
    rollout_data["returns"] = [a.clone() for a in adv]
