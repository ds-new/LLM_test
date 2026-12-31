"""Thin adapter: one FinQA-Open episode -> the algorithm executor's environment-agnostic records
(work/algo/sqlrl2/stepcredit.py: Step / Traj / StepParams / compute / token_advantages; step_slime.py for the
argument checks, step metrics and the actor-side advantage function). Must be on PYTHONPATH after this directory.

Mapping (one step = one assistant turn of fin_episode):
  Step.cost            turn["cost"] (charged per-call cost; duplicates / invalid calls included; capped by stepcredit)
  Step.r_out           first submission of question q: (r_correct | r_wrong) / K; never-submitted questions add
                       r_nosubmit / K each on the LAST turn  -> sum_t r_out = R_out of fin_rewards.score_info
  Step.phi_before/after  turn["phiq_before"] / turn["phiq_after"]: per-question fraction of N_q obtained (fin_potential;
                       an empty N_q stays 0)
  Step.submit_q / submit_correct   0-based question index / judged correct, on the first submission of q only
  Step.features        numeric state features of s_t (FEATURES below; computed before the turn's action)
  Step.tags            kind (tool name or action), dup, invalid, tool_error, new_info (reporting only)
  Step.span            turn["span"] (generated tokens of the turn in the response)
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os

logger = logging.getLogger(__name__)
TOOLS = ("search_filings", "read_page", "table_schema", "lookup_table", "calculate", "submit_answer")
FEATURES = ("calls_frac", "budget_left_frac", "ctx_frac", "phi_unanswered", "gold_page_opened_unanswered",
            "gold_page_hit_unanswered", "nongold_pages_opened", "n_dup", "n_invalid", "n_err", "consec_search",
            "lstar_unanswered", "steps_unanswered", "ev_table_unanswered", "ev_text_unanswered",
            "last_search", "last_read", "last_lookup", "last_calc", "last_submit", "last_invalid") + \
    tuple(f"n_{t}" for t in TOOLS)


def features(state: dict) -> dict:
    b = max(1, int(state.get("budget") or 1))
    tc = state.get("tool_counts") or {}
    la = state.get("last_action")
    f = {"calls_frac": state.get("calls_used", 0) / b, "budget_left_frac": state.get("budget_left", b) / b,
         "ctx_frac": float(state.get("ctx_frac", 0.0)), "phi_unanswered": float(state.get("phi_unanswered", 0.0)),
         "gold_page_opened_unanswered": float(state.get("gold_page_opened_unanswered", 0.0)),
         "gold_page_hit_unanswered": float(state.get("gold_page_hit_unanswered", 0.0)),
         "nongold_pages_opened": min(5, state.get("nongold_pages_opened", 0)) / 5.0,
         "n_dup": min(5, state.get("n_dup", 0)) / 5.0, "n_invalid": min(5, state.get("n_invalid", 0)) / 5.0,
         "n_err": min(5, state.get("n_err", 0)) / 5.0, "consec_search": min(5, state.get("consec_search", 0)) / 5.0,
         "lstar_unanswered": float(state.get("lstar_unanswered", 0.0)) / 8.0,
         "steps_unanswered": float(state.get("steps_unanswered", 0.0)) / 3.0,
         "ev_table_unanswered": float(state.get("ev_table_unanswered", 0.0)),
         "ev_text_unanswered": float(state.get("ev_text_unanswered", 0.0)),
         "last_search": float(la == "search_filings"), "last_read": float(la == "read_page"),
         "last_lookup": float(la in ("lookup_table", "table_schema")), "last_calc": float(la == "calculate"),
         "last_submit": float(la == "submit_answer"), "last_invalid": float(la == "invalid")}
    for t in TOOLS:
        f[f"n_{t}"] = min(10, tc.get(t, 0)) / 10.0
    return f


def build_traj(SC, turns: list, per_question: list, k: int, score: float, group, key=None, *, r_correct=1.0,
               r_wrong=0.0, r_nosubmit=-0.1):
    steps = []
    answered = set()
    T = len(turns)
    for i, t in enumerate(turns):
        act = t.get("action")
        r_out = 0.0
        sq = None
        corr = None
        if act == "submit":
            q = int(t.get("question") or 1) - 1
            if q not in answered:
                sq = q
                corr = bool(per_question[q].get("correct"))
                r_out = (r_correct if corr else r_wrong) / k
                answered.add(q)
        if i == T - 1:
            r_out += sum(1 for pq in per_question if not pq.get("submitted")) * r_nosubmit / k
        before = tuple(t.get("phiq_before") or [0.0] * k)
        after = tuple(t.get("phiq_after") if t.get("phiq_after") is not None else before)
        tags = {"kind": t.get("tool") if act in ("tool", "submit", "duplicate", "unavailable") else act,
                "dup": act == "duplicate", "invalid": act == "invalid", "tool_error": act == "tool" and t.get("ok") is False,
                "new_info": bool(t.get("new_items"))}
        sp = t.get("span")
        steps.append(SC.Step(cost=float(t.get("cost") or 0.0), r_out=r_out, phi_before=before, phi_after=after,
                             submit_q=sq, submit_correct=corr, features=features(t.get("state") or {}), tags=tags,
                             span=tuple(sp) if sp is not None else None))
    return SC.Traj(group=group, steps=steps, k=k, score=float(score), key=key)


def _kw(cfg):
    return {"r_correct": cfg.r_correct, "r_wrong": cfg.r_wrong, "r_nosubmit": cfg.r_nosubmit}


def traj_from_sample(SC, s, group, cfg):
    info = (s.metadata or {}).get("finrl_ep")
    r = s.reward
    if info is None or not isinstance(r, dict) or getattr(s, "remove_sample", False) or r.get("aborted") \
            or not info.get("turns"):
        return None
    return build_traj(SC, info["turns"], r.get("per_question") or info["per_question"], int(info["summary"]["k"]),
                      float(r["score"]), group, key=s.index, **_kw(cfg))


def traj_from_info(SC, info: dict, score: float, group, cfg, key=None):
    """Offline variant (scripted policies, replay of trace.jsonl records)."""
    return build_traj(SC, info["turns"], info["per_question"], int(info["summary"]["k"]), float(score), group,
                      key=key, **_kw(cfg))


def step_params(SC, cfg):
    """FinConfig -> SC.StepParams (only the fields the algo side defines)."""
    names = {f.name for f in dataclasses.fields(SC.StepParams)}
    want = {"cost_cap": cfg.cost_cap, "proc_form": cfg.proc_form, "proc_coef": cfg.proc_coef,
            "proc_scale": cfg.proc_scale, "baseline": cfg.step_baseline, "gae_lambda": cfg.gae_lambda,
            "ridge_alpha": cfg.ridge_alpha, "v_target": cfg.v_target, "adv_norm": cfg.adv_norm,
            "std_floor": cfg.std_floor}
    return SC.StepParams(**{k: v for k, v in want.items() if k in names})


_CALLS: dict = {"n": 0}


def step_post_process(args, samples, cfg):
    import step_slime
    import stepcredit as SC

    from fin_rewards import _score, group_keys

    step_slime.check_args(args)
    raw = [_score(s) for s in samples]
    keys = group_keys(samples, getattr(args, "n_samples_per_prompt", 1), getattr(args, "rollout_batch_size", 1))
    trajs, owner = [], []
    for i, (s, k) in enumerate(zip(samples, keys)):
        tr = traj_from_sample(SC, s, k, cfg)
        if tr is not None and tr.steps:
            trajs.append(tr)
            owner.append(i)
    p = step_params(SC, cfg)
    if hasattr(p, "note") and p.note() and not _CALLS.get("noted"):
        _CALLS["noted"] = True
        logger.warning("finrl step credit: %s", p.note())
    res = SC.compute(trajs, p) if trajs else {"A": [], "V": [], "G": [], "Gfit": [], "diag": {}}
    pos = {i: n for n, i in enumerate(owner)}
    scalar = []
    for i, s in enumerate(samples):
        L = int(s.response_length or 0)
        n = pos.get(i)
        if n is None:
            s.teacher_log_probs = [0.0] * L
            scalar.append(0.0)
            continue
        s.teacher_log_probs = SC.token_advantages([st.span for st in trajs[n].steps], res["A"][n], L)
        scalar.append(float(res["A"][n][0]) if res["A"][n] else 0.0)
    try:
        _log(args, trajs, res)
    except Exception as e:  # never break training
        logger.warning("finrl step log failed: %r", e)
    return raw, scalar


def _log(args, trajs, res):
    import time

    import step_slime

    from fin_rewards import append_jsonl

    step = _CALLS["n"] + int(getattr(args, "start_rollout_id", 0) or 0)
    _CALLS["n"] += 1
    m = {k.replace("sqlrl2_step/", "finrl_step/"): v for k, v in step_slime.step_metrics(trajs, res).items()}
    if m.get("finrl_step/max_abs_sum_err", 0.0) > 1e-6:
        logger.error("finrl step rewards do not add up to the trajectory score: %s", m["finrl_step/max_abs_sum_err"])
    tdir = os.environ.get("FINRL_TRACE_DIR")
    if tdir:
        rows = []
        for tr, A, V in zip(trajs, res["A"], res["V"]):
            rows.append({"post_call": step, "group": str(tr.group), "sample_index": tr.key,
                         "kind": [st.tags.get("kind") for st in tr.steps], "A": [round(a, 5) for a in A],
                         "V": [round(v, 5) for v in V], "r": [round(r["r"], 5) for r in tr.rows],
                         "r_proc": [round(r["r_proc"], 5) for r in tr.rows]})
        append_jsonl(os.path.join(tdir, "step_adv.jsonl"), rows)
    mpath = os.environ.get("FINRL_METRICS_JSONL")
    if mpath:
        diag = {k: v for k, v in res.get("diag", {}).items() if k != "beta_all" and not isinstance(v, (list, dict))}
        append_jsonl(mpath, [{"kind": "step_credit", "post_call": step, "time": time.time(), **m, "diag": diag}])
    if getattr(args, "use_tensorboard", False) or getattr(args, "use_wandb", False):
        from slime.observability import logging_utils
        from slime.observability.metric_utils import compute_rollout_step

        m["rollout/step"] = compute_rollout_step(args, step)
        logging_utils.log(args, m, step_key="rollout/step")


FIELDS = {
    "Step.cost": "turn.cost",
    "Step.r_out": "(r_correct|r_wrong)/K on the first submission of q; r_nosubmit/K per unsubmitted question on the last turn",
    "Step.phi_before/after": "turn.phiq_before / turn.phiq_after",
    "Step.submit_q": "turn.question - 1 (first submission only)", "Step.submit_correct": "turn.correct",
    "Step.features": "fin_credit.features(turn.state): " + ", ".join(FEATURES),
    "Step.tags": "kind, dup, invalid, tool_error, new_info", "Step.span": "turn.span",
}


def dump_fields() -> str:
    return json.dumps(FIELDS, indent=1, ensure_ascii=False)
