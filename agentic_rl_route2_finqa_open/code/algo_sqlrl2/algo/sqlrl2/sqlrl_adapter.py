"""Thin adapter: one sqlrl2 episode (turn log + scored questions) -> stepcredit.Traj (environment-agnostic records).

sqlrl2 specifics live only here:
  * step = one assistant turn (rewards.trace_record / episode.Episode turn records)
  * required information of question q = the tables its gold SQL reads (sql_env.tables_read, = metrics.gold_tables);
    phi_q = |seen & gold_q| / |gold_q| (0 if the gold SQL reads no table). "Seen" = a successful call of a tool in
    phi_tools (default describe_table, sample_rows: both print the table's columns) naming the table; list_tables,
    execute_sql, submit_sql, duplicates, failed / invalid calls reveal nothing.
  * r_out: submit_sql of question q (first answer) books o_q / K (r_correct / r_wrong); never-submitted questions book
    r_nosubmit / K each on the last turn. Charged per-call costs (turn["cost"]) are capped by stepcredit.
  * state features (before the turn): calls used / budget, its square, budget left, last call failed, correct
    submissions so far / K (hidden from the model, but fixed before the turn -> a valid baseline input), K / 3.
"""

from __future__ import annotations

import stepcredit as SC

CHARGED = ("tool", "submit", "invalid", "duplicate", "unavailable")


def _low(xs):
    return {str(x).lower() for x in (xs or ())}


def build_traj(turns, per_question, gold_tables_per_q, k, budget, score, group, *, r_correct=1.0, r_wrong=0.0,
               r_nosubmit=-0.1, phi_tools="describe_table,sample_rows", zero=False, key=None) -> SC.Traj:
    tools = {t.strip() for t in str(phi_tools).split(",") if t.strip()}
    gold = [_low(g) for g in (gold_tables_per_q or [[]] * k)]
    gold_union = set().union(*gold) if gold else set()
    seen: set = set()
    calls = 0
    last_err = False
    correct_before = 0
    answered = set()
    steps = []
    T = len(turns)

    def phis():
        return tuple((len(seen & g) / len(g)) if g else 0.0 for g in gold)

    for i, t in enumerate(turns):
        act = t.get("action")
        tool = t.get("tool")
        before = phis()
        feats = {"calls": calls / max(1, budget), "calls2": (calls / max(1, budget)) ** 2,
                 "budget_left": (budget - calls) / max(1, budget), "last_err": float(last_err),
                 "correct_before": correct_before / k, "k": k / 3.0}
        tabs = _low(t.get("tables"))
        if act == "tool" and tool in tools and t.get("ok"):
            seen |= tabs & gold_union
        after = phis()
        submit_q = None
        correct = None
        r_out = 0.0
        if act == "submit":
            q = (t.get("question") or 1) - 1
            if q not in answered:
                submit_q = q
                correct = bool(per_question[q].get("correct"))
                r_out = (r_correct if correct else r_wrong) / k
        if i == T - 1:
            r_out += sum(1 for pq in per_question if not pq.get("submitted")) * r_nosubmit / k
        view = act == "tool" and tool in ("describe_table", "sample_rows") and bool(t.get("ok"))
        tags = {"kind": tool if act in ("tool", "submit", "duplicate", "unavailable") else act,
                "dup": act == "duplicate", "irrelevant": bool(view and gold_union and not (tabs & gold_union))}
        sp = t.get("span")
        steps.append(SC.Step(cost=float(t.get("cost") or 0.0), r_out=r_out, phi_before=before, phi_after=after,
                             submit_q=submit_q, submit_correct=correct, features=feats, tags=tags,
                             span=tuple(sp) if sp is not None else None))
        if act in CHARGED:
            calls += 1
        last_err = act in ("invalid", "unavailable") or (act in ("tool", "submit") and t.get("ok") is False)
        if submit_q is not None:
            answered.add(submit_q)
            correct_before += int(correct)
    return SC.Traj(group=group, steps=steps, k=k, score=float(score), key=key, zero=zero)


def from_trace_record(r: dict, gold_by_id: dict, cfg=None) -> SC.Traj:
    """rewards.trace_record line (+ question id -> gold tables) -> Traj; group = (rollout_id, group_index)."""
    summ = r.get("summary") or {}
    ids = r.get("ids") or []
    k = int(summ.get("k") or len(ids) or 1)
    golds = r.get("gold_tables") or [gold_by_id.get(q, []) for q in ids]
    kw = _cfg_kw(cfg)
    return build_traj(r.get("turns") or [], r.get("per_question") or [], golds, k, int(summ.get("budget") or 16),
                      float(r.get("score") or 0.0), (r.get("rollout_id"), r.get("group_index")),
                      key=(r.get("rollout_id"), r.get("group_index"), r.get("sample_index")), **kw)


def from_sample(s, group, cfg=None) -> SC.Traj | None:
    """slime Sample produced by generate_sql + scored by rewards.reward_sql -> Traj (None if not trainable)."""
    info = (s.metadata or {}).get("sqlrl2")
    r = s.reward
    if info is None or not isinstance(r, dict) or getattr(s, "remove_sample", False) or not info.get("turns"):
        return None
    summ = info["summary"]
    return build_traj(info["turns"], r.get("per_question") or [], r.get("gold_tables"), int(summ["k"]),
                      int(summ["budget"]), float(r["score"]), group, zero=bool(r.get("gold_error")), key=s.index,
                      **_cfg_kw(cfg))


def _cfg_kw(cfg):
    if cfg is None:
        return {}
    return {"r_correct": cfg.r_correct, "r_wrong": cfg.r_wrong, "r_nosubmit": cfg.r_nosubmit, "phi_tools": cfg.phi_tools}
