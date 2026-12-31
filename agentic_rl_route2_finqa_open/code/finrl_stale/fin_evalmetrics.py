"""Behaviour metrics and statistics for FinQA-Open evaluation rows (fin_eval.py output). Exact definitions:

Per question q of a session (segment of q = turns after the previous submission up to q's own submission, or up
to the end if q was never submitted):
  correct / strict / ignore_sign   online judgement (fin_judge; main = training rule, rel 1%)
  submitted                        q has a submission
  phi_at_submit                    Phi_q just before q's submission (turn["phiq_before"][q]); None if not submitted
  full_info_at_submit              phi_at_submit == 1 (all required info of q obtained before answering)
  correct_without_info             correct and phi_at_submit < 1 (guess / prior knowledge / other route)
  first_search_hit                 the first search_filings of q's segment returned q's gold page (None: no search)
  hit_any                          some search of the episode returned q's gold page
  used_read / used_calc / used_lookup   the tool was called (successfully) in q's segment
Per episode: calls, L* (sum over questions), excess = calls - L*, tool counts, duplicate / invalid / tool-error
rates (per call), phi_final, unsubmitted (any question unanswered), truncated (length / context), budget exhausted,
text end, n_tokens.
Aggregate: means over episodes / questions; accuracy by evidence type (table / text / both) and by L* (per
question); selectivity read = P(used_read | text evidence) - P(used_read | table-only evidence), calc = P(used_calc |
>= 2 program steps) - P(used_calc | 1 step).
Statistics: paired_delta (session-level differences, company-cluster bootstrap, two-sided p), holm.
"""

from __future__ import annotations

import random

TOOLS = ("search_filings", "read_page", "table_schema", "lookup_table", "calculate", "submit_answer")
CHARGED = ("tool", "submit", "invalid", "duplicate", "unavailable")


def _segments(turns: list, k: int) -> dict:
    """q (0-based) -> list of turn indices of its segment."""
    seg, start = {}, 0
    for i, t in enumerate(turns):
        if t.get("action") == "submit" and t.get("question"):
            q = int(t["question"]) - 1
            if q not in seg:
                seg[q] = list(range(start, i + 1))
            start = i + 1
    for q in range(k):
        seg.setdefault(q, list(range(start, len(turns))))
    return seg


def question_rows(row: dict) -> list:
    qs = row.get("questions") or []
    pq = row.get("per_question") or []
    out = []
    if row.get("infra_fail"):
        for q in qs:
            out.append({"sid": row["sid"], "company": row.get("company"), "qid": q["qid"], "ev_type": q.get("ev_type"),
                        "lstar": q.get("lstar"), "clean": q.get("clean"), "correct": 0, "strict": 0, "ignore_sign": 0,
                        "submitted": False, "infra_fail": True})
        return out
    turns = row.get("turns") or []
    seg = _segments(turns, len(qs))
    hits_any = set()
    for t in turns:
        if t.get("tool") == "search_filings" and t.get("action") == "tool":
            hits_any.update(t.get("pages") or [])
    for i, q in enumerate(qs):
        p = pq[i] if i < len(pq) else {}
        phi_sub = None
        first_hit = None
        used = {"read_page": False, "calculate": False, "lookup_table": False}
        for j in seg[i]:
            t = turns[j]
            if t.get("action") == "submit" and t.get("question") == i + 1 and phi_sub is None:
                pb = t.get("phiq_before") or []
                phi_sub = pb[i] if i < len(pb) else None
            if t.get("tool") == "search_filings" and t.get("action") == "tool" and first_hit is None:
                first_hit = q["page_id"] in (t.get("pages") or [])
            if t.get("action") == "tool" and t.get("ok") and t.get("tool") in used:
                used[t["tool"]] = True
        out.append({"sid": row["sid"], "company": row.get("company"), "qid": q["qid"], "ev_type": q.get("ev_type"),
                    "lstar": q.get("lstar"), "n_steps": q.get("n_steps"), "clean": q.get("clean"),
                    "correct": int(p.get("correct", 0)), "strict": int(p.get("strict", 0)),
                    "ignore_sign": int(p.get("ignore_sign", 0)), "submitted": bool(p.get("submitted")),
                    "phi_at_submit": phi_sub, "full_info_at_submit": (phi_sub is not None and phi_sub >= 1 - 1e-9),
                    "correct_without_info": bool(p.get("correct")) and phi_sub is not None and phi_sub < 1 - 1e-9,
                    "first_search_hit": first_hit, "hit_any": q["page_id"] in hits_any,
                    "used_read": used["read_page"], "used_calc": used["calculate"], "used_lookup": used["lookup_table"],
                    "infra_fail": False})
    return out


def episode_behaviour(row: dict) -> dict | None:
    if row.get("infra_fail"):
        return None
    s = row.get("summary") or {}
    turns = row.get("turns") or []
    calls = s.get("n_calls", 0)
    lstar = sum(int(q.get("lstar") or 0) for q in row.get("questions") or []) or None
    tc = s.get("tool_counts") or {}
    return {"calls": calls, "lstar": lstar, "excess": (calls - lstar) if lstar else None,
            "tool_counts": {t: tc.get(t, 0) for t in TOOLS},
            "dup": s.get("n_duplicate", 0), "invalid": s.get("n_invalid", 0), "tool_err": s.get("n_tool_errors", 0),
            "phi_final": s.get("phi_final", 0.0), "unsubmitted": not s.get("submitted", False),
            "truncated": row.get("status") == "truncated" or s.get("end_reason") in ("truncated", "context"),
            "budget_exhausted": s.get("end_reason") == "budget", "text_end": s.get("end_reason") == "text",
            "n_tokens": row.get("n_tokens"), "n_turns": len(turns),
            "all_correct": all(int(p.get("correct", 0)) for p in row.get("per_question") or [{}])}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def aggregate(rows: list, extra_q: dict | None = None) -> dict:
    """extra_q: {qid: {"rounded": 0/1, ...}} from the rejudge to add more accuracy columns."""
    qrows = [qr for r in rows for qr in question_rows(r)]
    if extra_q:
        for qr in qrows:
            qr.update(extra_q.get(qr["qid"], {}))
    beh = [b for b in (episode_behaviour(r) for r in rows) if b is not None]
    calls_total = sum(b["calls"] for b in beh) or 1
    out = {
        "n_sessions": len(rows), "n_questions": len(qrows), "n_infra_fail_sessions": sum(1 for r in rows if r.get("infra_fail")),
        "acc_q": _mean([q["correct"] for q in qrows]), "acc_q_strict": _mean([q["strict"] for q in qrows]),
        "acc_q_ignore_sign": _mean([q["ignore_sign"] for q in qrows]),
        "acc_q_clean": _mean([q["correct"] for q in qrows if q.get("clean")]),
        "acc_session_all": _mean([float(b["all_correct"]) for b in beh] + [0.0] * sum(1 for r in rows if r.get("infra_fail"))),
        "submitted_q": _mean([float(q["submitted"]) for q in qrows]),
        "calls": _mean([b["calls"] for b in beh]), "lstar": _mean([b["lstar"] for b in beh]),
        "excess": _mean([b["excess"] for b in beh]),
        "calls_per_tool": {t: _mean([b["tool_counts"][t] for b in beh]) for t in TOOLS},
        "dup_rate": sum(b["dup"] for b in beh) / calls_total, "invalid_rate": sum(b["invalid"] for b in beh) / calls_total,
        "tool_error_rate": sum(b["tool_err"] for b in beh) / calls_total,
        "first_search_hit": _mean([float(q["first_search_hit"]) for q in qrows if q.get("first_search_hit") is not None]),
        "hit_any": _mean([float(q["hit_any"]) for q in qrows if not q["infra_fail"]]),
        "phi_final": _mean([b["phi_final"] for b in beh]),
        "full_info_at_submit": _mean([float(q["full_info_at_submit"]) for q in qrows if q.get("phi_at_submit") is not None]),
        "correct_without_info": _mean([float(q["correct_without_info"]) for q in qrows if q.get("phi_at_submit") is not None]),
        "unsubmitted_episodes": _mean([float(b["unsubmitted"]) for b in beh]),
        "truncated": _mean([float(b["truncated"]) for b in beh]),
        "budget_exhausted": _mean([float(b["budget_exhausted"]) for b in beh]),
        "text_end": _mean([float(b["text_end"]) for b in beh]),
        "tokens_mean": _mean([b["n_tokens"] for b in beh]), "tokens_p50": _pct([b["n_tokens"] for b in beh], 0.5),
        "tokens_p95": _pct([b["n_tokens"] for b in beh], 0.95),
    }
    if extra_q:
        for key in sorted({k for v in extra_q.values() for k in v}):
            out[f"acc_q_{key}"] = _mean([q.get(key) for q in qrows])
    by_ev = {}
    for q in qrows:
        by_ev.setdefault(q.get("ev_type") or "none", []).append(q["correct"])
    out["acc_by_evidence"] = {k: {"n": len(v), "acc": sum(v) / len(v)} for k, v in sorted(by_ev.items())}
    by_l = {}
    for q in qrows:
        by_l.setdefault(str(q.get("lstar")), []).append(q["correct"])
    out["acc_by_lstar"] = {k: {"n": len(v), "acc": sum(v) / len(v)} for k, v in sorted(by_l.items())}
    ok = [q for q in qrows if not q["infra_fail"]]
    rt = _mean([float(q["used_read"]) for q in ok if q.get("ev_type") in ("text", "both")])
    rb = _mean([float(q["used_read"]) for q in ok if q.get("ev_type") == "table"])
    c2 = _mean([float(q["used_calc"]) for q in ok if (q.get("n_steps") or 0) >= 2])
    c1 = _mean([float(q["used_calc"]) for q in ok if (q.get("n_steps") or 0) == 1])
    out["read_use_text_ev"], out["read_use_table_ev"] = rt, rb
    out["read_selectivity"] = (rt - rb) if rt is not None and rb is not None else None
    out["calc_use_multistep"], out["calc_use_onestep"] = c2, c1
    out["calc_selectivity"] = (c2 - c1) if c2 is not None and c1 is not None else None
    infos = [r for r in rows if not r.get("infra_fail") and r.get("summary")]
    if infos:
        from fin_rewards import v11_metrics

        out.update(v11_metrics(infos, ""))  # only when the rows were produced with a v1.1 switch on
    return out


# ----------------------------------------------------------------------------------------- statistics
def session_values(rows: list, metric: str, extra_q: dict | None = None) -> dict:
    """sid -> (company, value) with value = mean over the session's questions (accuracy metrics) or the episode
    value (calls, excess, phi_final, ...)."""
    out = {}
    for r in rows:
        if metric.startswith("acc"):
            key = {"acc": "correct", "acc_strict": "strict", "acc_rounded": "rounded"}.get(metric, "correct")
            qr = question_rows(r)
            if extra_q:
                for q in qr:
                    q.update(extra_q.get(q["qid"], {}))
            v = sum(q.get(key, 0) for q in qr) / max(1, len(qr))
        else:
            b = episode_behaviour(r)
            if b is None:
                continue
            v = b.get(metric)
        if v is not None:
            out[r["sid"]] = (r.get("company"), float(v))
    return out


def paired_delta(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """a, b: sid -> (company, value) (already averaged over seeds). delta = mean(a - b) over common sessions;
    95% interval and two-sided p by resampling COMPANIES with replacement."""
    ids = sorted(set(a) & set(b))
    if not ids:
        return {"n": 0}
    by_c: dict = {}
    for i in ids:
        by_c.setdefault(a[i][0], []).append(a[i][1] - b[i][1])
    d = sum(sum(v) for v in by_c.values()) / len(ids)
    rng = random.Random(seed)
    comps = list(by_c)
    boots = []
    for _ in range(n_boot):
        pick = [by_c[rng.choice(comps)] for _ in comps]
        m = sum(len(v) for v in pick)
        boots.append(sum(sum(v) for v in pick) / m)
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    # two-sided p: share of bootstrap means on the other side of 0 from the estimate, doubled (centred percentile)
    if d == 0:
        p = 1.0
    else:
        other = sum(1 for x in boots if (x <= 0 if d > 0 else x >= 0))
        p = min(1.0, 2 * (other + 1) / (n_boot + 1))
    return {"n": len(ids), "n_companies": len(comps), "delta": d, "ci95": [lo, hi], "p": p}


def average_seeds(per_seed: list) -> dict:
    """[sid -> (company, value)] for several seeds -> sid -> (company, mean value) over seeds having the sid."""
    out: dict = {}
    for d in per_seed:
        for sid, (c, v) in d.items():
            out.setdefault(sid, [c, []])[1].append(v)
    return {sid: (c, sum(vs) / len(vs)) for sid, (c, vs) in out.items() if len(vs) == len(per_seed)}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out
