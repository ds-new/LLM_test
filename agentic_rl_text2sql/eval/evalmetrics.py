"""Per-trajectory records and summary metrics for the post-hoc Text-to-SQL evaluation (arl_eval).

Pure Python (no slime / torch import) so that compare.py and the unit tests can use it anywhere.

A *record* is one evaluated trajectory (one line of <model>/<set>/trajectories.jsonl), built by
make_record() from the training-path objects (slime Sample metadata["sqlrl"] + reward dict).
summarize() turns a list of records into the summary json (full set and gold-non-empty subset).
"""

from __future__ import annotations

import math
import re
from collections import Counter

FROM_RE = re.compile(r"\bfrom\b", re.IGNORECASE)
QUERY_ACTIONS = ("execute", "submit", "submit_text")
TOOL_ACTIONS = ("execute", "submit", "invalid_call")  # = episode.summarize's definition of a tool call


def is_constant_sql(sql) -> bool:
    """D8 diagnostic: a submitted query without FROM (e.g. SELECT 1, SELECT 'x')."""
    return sql is not None and not FROM_RE.search(str(sql))


def make_record(row: dict, info: dict, reward: dict, *, response_length: int, gen_tokens: int,
                total_tokens: int, wall_s: float, correct_strict=None, response_text=None) -> dict:
    """row: the dataset line; info: sample.metadata['sqlrl']; reward: rewards.reward_sql(...) dict."""
    md = row.get("metadata") or {}
    turns = info.get("turns") or []
    slim_turns = []
    for t in turns:
        slim_turns.append({k: t.get(k) for k in (
            "turn", "action", "sql", "exec_ok", "error_type", "error", "n_rows", "result_truncated",
            "finish_reason", "n_tool_calls", "n_gen_tokens", "n_obs_tokens")})
        if slim_turns[-1]["error"] and len(slim_turns[-1]["error"]) > 300:
            slim_turns[-1]["error"] = slim_turns[-1]["error"][:300] + "..."
    actions = [t.get("action") for t in turns]
    sub_sql = info.get("submitted_sql")
    summ = info.get("summary") or {}
    prompt_len = int(info.get("prompt_len") or 0)
    rec = {
        "id": row.get("id", md.get("id")),
        "db_id": md.get("db_id"),
        "gold_empty": bool(md.get("gold_is_empty", False)),
        "gold_sql": md.get("gold_sql") or row.get("label"),
        "status": info.get("status"),
        "n_turns": len(turns),
        "actions": actions,
        "turns": slim_turns,
        "submitted": int(sub_sql is not None),
        "submitted_sql": sub_sql,
        "correct": int(reward.get("correct", 0)),
        "correct_strict": None if correct_strict is None else int(bool(correct_strict)),
        "phi": [round(float(x), 6) for x in (reward.get("phi") or [])],
        "phi_final": float(reward.get("phi_final", 0.0) or 0.0),
        "n_exec": sum(1 for a in actions if a == "execute"),
        "n_queries": sum(1 for a in actions if a in QUERY_ACTIONS),
        "n_tool_calls": int(summ.get("n_tool_calls", sum(1 for a in actions if a in TOOL_ACTIONS))),
        "n_tool_errors": int(summ.get("n_tool_errors", 0)),
        "n_invalid_calls": sum(1 for a in actions if a == "invalid_call"),
        "n_multi_call_turns": sum(1 for t in turns if (t.get("n_tool_calls") or 0) > 1),
        "n_timeouts": sum(1 for t in turns if t.get("error_type") == "timeout"),
        "constant_submit": int(is_constant_sql(sub_sql)),
        "final_action": actions[-1] if actions else None,
        "prompt_tokens": prompt_len,
        "response_tokens": int(response_length),
        "gen_tokens": int(gen_tokens),
        "obs_tokens": int(response_length) - int(gen_tokens),
        "total_tokens": int(total_tokens),
        "gold_error": reward.get("gold_error"),
        "wall_s": round(float(wall_s), 3),
    }
    if response_text is not None:
        rec["response_text"] = response_text
    return rec


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def _r(x, nd=4):
    return None if x is None else round(x, nd)


def summarize_subset(recs: list[dict]) -> dict:
    """Denominator = all items except those whose gold SQL fails even in the serial re-judging
    (rescore_gold_error; expected 0). Online metrics (exec_acc*, training-identical) count an online
    gold_error (load-induced timeout of the gold query) as wrong, exactly like slime's eval does."""
    recs = [r for r in recs if not r.get("rescore_gold_error")]
    n = len(recs)
    if n == 0:
        return {"n": 0}
    sub = [r for r in recs if r["submitted"]]
    n_sub = len(sub)
    calls = sum(r["n_tool_calls"] for r in recs)
    turns = sum(r["n_turns"] for r in recs)
    strict_avail = all(r.get("correct_strict") is not None for r in recs)
    resc_avail = all(r.get("correct_rescored") is not None for r in recs)
    resc_strict_avail = resc_avail and all(r.get("correct_strict_rescored") is not None for r in recs)
    hist = Counter(r["n_turns"] for r in recs)
    fin = Counter(str(r["final_action"]) for r in recs)
    out = {
        "n": n,
        "exec_acc": _r(_mean(r["correct"] for r in recs)),
        "exec_acc_strict": _r(_mean(r["correct_strict"] for r in recs)) if strict_avail else None,
        "canonical_strict_disagree": (sum(1 for r in recs if r["correct"] != r["correct_strict"])
                                      if strict_avail else None),
        "n_correct": sum(r["correct"] for r in recs),
        "exec_acc_rescored": _r(_mean(r["correct_rescored"] for r in recs)) if resc_avail else None,
        "exec_acc_strict_rescored": (_r(_mean(r["correct_strict_rescored"] for r in recs))
                                     if resc_strict_avail else None),
        "online_vs_rescored_changed": (sum(1 for r in recs if r["correct"] != r["correct_rescored"])
                                       if resc_avail else None),
        "gold_errors_online": sum(1 for r in recs if r.get("gold_error")),
        "rescore_pred_timeouts": sum(1 for r in recs if r.get("rescore_pred_timeout")),
        "submit_rate": _r(n_sub / n),
        "unsubmitted_rate": _r(1 - n_sub / n),
        "acc_given_submitted": _r(sum(r["correct"] for r in sub) / n_sub) if n_sub else None,
        "acc_given_submitted_rescored": (_r(sum(r["correct_rescored"] for r in sub) / n_sub)
                                         if n_sub and resc_avail else None),
        "avg_turns": _r(turns / n),
        "turn_hist": {str(k): hist[k] for k in sorted(hist)},
        "avg_exec": _r(_mean(r["n_exec"] for r in recs)),
        "avg_queries": _r(_mean(r["n_queries"] for r in recs)),
        "avg_tool_calls": _r(calls / n),
        "tool_error_rate": _r(sum(r["n_tool_errors"] for r in recs) / calls) if calls else 0.0,
        "episodes_with_tool_error": _r(_mean(int(r["n_tool_errors"] > 0) for r in recs)),
        "format_error_rate_per_turn": _r(sum(r["n_invalid_calls"] for r in recs) / turns) if turns else 0.0,
        "episodes_with_format_error": _r(_mean(int(r["n_invalid_calls"] > 0) for r in recs)),
        "multi_call_turn_rate": _r(sum(r["n_multi_call_turns"] for r in recs) / turns) if turns else 0.0,
        "constant_submit_rate": _r(_mean(r["constant_submit"] for r in recs)),
        "constant_submit_of_submitted": _r(sum(r["constant_submit"] for r in sub) / n_sub) if n_sub else None,
        "constant_submit_correct": sum(1 for r in recs if r["constant_submit"] and r["correct"]),
        "truncated_rate": _r(_mean(int(r["status"] == "truncated") for r in recs)),
        "aborted": sum(1 for r in recs if r["status"] == "aborted"),
        "timeouts": sum(r["n_timeouts"] for r in recs),
        "final_action": dict(sorted(fin.items())),
        "mean_phi_final": _r(_mean(r["phi_final"] for r in recs)),
        "avg_prompt_tokens": _r(_mean(r["prompt_tokens"] for r in recs), 1),
        "avg_gen_tokens": _r(_mean(r["gen_tokens"] for r in recs), 1),
        "avg_obs_tokens": _r(_mean(r["obs_tokens"] for r in recs), 1),
        "avg_total_tokens": _r(_mean(r["total_tokens"] for r in recs), 1),
        "max_total_tokens": max(r["total_tokens"] for r in recs),
        "avg_wall_s": _r(_mean(r["wall_s"] for r in recs), 3),
    }
    return out


def summarize(recs: list[dict], meta: dict | None = None) -> dict:
    """Summary json: 'all' (every item of the file) and 'nonempty' (gold result non-empty)."""
    out = dict(meta or {})
    out["gold_errors"] = sum(1 for r in recs if r.get("gold_error"))  # online (load-dependent)
    out["gold_errors_rescored"] = sum(1 for r in recs if r.get("rescore_gold_error"))
    out["all"] = summarize_subset(recs)
    out["nonempty"] = summarize_subset([r for r in recs if not r.get("gold_empty")])
    return out


def binom_se(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / n) if n else float("nan")
