"""Backend-agnostic per-turn environment step, shared by the slime generate hook and eval_sql.py.

Turn protocol (one "turn" = one assistant generation):
  * finish_reason == "length"            -> action "truncated", episode ends, not submitted
  * no <tool_call> in the message        -> action "text", episode ends, not submitted
                                            (optional fallback: last ```sql block counts as submission)
  * first call malformed / unknown tool  -> action "invalid_call", error returned as tool response
  * first call submit_sql(sql)           -> action "submit", episode ends (query executed for the record)
  * first call execute_sql(sql)          -> action "execute", result text returned as tool response
  * only the first tool call of a turn is processed; extra calls get an error tool response each
  * after turn max_turns the episode ends even without submission
  * when exactly one turn is left, the tool response carries a reminder to submit
"""

from __future__ import annotations

from dataclasses import dataclass

from prompting import extract_sql_block, parse_tool_calls, strip_im_end
from sql_env import ExecResult, SQLiteExecutor, format_result_for_model

EXTRA_CALL_MSG = "Error: only one tool call per turn is processed; this call was ignored."
LAST_TURN_NOTE = "\n\n[Note: this is your last turn. Call submit_sql with your final query now.]"


@dataclass
class EpisodeConfig:
    max_turns: int = 6
    allow_text_submit: bool = False


@dataclass
class StepOutput:
    record: dict
    tool_contents: list[str] | None  # None when the episode is over (nothing appended)
    done: bool
    submitted_sql: str | None


def _exec_fields(res: ExecResult) -> dict:
    return {
        "exec_ok": res.ok,
        "error": res.error,
        "error_type": res.error_type,
        "n_rows": res.n_rows,
        "result_truncated": res.truncated,
        "exec_s": round(res.elapsed_s, 4),
    }


async def step(
    env: SQLiteExecutor,
    db_path: str,
    text: str,
    finish_reason: str,
    turn: int,
    cfg: EpisodeConfig,
) -> StepOutput:
    rec = {"turn": turn, "action": None, "sql": None, "exec_ok": None, "error": None, "error_type": None,
           "n_rows": None, "result_truncated": None, "finish_reason": finish_reason, "n_tool_calls": 0}
    if finish_reason == "length":
        rec["action"] = "truncated"
        return StepOutput(rec, None, True, None)

    body = strip_im_end(text)
    calls = parse_tool_calls(body)
    rec["n_tool_calls"] = len(calls)
    if not calls:
        sql = extract_sql_block(body) if cfg.allow_text_submit else None
        if sql:
            rec.update(action="submit_text", sql=sql)
            rec.update(_exec_fields(await env.execute_async(db_path, sql)))
            return StepOutput(rec, None, True, sql)
        rec["action"] = "text"
        return StepOutput(rec, None, True, None)

    first, extras = calls[0], calls[1:]
    extra_msgs = [EXTRA_CALL_MSG] * len(extras)
    last_turn_reached = turn >= cfg.max_turns

    if first["error"] is not None:
        rec.update(action="invalid_call", error=first["error"], error_type="invalid_call")
        contents = [first["error"]] + extra_msgs
    elif first["name"] == "submit_sql":
        sql = first["arguments"]["sql"]
        rec.update(action="submit", sql=sql)
        rec.update(_exec_fields(await env.execute_async(db_path, sql)))
        return StepOutput(rec, None, True, sql)
    else:  # execute_sql
        sql = first["arguments"]["sql"]
        res = await env.execute_async(db_path, sql)
        rec.update(action="execute", sql=sql)
        rec.update(_exec_fields(res))
        contents = [format_result_for_model(res, env.cfg)] + extra_msgs

    if last_turn_reached:
        return StepOutput(rec, None, True, None)
    if turn == cfg.max_turns - 1:
        contents[0] = contents[0] + LAST_TURN_NOTE
    return StepOutput(rec, contents, False, None)


def summarize(turns: list[dict], submitted_sql: str | None) -> dict:
    tool_calls = [t for t in turns if t["action"] in ("execute", "submit", "invalid_call")]
    tool_errors = [t for t in tool_calls if t["action"] == "invalid_call" or t["exec_ok"] is False]
    return {
        "n_turns": len(turns),
        "submitted": submitted_sql is not None,
        "n_tool_calls": len(tool_calls),
        "n_tool_errors": len(tool_errors),
        "final_action": turns[-1]["action"] if turns else None,
    }
