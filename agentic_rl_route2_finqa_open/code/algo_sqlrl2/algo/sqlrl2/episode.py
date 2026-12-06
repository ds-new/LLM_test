"""v2 episode: hidden schema, 6 tools, call budget, per-call cost bookkeeping, duplicate detection.

Shared by the slime generate hook (generate_sql.py) and the evaluator (eval_sql.py).

Turn protocol (one turn = one assistant generation = at most one executed tool call)
  * finish_reason == "length"           -> action "truncated"; episode ends
  * no <tool_call> in the message       -> action "text"; episode ends (unanswered questions stay unanswered)
  * malformed JSON / unknown tool / bad arguments -> action "invalid"; error text returned; costs
                                           costs["invalid"]; counts against the budget
  * a call identical (canonical_key) to an earlier call -> action "duplicate"; a short notice is returned
    instead of the result (no new information) and the tool's cost is charged again
  * ablated tool in "unavailable" style -> action "unavailable"; error returned; tool cost charged
  * submit_sql                          -> the query is executed for the record; single question: episode
                                           ends; session: answer stored, episode ends when all are answered
                                           (re-answering a question -> action "invalid")
  * only the first call of a message is processed; extra calls get an error notice (not charged)
  * every tool response ends with "[tool calls used: k/B]"; when one call is left it also carries a
    reminder to submit; after the B-th call the episode ends
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field

import sql_tools as T
from prompting import build_messages, build_user_message, extract_sql_block, parse_tool_calls, strip_im_end, system_prompt
from sql_env import SQLiteExecutor
from sqlrl_config import SQLRL2Config, resolve_db_path

EXTRA_CALL_MSG = "Error: only one tool call per turn is processed; this call was ignored."
DUP_MSG = "Duplicate call: identical to your call in turn {t}; the result has not changed."
UNAVAILABLE_MSG = "Error: the tool {name!r} is unavailable in this episode."
LAST_CALL_NOTE = "\n[Note: you have one tool call left. Call submit_sql now.]"
LAST_CALL_NOTE_SESSION = "\n[Note: you have one tool call left. Use it to submit an answer.]"


# ------------------------------------------------------------------------------------------- task
@dataclass
class Task:
    db_path: str
    db_id: str | None
    questions: list[str]
    golds: list[str]
    ids: list
    evidence: list
    descriptions: dict | None = None  # BIRD: {table: {column: description}} for describe_table
    schema: str | None = None  # reference mode only

    @property
    def k(self) -> int:
        return len(self.questions)


def _load_descriptions(md: dict):
    d = md.get("column_descriptions")
    if d:
        return d
    p = md.get("column_descriptions_path")  # BIRD adapter point: json {table: {col: desc}} written by data prep
    if p:
        with open(p) as f:
            return json.load(f)
    return None


def task_from_sample(metadata: dict, label=None, prompt=None, db_root: str | None = None) -> Task:
    """Accepted metadata (data agent's cleaned Spider records = v1 format, plus v2 extensions):
      single : question, gold_sql (or label), db_id / db_path, [evidence]         (BIRD: evidence)
      session: questions = [{id, question, gold_sql, [evidence]}, ...], db_id / db_path  (sessions.py)
      optional: column_descriptions | column_descriptions_path (BIRD), schema_ddl (reference mode)."""
    md = metadata or {}
    db_path = resolve_db_path(md, db_root)
    if md.get("questions"):
        qs = md["questions"]
        questions = [q["question"] for q in qs]
        golds = [q["gold_sql"] for q in qs]
        ids = [q.get("id") for q in qs]
        evidence = [q.get("evidence") or None for q in qs]
    else:
        q = md.get("question") or (prompt if isinstance(prompt, str) else None)
        if q is None:
            raise ValueError("sample needs metadata.question / metadata.questions or a string prompt")
        g = md.get("gold_sql") or label
        if isinstance(g, dict):
            g = g.get("sql") or g.get("query")
        questions, golds, ids, evidence = [q], [g], [md.get("id")], [md.get("evidence") or None]
    if any(not g for g in golds):
        raise ValueError("every question needs a gold SQL (metadata.gold_sql or label)")
    return Task(db_path, md.get("db_id"), questions, golds, ids, evidence, _load_descriptions(md), md.get("schema_ddl"))


# ------------------------------------------------------------------------------------------- episode
@dataclass
class StepOutput:
    record: dict
    tool_contents: list[str] | None  # None when the episode is over
    done: bool


@dataclass
class Episode:
    task: Task
    cfg: SQLRL2Config
    env: SQLiteExecutor
    calls_used: int = 0
    cost: float = 0.0
    turns: list = field(default_factory=list)
    answers: dict = field(default_factory=dict)  # question (1-based) -> {"sql", "turn"}
    seen: dict = field(default_factory=dict)  # canonical key -> turn
    done: bool = False
    end_reason: str | None = None

    def __post_init__(self):
        self.k = self.task.k
        self.budget = self.cfg.budget_for(self.k)
        self.costs = self.cfg.costs()
        self.offered = self.cfg.tool_names()
        self.disabled = self.cfg.disabled()
        self.L = self.cfg.limits()

    # ------------------------------------------------------------------ prompt
    def tool_specs(self) -> list[dict]:
        return T.tool_specs(self.offered, session_k=self.k, limits=self.L)

    def messages(self) -> list[dict]:
        sysp = system_prompt(self.cfg.mode, self.cfg.prompt_variant, self.budget, self.k)
        schema = None
        if self.cfg.mode == "reference":
            schema = self.task.schema or self.env.get_schema(self.task.db_path)
        user = build_user_message(self.task.questions, self.task.db_id if self.cfg.show_db_id else None,
                                  self.task.evidence, schema)
        return build_messages(sysp, user)

    # ------------------------------------------------------------------ step
    def _new_record(self, turn: int, finish: str) -> dict:
        return {"turn": turn, "action": None, "tool": None, "args": None, "ok": None, "error_type": None,
                "error": None, "duplicate_of": None, "result_chars": 0, "result_truncated": False, "tables": [],
                "cost": 0.0, "cum_cost": round(self.cost, 6), "calls_used": self.calls_used,
                "finish_reason": finish, "n_tool_calls": 0, "question": None}

    def _charge(self, rec: dict, key: str):
        c = self.costs.get(key, 0.0)
        self.calls_used += 1
        self.cost += c
        rec.update(cost=c, cum_cost=round(self.cost, 6), calls_used=self.calls_used)

    async def _run(self, fn, *a):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.env._pool, fn, *a)

    async def _execute_tool(self, name: str, args: dict) -> T.ToolResult:
        db = self.task.db_path
        if name in ("list_tables", "describe_table", "sample_rows", "search_values"):
            cat = await self._run(T.get_catalog, db)
            if name == "list_tables":
                return T.tool_list_tables(cat, self.L)
            if name == "describe_table":
                return T.tool_describe_table(cat, args["table"], self.L, self.task.descriptions)
            if name == "sample_rows":
                return await self._run(T.tool_sample_rows, self.env, db, cat, args, self.L)
            return await self._run(T.tool_search_values, db, cat, args, self.L)
        res = await self.env.execute_async(db, args["sql"])
        text = T.format_exec(res, self.L) if name == "execute_sql" else ""
        return T.ToolResult(text, res.ok, res.error_type, tuple(sorted(res.tables_read)), res.truncated, exec=res)

    async def step(self, text: str, finish: str, turn: int) -> StepOutput:
        assert not self.done, "episode already finished"
        rec = self._new_record(turn, finish)
        self.turns.append(rec)
        if finish == "length":
            rec["action"] = "truncated"
            return self._finish(rec, "truncated")
        body = strip_im_end(text)
        calls = parse_tool_calls(body)
        rec["n_tool_calls"] = len(calls)
        if not calls:
            rec["action"] = "text"
            # optional text fallback kept from v1 for diagnosis only (off): never used for scoring here
            rec["text_sql_block"] = extract_sql_block(body) is not None
            return self._finish(rec, "text")

        first, extras = calls[0], calls[1:]
        name, args = first["name"], first["arguments"]
        rec["tool"] = name
        content = None
        err = first["error"]
        if err is None and name not in self.offered and not (name in self.disabled and self.cfg.ablation_style == "unavailable"):
            err = f"Error: unknown tool {name!r}"
        clean = None
        if err is None:
            clean, err = T.validate_args(name, args, self.L, self.k)
        rec["args"] = T.log_args(name, clean if clean is not None else (args if isinstance(args, dict) else None))
        if err is not None:
            rec.update(action="invalid", ok=False, error_type="invalid_call", error=err)
            self._charge(rec, "invalid")
            content = err
        elif name in self.disabled:  # ablation, "unavailable" style
            content = UNAVAILABLE_MSG.format(name=name)
            rec.update(action="unavailable", ok=False, error_type="unavailable", error=content)
            self._charge(rec, name)
        else:
            key = T.canonical_key(name, clean)
            q = clean.get("question", 1) if name == "submit_sql" else None
            rec["question"] = q
            if name == "submit_sql" and q in self.answers:
                content = f"Error: question {q} has already been answered."
                rec.update(action="invalid", ok=False, error_type="already_answered", error=content)
                self._charge(rec, "invalid")
            elif name != "submit_sql" and key in self.seen:
                content = DUP_MSG.format(t=self.seen[key])
                rec.update(action="duplicate", ok=True, duplicate_of=self.seen[key])
                self._charge(rec, name)
            else:
                self.seen.setdefault(key, turn)
                res = await self._execute_tool(name, clean)
                rec.update(action="submit" if name == "submit_sql" else "tool", ok=res.ok, error_type=res.error_type,
                           tables=list(res.tables), result_truncated=bool(res.truncated))
                if not res.ok:
                    rec["error"] = (res.text or "")[:300]
                if res.exec is not None:
                    rec.update(exec_ok=res.exec.ok, n_rows=res.exec.n_rows, exec_s=round(res.exec.elapsed_s, 4))
                if res.extra:
                    rec["extra"] = res.extra
                self._charge(rec, name)
                if name == "submit_sql":
                    self.answers[q] = {"sql": clean["sql"], "turn": turn}
                    if len(self.answers) >= self.k:
                        rec["result_chars"] = 0
                        return self._finish(rec, "submitted")
                    left = [i for i in range(1, self.k + 1) if i not in self.answers]
                    content = f"Answer to question {q} recorded. Unanswered questions: {', '.join(map(str, left))}."
                else:
                    content = res.text
        rec["result_chars"] = len(content)
        if self.calls_used >= self.budget:
            return self._finish(rec, "budget")
        if self.calls_used == self.budget - 1:
            content += LAST_CALL_NOTE if self.k == 1 else LAST_CALL_NOTE_SESSION
        content += f"\n[tool calls used: {self.calls_used}/{self.budget}]"
        return StepOutput(rec, [content] + [EXTRA_CALL_MSG] * len(extras), False)

    def _finish(self, rec: dict, reason: str) -> StepOutput:
        self.done = True
        self.end_reason = reason
        return StepOutput(rec, None, True)

    def stop(self, reason: str):
        """Ended from outside (context overflow, abort)."""
        self.done = True
        self.end_reason = reason

    # ------------------------------------------------------------------ summary
    def submitted_sqls(self) -> list[str | None]:
        return [self.answers.get(i, {}).get("sql") for i in range(1, self.k + 1)]

    def summary(self) -> dict:
        calls = [t for t in self.turns if t["action"] in ("tool", "submit", "invalid", "duplicate", "unavailable")]
        counts = {}
        for t in calls:
            if t["action"] in ("tool", "submit", "duplicate", "unavailable"):
                counts[t["tool"]] = counts.get(t["tool"], 0) + 1
        first_submit = next((i for i, t in enumerate(self.turns) if t["action"] == "submit"), None)
        explored_before = first_submit is not None and any(
            t["action"] == "tool" and t["tool"] != "submit_sql" for t in self.turns[:first_submit])
        return {
            "k": self.k,
            "budget": self.budget,
            "n_turns": len(self.turns),
            "n_calls": self.calls_used,
            "n_answered": len(self.answers),
            "submitted": len(self.answers) >= self.k,
            "cost_total": round(self.cost, 6),
            "n_duplicate": sum(t["action"] == "duplicate" for t in self.turns),
            "n_invalid": sum(t["action"] == "invalid" for t in self.turns),
            "n_tool_errors": sum(t["action"] == "tool" and t["ok"] is False for t in self.turns),
            "n_meta_denied": sum(t.get("error_type") == "meta_denied" for t in self.turns),
            "tool_counts": counts,
            "end_reason": self.end_reason,
            "final_action": self.turns[-1]["action"] if self.turns else None,
            "blind_submit": first_submit is not None and not explored_before,
            "budget_use": self.calls_used / self.budget,
        }


def episode_info(ep: Episode, prompt_len: int, status: str) -> dict:
    return {
        "db_path": ep.task.db_path,
        "db_id": ep.task.db_id,
        "ids": ep.task.ids,
        "golds": ep.task.golds,
        "prompt_len": prompt_len,
        "mode": ep.cfg.mode,
        "disabled_tools": sorted(ep.disabled),
        "turns": ep.turns,
        "submitted_sqls": ep.submitted_sqls(),
        "summary": ep.summary(),
        "status": status,
    }
