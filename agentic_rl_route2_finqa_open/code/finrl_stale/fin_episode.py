"""FinQA-Open episode: K questions about one company, 6 tools, call budget, per-call cost, duplicate detection,
per-turn potential Phi and state features for credit assignment. Shared by the slime generate hook
(fin_generate), demonstrations (fin_demos), offline policies (fin_policies) and evaluation.

Turn protocol (same as v2 sqlrl2/episode.py):
  finish_reason "length" -> "truncated", episode ends;  no <tool_call> -> "text", episode ends;
  malformed / unknown tool / bad arguments -> "invalid" (charged costs["invalid"], counts against the budget);
  same canonical call as an earlier turn -> "duplicate" (short notice, cost charged, nothing revealed);
  submit_answer -> answer judged immediately (gold is in the task), stored; all answered -> episode ends;
  only the first call of a message is executed (extra calls get a notice, not charged);
  every tool response ends with "[tool calls used: k/B]"; after the B-th call the episode ends.

v1.1 switches (FinConfig; all off by default = the protocol above, byte for byte; DESIGN section 13):
  recover_nontool = N > 0: a "truncated" or "text" turn does not end the episode while fewer than N such turns came
      in a row: the model gets a short tool-role notice (TRUNC_MSG / NOCALL_MSG), the turn is charged
      costs["invalid"] and counts against the budget; record["recovered"] = True (action stays truncated / text).
      The (N+1)-th consecutive tool-less turn ends the episode as before (record["recovered"] = False).
  overlong_scale = s > 0: a turn that generated n_gen > overlong_start tokens is charged an extra
      s * costs["invalid"] * min(1, (n_gen - start) / (end - start)), end = overlong_end or max_tokens_per_turn;
      record["cost_overlong"]; part of record["cost"] (so of the score and of every per-step reward); not a call.
  submit_strict = 1: submit_answer whose answer is not one number (sign, decimals, thousands commas, %, $,
      parentheses for negatives) or yes / no -> "invalid" (error_type answer_format, STRICT_FORMAT_MSG), charged
      costs["invalid"], counts against the budget, NOT a submission: the question stays open (a later well-formed
      submission is its first one). yes / no is accepted for every question (does not reveal the answer type).
  r_wrong (reward of a wrong submission, default 0.0) is a plain reward constant (fin_rewards / fin_credit).

Per-turn record fields used by credit assignment (DESIGN section 7; work/algo stepcredit):
  turn, action, tool, ok, cost, cum_cost, question (submit), correct (submit), phi_before, phi_after (mean over
  questions with N_q != {}), phiq_before / phiq_after (per question, empty N_q -> 0), new_items {q: [ids]},
  state {...features of s_t, before the action}, span (added by fin_generate).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import fin_tools as T
from fin_corpus import Corpus
from fin_judge import STRICT_FORMAT_MSG, judge_all, strict_format_ok
from fin_potential import Tracker
from fin_prompting import build_messages, build_user_message, parse_tool_calls, strip_im_end, system_prompt

EXTRA_CALL_MSG = "Error: only one tool call per turn is processed; this call was ignored."
DUP_MSG = "Duplicate call: identical to your call in turn {t}; the result has not changed."
UNAVAILABLE_MSG = "Error: the tool {name!r} is unavailable in this episode."
LAST_CALL_NOTE = "\n[Note: you have one tool call left. Submit your answer now.]"
CHARGED = ("tool", "submit", "invalid", "duplicate", "unavailable")
TRUNC_MSG = ("Error: your last message was cut off before it finished and contained no complete tool call. "
             "Reply with exactly one short tool call.")
NOCALL_MSG = ("Error: your last message contained no tool call. Reply with exactly one short tool call "
              "(answer with submit_answer).")


@dataclass
class Task:
    sid: str
    split: str
    company: str
    questions: list  # question records (fin_data.build_question, plus optional "lstar")

    @property
    def k(self) -> int:
        return len(self.questions)


def task_from_metadata(md: dict) -> Task:
    f = md.get("finrl") or md
    return Task(str(f["sid"]), f["split"], f["company"], list(f["questions"]))


@dataclass
class StepOutput:
    record: dict
    tool_contents: list | None
    done: bool


@dataclass
class Episode:
    task: Task
    cfg: object  # FinConfig
    corpus: Corpus
    calls_used: int = 0
    cost: float = 0.0
    turns: list = field(default_factory=list)
    answers: dict = field(default_factory=dict)  # q (1-based) -> {"answer", "turn", "correct", "strict", "ignore_sign"}
    seen: dict = field(default_factory=dict)
    done: bool = False
    end_reason: str | None = None

    def __post_init__(self):
        self.k = self.task.k
        self.budget = self.cfg.budget_for(self.k)
        self.costs = self.cfg.costs()
        self.offered = self.cfg.tool_names()
        self.disabled = self.cfg.disabled()
        self.L = self.cfg.limits()
        self.acc = T.PageAccess(self.corpus, self.task.company, self.task.split)
        self.tracker = Tracker(self.task.questions)
        self.tool_counts: dict = {}
        self.pages_opened: set = set()  # pages read / schema'd / looked up
        self.pages_hit: set = set()  # pages returned by search
        self.n_dup = self.n_invalid = self.n_err = 0
        self.consec_search = 0
        self.last_action = None
        self.nontool_streak = 0  # v1.1 recover_nontool
        self.n_recovered = 0

    # ------------------------------------------------------------------ prompt
    def tool_specs(self) -> list:
        return T.tool_specs(self.offered, self.k, self.L)

    def messages(self) -> list:
        sysp = system_prompt(self.cfg.prompt_variant, self.budget, self.k)
        qs = [q["question"] for q in self.task.questions]
        ys = [q["year"] for q in self.task.questions] if self.cfg.show_year else None
        return build_messages(sysp, build_user_message(self.task.company, qs, ys))

    # ------------------------------------------------------------------ state features (s_t, before the action)
    def state_features(self, turn: int) -> dict:
        qs = self.task.questions
        un = [i for i in range(self.k) if (i + 1) not in self.answers]
        fr = self.tracker.per_question()

        def mean(xs):
            xs = [x for x in xs if x is not None]
            return sum(xs) / len(xs) if xs else 0.0

        gold_open = [float(qs[i]["page_id"] in self.pages_opened) for i in un]
        gold_hit = [float(qs[i]["page_id"] in self.pages_hit) for i in un]
        gold_pages = {q["page_id"] for q in qs}
        return {
            "t": turn, "calls_used": self.calls_used, "budget": self.budget,
            "budget_left": self.budget - self.calls_used, "k": self.k, "answered": len(self.answers),
            "correct_before": sum(int(a["correct"]) for a in self.answers.values()),
            "phi": self.tracker.phi(), "phi_unanswered": mean([fr[i] for i in un]),
            "gold_page_opened_unanswered": mean(gold_open), "gold_page_hit_unanswered": mean(gold_hit),
            "nongold_pages_opened": len(self.pages_opened - gold_pages),
            "n_dup": self.n_dup, "n_invalid": self.n_invalid, "n_err": self.n_err, "cum_cost": self.cost,
            "last_action": self.last_action, "consec_search": self.consec_search,
            "tool_counts": dict(self.tool_counts),
            "lstar_unanswered": mean([qs[i].get("lstar") for i in un]),
            "steps_unanswered": mean([qs[i].get("n_steps") for i in un]),
            "ev_table_unanswered": mean([float(qs[i].get("ev_type") in ("table", "both")) for i in un]),
            "ev_text_unanswered": mean([float(qs[i].get("ev_type") in ("text", "both")) for i in un]),
        }

    # ------------------------------------------------------------------ step
    def _new_record(self, turn: int, finish: str) -> dict:
        return {"turn": turn, "action": None, "tool": None, "args": None, "ok": None, "error_type": None,
                "error": None, "duplicate_of": None, "result_chars": 0, "cost": 0.0, "cum_cost": round(self.cost, 6),
                "calls_used": self.calls_used, "finish_reason": finish, "n_tool_calls": 0, "question": None,
                "correct": None, "pages": [], "new_items": {}, "phi_before": self.tracker.phi(),
                "phi_after": None, "phiq_before": self._phiq(), "phiq_after": None,
                "state": self.state_features(turn)}

    def _phiq(self) -> list:
        """Per-question Phi_q (questions with an empty N_q stay 0)."""
        return [f if f is not None else 0.0 for f in self.tracker.per_question()]

    def _close(self, rec: dict):
        rec["phi_after"] = self.tracker.phi()
        rec["phiq_after"] = self._phiq()

    def _charge(self, rec: dict, key: str):
        c = self.costs.get(key, 0.0)
        self.calls_used += 1
        self.cost += c
        rec.update(cost=c, cum_cost=round(self.cost, 6), calls_used=self.calls_used)

    def _finish(self, rec: dict, reason: str) -> StepOutput:
        self._close(rec)
        self.done = True
        self.end_reason = reason
        return StepOutput(rec, None, True)

    async def step(self, text: str, finish: str, turn: int, n_gen: int | None = None) -> StepOutput:
        return self.step_sync(text, finish, turn, n_gen)

    def overlong_cost(self, n_gen: int | None) -> float:
        s = float(getattr(self.cfg, "overlong_scale", 0.0) or 0.0)
        if s <= 0 or n_gen is None:
            return 0.0
        start = int(self.cfg.overlong_start)
        end = int(getattr(self.cfg, "overlong_end", 0) or 0) or int(self.cfg.max_tokens_per_turn)
        if n_gen <= start:
            return 0.0
        return s * self.costs["invalid"] * min(1.0, (n_gen - start) / max(1, end - start))

    def step_sync(self, text: str, finish: str, turn: int, n_gen: int | None = None) -> StepOutput:
        """One assistant turn. n_gen = number of generated tokens of the turn (only used by the overlong cost)."""
        so = self._step(text, finish, turn)
        ov = self.overlong_cost(n_gen)
        if ov > 0:
            rec = so.record
            rec["cost_overlong"] = ov
            rec["cost"] = rec["cost"] + ov
            self.cost += ov
            rec["cum_cost"] = round(self.cost, 6)
        return so

    def _nontool(self, rec: dict, kind: str) -> StepOutput:
        n = int(getattr(self.cfg, "recover_nontool", 0) or 0)
        if n <= 0:
            return self._finish(rec, kind)
        if self.nontool_streak >= n:
            rec["recovered"] = False
            return self._finish(rec, kind)
        self.nontool_streak += 1
        self.n_recovered += 1
        rec["recovered"] = True
        self._charge(rec, "invalid")
        self.last_action = "invalid"
        self._close(rec)
        content = TRUNC_MSG if kind == "truncated" else NOCALL_MSG
        rec["result_chars"] = len(content)
        if self.calls_used >= self.budget:
            return self._finish(rec, "budget")
        if self.calls_used == self.budget - 1:
            content += LAST_CALL_NOTE
        content += f"\n[tool calls used: {self.calls_used}/{self.budget}]"
        return StepOutput(rec, [content], False)

    def _step(self, text: str, finish: str, turn: int) -> StepOutput:
        assert not self.done, "episode already finished"
        rec = self._new_record(turn, finish)
        self.turns.append(rec)
        if finish == "length":
            rec["action"] = "truncated"
            return self._nontool(rec, "truncated")
        calls = parse_tool_calls(strip_im_end(text))
        rec["n_tool_calls"] = len(calls)
        if not calls:
            rec["action"] = "text"
            return self._nontool(rec, "text")
        self.nontool_streak = 0
        first, extras = calls[0], calls[1:]
        name, args = first["name"], first["arguments"]
        rec["tool"] = name
        err = first["error"]
        if err is None and name not in self.offered and not (name in self.disabled and self.cfg.ablation_style == "unavailable"):
            err = f"Error: unknown tool {name!r}"
        clean = None
        if err is None:
            clean, err = T.validate_args(name, args, self.k, self.L)
        rec["args"] = clean if clean is not None else (args if isinstance(args, dict) else None)
        if err is not None:
            rec.update(action="invalid", ok=False, error_type="invalid_call", error=err)
            self._charge(rec, "invalid")
            self.n_invalid += 1
            content = err
        elif name in self.disabled:
            content = UNAVAILABLE_MSG.format(name=name)
            rec.update(action="unavailable", ok=False, error_type="unavailable", error=content)
            self._charge(rec, name)
        elif name == "submit_answer" and getattr(self.cfg, "submit_strict", 0) and \
                not strict_format_ok(clean["answer"]) and clean["question"] not in self.answers:
            content = STRICT_FORMAT_MSG
            rec["question"] = clean["question"]
            rec.update(action="invalid", ok=False, error_type="answer_format", error=content)
            self._charge(rec, "invalid")
            self.n_invalid += 1
        elif name == "submit_answer":
            q = clean["question"]
            rec["question"] = q
            if q in self.answers:
                content = f"Error: question {q} has already been answered."
                rec.update(action="invalid", ok=False, error_type="already_answered", error=content)
                self._charge(rec, "invalid")
                self.n_invalid += 1
            else:
                gq = self.task.questions[q - 1]
                j = judge_all(clean["answer"], gq["exe_ans"], gq.get("pct_intent", False))
                if self.cfg.judge_rel != 0.01:
                    from fin_judge import judge
                    j["correct"] = judge(clean["answer"], gq["exe_ans"], gq.get("pct_intent", False), self.cfg.judge_rel)
                self.answers[q] = {"answer": clean["answer"], "turn": turn, **j}
                rec.update(action="submit", ok=True, correct=bool(j["correct"]))
                self._charge(rec, name)
                self.tool_counts[name] = self.tool_counts.get(name, 0) + 1
                self.last_action = name
                self.consec_search = 0
                if len(self.answers) >= self.k:
                    return self._finish(rec, "submitted")
                left = [i for i in range(1, self.k + 1) if i not in self.answers]
                content = f"Answer to question {q} recorded. Unanswered questions: {', '.join(map(str, left))}."
        else:
            key = T.canonical_key(name, clean)
            if key in self.seen:
                content = DUP_MSG.format(t=self.seen[key])
                rec.update(action="duplicate", ok=True, duplicate_of=self.seen[key])
                self._charge(rec, name)
                self.n_dup += 1
            else:
                self.seen[key] = turn
                res = T.run_tool(self.acc, name, clean, self.L)
                rec.update(action="tool", ok=res.ok, error_type=res.error_type, pages=list(res.pages))
                if not res.ok:
                    rec["error"] = res.text[:300]
                    self.n_err += 1
                if res.ok:
                    if name == "search_filings":
                        self.pages_hit.update(res.pages)
                    else:
                        self.pages_opened.update(res.pages)
                    new = self.tracker.observe_all(res.obs)
                    rec["new_items"] = {str(k + 1): v for k, v in new.items()}
                if res.extra.get("value") is not None:
                    rec["value"] = res.extra["value"]
                self._charge(rec, name)
                content = res.text
            self.tool_counts[name] = self.tool_counts.get(name, 0) + 1
            self.consec_search = self.consec_search + 1 if name == "search_filings" else 0
        if rec["action"] in ("invalid",):
            self.last_action = "invalid"
        elif rec["action"] != "submit":
            self.last_action = name
        self._close(rec)
        rec["result_chars"] = len(content)
        if self.calls_used >= self.budget:
            return self._finish(rec, "budget")
        if self.calls_used == self.budget - 1:
            content += LAST_CALL_NOTE
        content += f"\n[tool calls used: {self.calls_used}/{self.budget}]"
        return StepOutput(rec, [content] + [EXTRA_CALL_MSG] * len(extras), False)

    def stop(self, reason: str):
        self.done = True
        self.end_reason = reason

    # ------------------------------------------------------------------ summary
    def per_question(self) -> list:
        out = []
        for i in range(1, self.k + 1):
            a = self.answers.get(i)
            out.append({"submitted": a is not None, "correct": int(bool(a and a["correct"])),
                        "strict": int(bool(a and a["strict"])), "ignore_sign": int(bool(a and a["ignore_sign"])),
                        "answer": a["answer"] if a else None})
        return out

    def summary(self) -> dict:
        first_submit = next((i for i, t in enumerate(self.turns) if t["action"] == "submit"), None)
        explored = first_submit is not None and any(t["action"] == "tool" for t in self.turns[:first_submit])
        lstar = sum(int(q.get("lstar") or 0) for q in self.task.questions)
        return {
            "k": self.k, "budget": self.budget, "n_turns": len(self.turns), "n_calls": self.calls_used,
            "n_answered": len(self.answers), "submitted": len(self.answers) >= self.k,
            "cost_total": round(self.cost, 6), "n_duplicate": self.n_dup, "n_invalid": self.n_invalid,
            "n_tool_errors": self.n_err, "tool_counts": dict(self.tool_counts), "end_reason": self.end_reason,
            "blind_submit": first_submit is not None and not explored, "budget_use": self.calls_used / self.budget,
            "phi_final": self.tracker.phi(), "phi_per_question": self.tracker.per_question(),
            "lstar": lstar or None, "excess": (self.calls_used - lstar) if lstar else None,
            "gold_pages_opened": sum(q["page_id"] in self.pages_opened for q in self.task.questions),
            "gold_pages_hit": sum(q["page_id"] in self.pages_hit for q in self.task.questions),
            "nongold_pages_opened": len(self.pages_opened - {q["page_id"] for q in self.task.questions}),
        } | self._v11_summary()

    def _v11_summary(self) -> dict:
        out = {}
        if int(getattr(self.cfg, "recover_nontool", 0) or 0) > 0:
            out["n_recovered"] = self.n_recovered
        if float(getattr(self.cfg, "overlong_scale", 0.0) or 0.0) > 0:
            out["cost_overlong"] = round(sum(t.get("cost_overlong", 0.0) for t in self.turns), 6)
        return out


def episode_info(ep: Episode, prompt_len: int, status: str) -> dict:
    return {"sid": ep.task.sid, "split": ep.task.split, "company": ep.task.company,
            "qids": [q["qid"] for q in ep.task.questions], "prompt_len": prompt_len,
            "disabled_tools": sorted(ep.disabled), "turns": ep.turns, "per_question": ep.per_question(),
            "summary": ep.summary(), "status": status}
