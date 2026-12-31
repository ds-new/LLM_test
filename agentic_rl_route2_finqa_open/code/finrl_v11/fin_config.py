"""All knobs of the FinQA-Open hooks. On the machine they come from slime's --custom-config-path YAML (slime
copies every key onto args); keys are finrl_<name>. Environment variables FINRL_<NAME> are the fallback."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields

from fin_tools import COST_UNITS, DEFAULT_COST_UNIT, TOOLS, Limits


@dataclass
class FinConfig:
    # ---- data
    pages_path: str = ""  # pages.jsonl from fin_data.prepare
    # ---- task
    prompt_variant: str = "minimal"  # minimal | guided
    show_year: bool = True
    budget: int = 14  # single question
    budget_per_extra_question: int = 10  # K questions: budget + (K-1) * this
    max_tokens_per_turn: int = 768
    disabled_tools: str = ""
    ablation_style: str = "remove"  # remove | unavailable
    # ---- reward
    r_correct: float = 1.0
    r_wrong: float = 0.0
    r_nosubmit: float = -0.1
    cost_unit: float = DEFAULT_COST_UNIT  # reward per cost unit (calibrated on the base model, DESIGN 6.3)
    cost_scale: float = 1.0  # 0 = no-cost arm
    costs_json: str = ""  # optional {tool: units} overriding COST_UNITS
    cost_cap: float = 0.5
    judge_rel: float = 0.01
    # ---- v1.1 switches (DESIGN section 13; defaults = v1.0 behaviour)
    recover_nontool: int = 0  # N > 0: up to N tool-less turns in a row get a notice instead of ending the episode
    overlong_start: int = 384  # overlong soft penalty starts after this many generated tokens in one turn
    overlong_end: int = 0  # ... reaches its cap here (0 = max_tokens_per_turn)
    overlong_scale: float = 0.0  # cap = overlong_scale * costs["invalid"]; 0 = off
    trace_text: int = 0  # 0 off; 1 keep generated text of truncated / text / invalid turns in the trace; 2 also full
    trace_text_every: int = 16  # mode 2: full text (+ tool returns) of trajectories with sample.index % this == 0
    submit_strict: int = 0  # 1: submit_answer must be one number (% $ , (neg) allowed) or yes/no, else invalid call
    # ---- credit assignment (passed to work/algo stepcredit.StepParams when credit == "step")
    credit: str = "traj"  # traj (one scalar per trajectory, GRPO) | step (per-step returns + baseline)
    step_baseline: str = "fit"
    proc_form: str = "P2"  # P0 | P1 | P2 (work/algo stepcredit; D-r2-4: P2 = non-refunded progress bonus)
    proc_coef: float = 1.0
    proc_scale: float = 0.1  # c = proc_coef * proc_scale (D-r2-4 main default 0.1; 0 = no process reward)
    gae_lambda: float = 1.0
    fit_use_phi: bool = True
    ridge_alpha: float = 1.0
    v_target: str = "auto"
    adv_norm: str = "mean"
    std_floor: float = 0.1

    @classmethod
    def from_args(cls, args=None, **override) -> "FinConfig":
        kw = {}
        for f in fields(cls):
            key = "finrl_" + f.name
            if args is not None and getattr(args, key, None) is not None:
                kw[f.name] = getattr(args, key)
            elif ("FINRL_" + f.name.upper()) in os.environ:
                kw[f.name] = os.environ["FINRL_" + f.name.upper()]
        kw.update(override)
        cfg = cls(**kw)
        cfg._coerce()
        cfg.validate()
        return cfg

    def _coerce(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, str) and f.type in ("int", "float", "bool"):
                if f.type == "bool":
                    v = v.strip().lower() in ("1", "true", "yes", "on")
                else:
                    v = int(v) if f.type == "int" else float(v)
                setattr(self, f.name, v)
        if self.disabled_tools is None:
            self.disabled_tools = ""
        if isinstance(self.disabled_tools, (list, tuple)):
            self.disabled_tools = ",".join(self.disabled_tools)

    def validate(self):
        assert self.prompt_variant in ("minimal", "guided"), self.prompt_variant
        assert self.ablation_style in ("remove", "unavailable")
        assert self.credit in ("traj", "step"), self.credit
        assert self.adv_norm in ("mean", "std")
        assert self.proc_form in ("P0", "P1", "P2"), self.proc_form
        assert self.budget >= 1 and self.cost_scale >= 0 and self.cost_unit >= 0
        assert self.recover_nontool >= 0 and self.overlong_scale >= 0 and self.trace_text in (0, 1, 2)
        assert self.trace_text_every >= 1 and self.submit_strict in (0, 1)
        assert self.r_wrong <= self.r_correct and self.r_nosubmit <= self.r_correct
        if self.overlong_scale > 0:
            assert 0 <= self.overlong_start < (self.overlong_end or self.max_tokens_per_turn), "overlong start >= end"
        for t in self.disabled():
            assert t in TOOLS and t != "submit_answer", f"cannot disable {t!r}"
        c = self.costs()
        worst = self.budget_for(3) * max(c.values())
        assert min(worst, self.cost_cap) < (self.r_correct - self.r_wrong), "costs could make a correct answer <= wrong"

    def disabled(self) -> set:
        return {t.strip() for t in str(self.disabled_tools).split(",") if t.strip()}

    def costs(self) -> dict:
        u = dict(COST_UNITS)
        if self.costs_json:
            u.update(json.loads(self.costs_json) if isinstance(self.costs_json, str) else self.costs_json)
        return {k: float(v) * self.cost_unit * self.cost_scale for k, v in u.items()}

    def tool_names(self) -> list:
        if self.ablation_style == "remove":
            return [t for t in TOOLS if t not in self.disabled()]
        return list(TOOLS)

    def budget_for(self, k: int) -> int:
        return self.budget + max(0, k - 1) * self.budget_per_extra_question

    def limits(self) -> Limits:
        return Limits()

    def step_params(self):
        import stepcredit as SC

        import fin_credit

        return fin_credit.step_params(SC, self)
