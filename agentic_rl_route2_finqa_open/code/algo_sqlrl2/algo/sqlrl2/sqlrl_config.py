"""All knobs of the v2 hooks. On the machine they come from slime's ``--custom-config-path <yaml>``
(slime copies every YAML key onto ``args``, slime/utils/arguments.py:2212-2218), keys ``sqlrl2_<name>``.
Environment variables ``SQLRL2_<NAME>`` are a fallback when the attribute is absent (tests / ad-hoc)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields

from sql_tools import DEFAULT_COSTS, EXPLORE_TOOLS, REFERENCE_TOOLS, ToolLimits


@dataclass
class SQLRL2Config:
    # ---- task
    mode: str = "explore"  # "explore" (schema hidden, 6 tools) | "reference" (v1-style: schema + execute/submit)
    prompt_variant: str = "minimal"  # "minimal" | "guided"
    show_db_id: bool = True
    budget: int = 16  # max tool calls per episode (one call per turn) for a single question
    budget_per_extra_question: int = 6  # session mode: budget = budget + (K-1) * this
    max_tokens_per_turn: int = 768
    db_root: str | None = None
    # ---- ablation (evaluation): tools removed from the episode
    disabled_tools: str = ""  # comma-separated tool names
    ablation_style: str = "remove"  # "remove" (absent from the tool list) | "unavailable" (listed, returns error)
    # ---- reward
    r_correct: float = 1.0
    r_wrong: float = 0.0
    r_nosubmit: float = -0.1
    cost_scale: float = 1.0  # 0 = outcome-only arm; multiplies every per-call cost
    costs_json: str = ""  # optional JSON overriding DEFAULT_COSTS entries
    cost_cap: float = 0.5  # total cost is clipped here (keeps "any correct > any wrong")
    constant_sql_is_wrong: bool = True  # submission reading no table while the gold reads one -> wrong
    # ---- advantage (identical for all arms)
    adv_norm: str = "mean"  # "mean" (recommended: cost differences must not be blown up by 1/std) | "std"
    std_floor: float = 0.1
    # ---- r2: credit assignment (stepcredit.py, sqlrl_adapter.py, step_slime.py). credit="traj" = v2, bit-identical.
    credit: str = "traj"  # "traj" (one advantage per trajectory) | "step" (per-turn advantage, needs
    #                       --custom-advantage-function-path step_slime.token_advantages)
    step_baseline: str = "fit"  # "fit" | "phase" | "shared" (v1 group C, diagnostics only) | "traj"
    proc_form: str = "P1"  # process reward form: P0 potential (refund at the end) | P1 per-question potential | P2 bonus
    proc_coef: float = 1.0  # process reward coefficient c = proc_coef * proc_scale; proc_scale 0 disables it
    proc_scale: float = 0.0
    phi_tools: str = "describe_table,sample_rows"  # successful calls of these tools reveal a table
    gae_lambda: float = 1.0
    ridge_alpha: float = 1.0
    v_target: str = "auto"  # see stepcredit.StepParams.fit_on_shaped
    v_min: float = -1.0
    v_max: float = 1.5
    # ---- SQL environment
    sql_timeout_s: float = 5.0
    score_max_rows: int = 100_000
    sql_workers: int = 16
    search_time_budget_s: float = 3.0
    # ---- pluggable comparison
    results_equal_path: str | None = None

    @classmethod
    def from_args(cls, args=None) -> "SQLRL2Config":
        kw = {}
        for f in fields(cls):
            key = "sqlrl2_" + f.name
            if args is not None and hasattr(args, key) and getattr(args, key) is not None:
                kw[f.name] = getattr(args, key)
            elif ("SQLRL2_" + f.name.upper()) in os.environ:
                kw[f.name] = os.environ["SQLRL2_" + f.name.upper()]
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
        if isinstance(self.disabled_tools, (list, tuple)):
            self.disabled_tools = ",".join(self.disabled_tools)
        if self.disabled_tools is None:
            self.disabled_tools = ""

    def validate(self):
        assert self.mode in ("explore", "reference"), self.mode
        assert self.prompt_variant in ("minimal", "guided"), self.prompt_variant
        assert self.ablation_style in ("remove", "unavailable"), self.ablation_style
        assert self.adv_norm in ("mean", "std"), self.adv_norm
        assert self.credit in ("traj", "step"), self.credit
        assert self.step_baseline in ("fit", "phase", "shared", "traj"), self.step_baseline
        assert self.proc_form in ("P0", "P1", "P2"), self.proc_form
        assert 0.0 <= self.gae_lambda <= 1.0 and self.ridge_alpha >= 0 and self.v_min < self.v_max
        assert self.budget >= 1
        assert self.cost_scale >= 0
        for t in self.disabled():
            assert t in EXPLORE_TOOLS and t != "submit_sql", f"cannot disable {t!r}"
        c = self.costs()
        worst = self.budget * max(c.values())
        assert min(worst, self.cost_cap) < self.r_correct - self.r_wrong, "costs could make a correct answer <= a wrong one"

    # ------------------------------------------------------------------ derived
    def disabled(self) -> set:
        return {t.strip() for t in str(self.disabled_tools).split(",") if t.strip()}

    def costs(self) -> dict:
        c = dict(DEFAULT_COSTS)
        if self.costs_json:
            c.update(json.loads(self.costs_json) if isinstance(self.costs_json, str) else self.costs_json)
        return {k: float(v) * self.cost_scale for k, v in c.items()}

    def tool_names(self) -> list[str]:
        """Tools offered in the prompt (ablation 'remove' drops them; 'unavailable' keeps them listed)."""
        base = REFERENCE_TOOLS if self.mode == "reference" else EXPLORE_TOOLS
        if self.ablation_style == "remove":
            return [t for t in base if t not in self.disabled()]
        return list(base)

    def budget_for(self, k: int) -> int:
        return self.budget + max(0, k - 1) * self.budget_per_extra_question

    def step_params(self):
        import stepcredit

        return stepcredit.StepParams(
            cost_cap=self.cost_cap, proc_form=self.proc_form, proc_coef=self.proc_coef, proc_scale=self.proc_scale,
            baseline=self.step_baseline, gae_lambda=self.gae_lambda, ridge_alpha=self.ridge_alpha,
            v_min=self.v_min, v_max=self.v_max, v_target=self.v_target, adv_norm=self.adv_norm,
            std_floor=self.std_floor)

    def limits(self) -> ToolLimits:
        return ToolLimits(search_time_budget_s=self.search_time_budget_s)

    def env_config(self):
        from sql_env import EnvConfig

        L = self.limits()
        return EnvConfig(timeout_s=self.sql_timeout_s, view_max_rows=L.exec_view_rows,
                         view_max_chars=L.exec_view_chars, view_max_cell_chars=L.exec_cell_chars,
                         score_max_rows=self.score_max_rows, max_workers=self.sql_workers)


def resolve_db_path(metadata: dict, db_root: str | None) -> str:
    """First existing of: metadata.db_path, <db_root>/<db_id>/<db_id>.sqlite (Spider and BIRD layout),
    <db_root>/<metadata.db_relpath>."""
    cands = []
    if metadata.get("db_path"):
        cands.append(metadata["db_path"])
    db_id = metadata.get("db_id")
    if db_root and db_id:
        cands.append(os.path.join(db_root, db_id, f"{db_id}.sqlite"))
    if db_root and metadata.get("db_relpath"):
        cands.append(os.path.join(db_root, metadata["db_relpath"]))
    for c in cands:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"no database file among {cands} (need metadata.db_path or db_id + sqlrl2_db_root)")
