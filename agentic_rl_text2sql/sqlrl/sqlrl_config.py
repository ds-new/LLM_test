"""All knobs of the Text-to-SQL RL hooks, in one place.

On the machine they are passed through slime's ``--custom-config-path <yaml>``: slime copies every
YAML key onto ``args`` (slime/utils/arguments.py:2212-2218), so the hooks read ``args.sqlrl_<name>``.
Environment variables ``SQLRL_<NAME>`` override nothing; they are only a fallback when the attribute
is absent (handy for ad-hoc tests).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields


@dataclass
class SQLRLConfig:
    # experiment group: "A" outcome only, "B" naive dense, "C" progress + per-turn credit
    group: str = "A"
    # ---- episode
    max_turns: int = 6
    max_tokens_per_turn: int = 1024
    db_root: str | None = None  # <db_root>/<db_id>/<db_id>.sqlite (Spider layout) unless metadata.db_path
    schema_in_prompt: bool = True
    allow_text_submit: bool = False
    # one training Sample per assistant turn (needed for per-turn credit; identical gradient for A/B)
    segment: bool = True
    # ---- SQL environment
    sql_timeout_s: float = 5.0
    view_max_rows: int = 30
    view_max_chars: int = 2000
    score_max_rows: int = 100_000
    sql_workers: int = 16
    # ---- rewards (see DESIGN.md section 3)
    r_correct: float = 1.0
    r_wrong: float = 0.0
    r_nosubmit: float = -0.1
    b_exec: float = 0.02
    b_phi: float = 0.045
    c_lambda: float = 0.4
    c_gamma: float = 1.0
    c_phi_on_error: str = "zero"  # "zero" | "hold"
    # ---- advantage normalisation (identical for all groups)
    adv_norm: str = "mean"  # "mean" (Dr.GRPO-style centering) | "std" (GRPO with std floor)
    std_floor: float = 0.1
    allow_scalar_c: bool = False
    # ---- pluggable comparison functions ("module.function"); None = result_match.py
    results_equal_path: str | None = None
    partial_match_path: str | None = None

    @classmethod
    def from_args(cls, args=None) -> SQLRLConfig:
        kw = {}
        for f in fields(cls):
            key = "sqlrl_" + f.name
            if args is not None and hasattr(args, key) and getattr(args, key) is not None:
                kw[f.name] = getattr(args, key)
            elif ("SQLRL_" + f.name.upper()) in os.environ:
                kw[f.name] = os.environ["SQLRL_" + f.name.upper()]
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
        self.group = str(self.group).upper()

    def validate(self):
        assert self.group in ("A", "B", "C"), self.group
        assert self.max_turns >= 1
        assert self.adv_norm in ("mean", "std"), self.adv_norm
        assert self.c_phi_on_error in ("zero", "hold"), self.c_phi_on_error
        assert 0.0 < self.c_gamma <= 1.0
        if self.group == "C" and not self.segment and not self.allow_scalar_c:
            raise ValueError(
                "group C needs per-turn credit, i.e. sqlrl_segment=true. Set sqlrl_allow_scalar_c=true only "
                "if you deliberately want the scalar (telescoped) variant."
            )

    def process_reward_cap(self) -> dict:
        """Upper bounds of the process part of the trajectory reward (vs. r_correct)."""
        return {
            "B_max_process": self.max_turns * (self.b_exec + self.b_phi),
            "C_max_process": self.c_lambda,
            "outcome_gap": self.r_correct - self.r_wrong,
        }

    def env_config(self):
        from sql_env import EnvConfig

        return EnvConfig(
            timeout_s=self.sql_timeout_s,
            view_max_rows=self.view_max_rows,
            view_max_chars=self.view_max_chars,
            score_max_rows=self.score_max_rows,
            max_workers=self.sql_workers,
        )


def resolve_db_path(metadata: dict, db_root: str | None) -> str:
    """First existing of: metadata.db_path (absolute, written by prep_spider.py),
    <db_root>/<db_id>/<db_id>.sqlite (Spider layout), <db_root>/<metadata.db_relpath>."""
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
    raise FileNotFoundError(f"no database file among {cands} (need metadata.db_path or db_id + sqlrl_db_root)")
