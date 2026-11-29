"""Optional: use the data agent's reference implementation (spider_exec.py, SPIDER_EVAL_SPEC v1)
directly for the reward's equality check, instead of our own conformant re-implementation.

  sqlrl_results_equal_path: spec_adapter.results_equal       (spider_exec must be on PYTHONPATH)
  sqlrl_partial_match_path: spec_adapter.partial_match       (Phi on spec-canonical cells; = result_match)

Fails loudly at import if spider_exec is not importable (no silent fallback).
"""

from __future__ import annotations

import spider_exec  # noqa: F401  (data agent: /home/claude/arl/work/data/spider_exec.py)

import result_match


def results_equal(pred, gold, order_matters: bool) -> bool:
    if not getattr(pred, "ok", False) or not getattr(gold, "ok", False) or getattr(pred, "truncated", False):
        return False
    return bool(spider_exec.result_eq(gold.rows, pred.rows, order_matters, mode="canonical"))


def partial_match(pred, gold) -> float:
    return result_match.partial_match(pred, gold)
