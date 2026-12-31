"""Constant-denominator policy-loss reducer (Dr.GRPO-style) for slime.

  --custom-pg-loss-reducer-function-path fin_loss_reducer.constant_denominator_reducer
  env FINRL_LOSS_NORM_TOKENS=<C>   (default 1024; falls back to SQLRL2_LOSS_NORM_TOKENS; must reach the Megatron
  actor processes, see run_finrl.sh). Copied from v2 work/sqlrl2/loss_reducer.py (only the env name changed).

slime 79aa41a8 semantics (read from source):
  * default (no --calculate-per-token-loss): pg_loss of sample i is sum_t(x_it m_it) / rollout_mask_sums_i
    (cp_utils.get_sum_of_sample_mean, cp_utils.py:54-139; denominators from batch_builder.py:316-321), then the
    whole loss is scaled by num_microbatches / step_global_batch_size * dp (loss.py:1565-1571), i.e. overall
    weight of token t of trajectory i = A_i / (L_i * B), L_i = its generated-token count, B = rollouts in step.
    With a trajectory-shared advantage this divides a negative advantage by the trajectory length: long losing
    trajectories are penalised less per token (v1 WHY_PROCESS_REWARD.md H3 measured this bias for group C).
  * --calculate-per-token-loss: reducer = sum_t x m (no denominator), normaliser = num_tokens returned to Megatron
    (loss.py:1577), loss * cp_size; the division by the step's total token count happens in Megatron's
    schedule / grad finalisation (Megatron source not available in the cloud -> NOT verified here).
    Per-token weight A_i / N_step: no within-step length bias, but the scale changes with N_step.
  * this reducer: sum_t x m / C for a fixed C, followed by slime's usual / B scaling -> weight A_i / (C * B):
    no length bias and no batch-dependent scale. Only pg_loss uses it (arguments.py:1211-1215); clipfrac, KL,
    entropy metrics keep slime's default reducer. Context parallelism is not supported (CP must be 1).
"""

from __future__ import annotations

import os

DEFAULT_C = 1024.0
_LOGGED = False


def _norm_tokens() -> float:
    try:
        c = float(os.environ.get("FINRL_LOSS_NORM_TOKENS", os.environ.get("SQLRL2_LOSS_NORM_TOKENS", DEFAULT_C)))
    except ValueError:
        c = DEFAULT_C
    assert c > 0
    return c


def _cp_size() -> int:
    try:
        from megatron.core import mpu

        if not mpu.model_parallel_is_initialized():  # outside a Megatron job (tests): CP group does not exist
            return 1
        return int(mpu.get_context_parallel_world_size())
    except Exception:  # cloud tests: no megatron
        return 1


def constant_denominator_reducer(total_lengths, response_lengths, loss_masks, calculate_per_token_loss=False):
    assert not calculate_per_token_loss, "constant_denominator_reducer replaces --calculate-per-token-loss; do not combine"
    assert _cp_size() == 1, "constant_denominator_reducer supports context_parallel_size == 1 only"
    c = _norm_tokens()
    global _LOGGED
    if not _LOGGED:  # one line per actor process: confirms the env var reached the Megatron actors
        _LOGGED = True
        import logging

        logging.getLogger(__name__).warning(
            "finrl constant_denominator_reducer active: C=%s (env FINRL_LOSS_NORM_TOKENS=%r)",
            c, os.environ.get("FINRL_LOSS_NORM_TOKENS"))

    def reduce(x):
        parts = x.split(list(response_lengths), dim=0)
        total = None
        for xi, mi in zip(parts, loss_masks):
            v = (xi * mi).sum()
            total = v if total is None else total + v
        if total is None:
            return x.sum() * 0.0
        return total / c

    return reduce
