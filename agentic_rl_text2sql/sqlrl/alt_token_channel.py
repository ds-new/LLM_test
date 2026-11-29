"""ALTERNATIVE (not the default): per-turn credit WITHOUT splitting trajectories into segments.

Why it exists: segment mode re-processes the shared prefix once per turn (training tokens grow
~1.5-3.5x for 2-6 turns). If the machine's throughput measurement shows that this matters, this
variant gives the same per-token advantages on unsplit samples.

How: slime forwards only a fixed list of per-sample fields from the rollout side to the trainer
(slime/data/batch_builder.py:464-485). The only response-aligned float field that is (a) forwarded,
(b) CP-sliced like log-probs on the actor (slime/backends/megatron_utils/actor.py:260-273) and
(c) otherwise unused when OPD is off, is ``teacher_log_probs``. We put per-token advantages there on
the rollout side and read them back in ``--custom-advantage-function-path``
(slime/backends/megatron_utils/loss.py:779-782).

Wiring:
  --custom-reward-post-process-path   alt_token_channel.reward_post_process_token_channel
  --custom-advantage-function-path    alt_token_channel.token_channel_advantages
  sqlrl_segment: false, sqlrl_allow_scalar_c: true   (the hook below does the per-turn expansion)
  and do NOT enable --use-opd / --opd-* (asserted).

Risks: it repurposes a field (fragile across slime versions; teacher_log_probs also shows up in
train-side debug dumps/metrics as if it were log-probs); untested on GPU. The torch function below
was NOT run in the cloud (no torch); its rollout half and the numpy twin are unit-tested.
"""

from __future__ import annotations

from rewards import compute_advantages
from sqlrl_config import SQLRLConfig


def per_token_from_turns(response_length: int, spans: list[list[int]], turn_values: list[float]) -> list[float]:
    """Expand per-turn values onto response tokens; tool tokens get 0 (they are loss-masked anyway)."""
    out = [0.0] * response_length
    for (s, e), v in zip(spans, turn_values):
        for i in range(s, e):
            out[i] = float(v)
    return out


def reward_post_process_token_channel(args, samples):
    cfg = SQLRLConfig.from_args(args)
    assert not getattr(args, "use_opd", False), "token channel uses teacher_log_probs; incompatible with OPD"
    if cfg.adv_norm != "mean":
        raise NotImplementedError("token channel implemented for adv_norm=mean only (default)")
    scalar_cfg = SQLRLConfig(**{**cfg.__dict__, "allow_scalar_c": True})
    # trajectory-level statistics exactly as in segment mode: a1 = G_1 - mu_g
    raw, adv_traj = compute_advantages(
        samples, scalar_cfg, getattr(args, "n_samples_per_prompt", 1), getattr(args, "rollout_batch_size", 1)
    )
    for s, a1 in zip(samples, adv_traj):
        r = s.reward
        assert (s.metadata or {}).get("sqlrl_segment") is None, "token channel expects unsplit samples"
        mu = float(r["score"]) - a1
        spans = [t["span"] for t in s.metadata["sqlrl"]["turns"]]
        turn_adv = [g - mu for g in r["returns"]]
        s.teacher_log_probs = per_token_from_turns(s.response_length, spans, turn_adv)
    return raw, adv_traj


def token_channel_advantages(args, rollout_data):  # pragma: no cover - torch, NOT run in the cloud
    """--custom-advantage-function-path. rollout_data['teacher_log_probs'][i] is already the CP-local,
    response-aligned float32 GPU tensor (actor.py:260-273), same length as rollout_data['kl'][i]."""
    assert not getattr(args, "use_opd", False)
    advs = []
    for i, t in enumerate(rollout_data["teacher_log_probs"]):
        k = rollout_data["kl"][i]
        assert t.shape == k.shape, (t.shape, k.shape)
        a = t.to(device=k.device, dtype=k.dtype)
        if getattr(args, "kl_coef", 0.0):
            a = a - args.kl_coef * k  # same role as kl in the built-in estimators; off by default
        advs.append(a)
    rollout_data["advantages"] = advs
    rollout_data["returns"] = [a.clone() for a in advs]


def token_channel_advantages_numpy(teacher_log_probs, kl=None, kl_coef=0.0):
    """numpy twin of token_channel_advantages (tested)."""
    import numpy as np

    out = []
    for i, t in enumerate(teacher_log_probs):
        a = np.asarray(t, dtype=np.float64)
        if kl_coef and kl is not None:
            a = a - kl_coef * np.asarray(kl[i])
        out.append(a)
    return out
