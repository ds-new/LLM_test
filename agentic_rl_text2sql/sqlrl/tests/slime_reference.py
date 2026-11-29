"""numpy re-implementations of the slime code paths our hooks feed into (commit 79aa41a8).

Used to check numerically that (a) for groups A/B our post-process hook reproduces slime's default
GRPO normalisation, and (b) segment-level scalar advantages under slime's per-rollout loss reducer
give exactly the per-token weights we intend.
"""

from __future__ import annotations

import numpy as np


def slime_default_post_process(samples, args):
    """slime/data/batch_builder.py:207-252 (default branch), with torch -> numpy."""
    raw = [s.get_reward_value(args) for s in samples]
    has_groups = any(s.group_index is not None for s in samples)
    rollouts, sample_rollouts = {}, []
    for pos, (s, r) in enumerate(zip(samples, raw)):
        rid = s.rollout_id if s.rollout_id is not None else s.index
        key = ("rollout", rid) if rid is not None else ("position", pos)
        if key in rollouts:
            g, prev, _ = rollouts[key]
            if g != s.group_index or prev != r:
                raise ValueError("Segments of rollout must share a prompt group and outcome reward")
        else:
            rollouts[key] = (s.group_index, r, len(rollouts))
        sample_rollouts.append(rollouts[key][2])
    groups = {}
    complete = len(rollouts) == args.n_samples_per_prompt * args.rollout_batch_size
    for g, _, position in rollouts.values():
        if not has_groups:
            g = position // args.n_samples_per_prompt if complete else 0
        groups.setdefault(g, []).append(position)
    rewards = np.array([v[1] for v in rollouts.values()], dtype=np.float64)
    for positions in groups.values():
        centered = rewards[positions] - rewards[positions].mean()
        if args.grpo_std_normalization and len(positions) > 1:
            centered = centered / (centered.std(ddof=1) + 1e-6)  # torch.std is unbiased
        rewards[positions] = centered
    return raw, rewards[sample_rollouts].tolist()


def token_gradient_weights(train_data, n_rollouts_in_step):
    """d(loss)/d(logp_token) at ratio == 1 for PPO-clip / reinforce with GRPO returns.

    advantages = ones_like * reward              (slime/utils/ppo_utils.py:533-540, get_grpo_returns)
    pg_loss    = -A * ratio  -> d/dlogp = -A      (ratio = exp(logp - old_logp) = 1 on-policy)
    reducer    = sum_i sum_t x_it m_it / rollout_mask_sums_i   (cp_utils.py:80-91)
    scale      = * num_microbatches / step_global_batch_size * dp  (loss.py ~1572); summed over mbs/dp
                 -> overall 1 / n_rollouts_in_step
    Returns a list (per sample) of per-response-token weights.
    """
    out = []
    for r, m, d in zip(train_data["rewards"], train_data["loss_masks"], train_data["rollout_mask_sums"]):
        m = np.asarray(m, dtype=np.float64)
        out.append(-r * m / max(d, 1) / n_rollouts_in_step)
    return out
