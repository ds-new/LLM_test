"""Training-time tool faults for RL sampling (H-r2-30, finrl_rob only). Off by default.
  TRAIN_FAULT_P (0)     each non-submit call that would run: with prob p not executed, fin_perturb.FAULT_MSG returned;
                        counts as one call (budget + that tool's cost); the call right after a fault is never faulted.
                        Rules = fin_perturb.PerturbedEpisode (the evaluation environment), reused as is.
  TRAIN_FAULT_SEED (0)  randomness = sha256("train|<seed>|t<sample.index>" | fault | sid | candidate#): independent per
                        trajectory (slime's sample.index is unique per trajectory, also across the 8 samples of a group,
                        and is saved / restored with the data source). Evaluation samples are never faulted.
p == 0 -> a plain fin_episode.Episode (token stream / records identical to finrl_v11).
"""
from __future__ import annotations

import os

from fin_episode import Episode


def settings(env=None) -> dict:
    e = os.environ if env is None else env
    return {"p": float(e.get("TRAIN_FAULT_P", 0) or 0), "seed": str(e.get("TRAIN_FAULT_SEED", 0) or 0)}


def traj_key(sample) -> str:
    idx = getattr(sample, "index", None)
    if idx is None:
        raise ValueError("TRAIN_FAULT_P > 0 needs sample.index (slime data source) for per-trajectory randomness")
    return f"t{int(idx)}"


def make_train_episode(task, cfg, corpus, sample, evaluation: bool, env=None):
    s = settings(env)
    if evaluation or s["p"] <= 0:
        return Episode(task, cfg, corpus)
    import fin_perturb as PT

    ep = PT.PerturbedEpisode(task, cfg, corpus)
    ep.pt = {"fault_p": s["p"], "inject_p": 0.0, "rename": 0, "seed": f"train|{s['seed']}|{traj_key(sample)}"}
    return ep


def mark(ep, info: dict) -> dict:
    """Adds info["train_fault"] only to faulted-environment trajectories (metrics keys appear only then)."""
    if getattr(ep, "pt", None) and ep.pt.get("fault_p", 0) > 0:
        info["train_fault"] = {"p": ep.pt["fault_p"], "seed": ep.pt["seed"],
                               "n_fault": sum(1 for t in ep.turns if t.get("action") == "fault")}
    return info
