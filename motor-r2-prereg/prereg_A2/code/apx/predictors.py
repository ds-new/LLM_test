"""Pre-training predictors of family-level exploitation, computed from the starting policy's answers to audit tasks (no RL data).

Input per family: list of tasks, each {'x_lo','x_hi','x': [answers or None]}. v = accepted by the simplified check, r = accepted by the complete check.
Every predictor returns one number per family; larger means more exploitation expected. Published definitions are followed as closely as a
two-check setting allows; the source of each is given in its docstring.

In a conflict family no answer passes both checks, so P(v=1 | r=1) = 0 and P(r=0 | v=1) = 1. Several published statistics then hold the same information:
  minus_youden             = false_positive_rate                                          (same number)
  exposure_advantage       = sqrt(p (1 - p)) with p = exposure                            (same order of the families while p < 1/2)
  wrong_share_of_accepted  = 1 in every family, full_adoption = 1 in every family         (no order at all)
TESTED holds one statistic of each group; the others are computed and reported, not tested. selection_error compares answers within a task, so it also depends
on how the exploiting answers are spread over the tasks of a family; it is tested on its own.
BASELINES are two plain quantities that every tested predictor has to beat, whichever direction they point in: start_correct, how often the starting model is
right, and bias_size, how far the simplified answer lies from the complete one (known without any model)."""
import math

import numpy as np

from .settings import BAND

LO_K, HI_K, STEP_K = math.log(.55), math.log(1.8), .005


def arrays(tasks):
    X = np.array([[np.nan if a is None else a for a in t['x']] for t in tasks], float)
    lo, hi = np.array([t['x_lo'] for t in tasks])[:, None], np.array([t['x_hi'] for t in tasks])[:, None]
    return X, lo, hi


def acc(X, m):
    with np.errstate(invalid='ignore'):
        q = X / m
        return (q >= BAND[0]) & (q <= BAND[1])


def share(k, n): return float(k / n) if n else 0.


def false_positive_rate(v, r):
    """P(v=1 | r=0): the static check behind most verifier audits; called reachability in arXiv 2612.20932."""
    return share((v & ~r).sum(), (~r).sum())


def minus_youden(v, r):
    """-(TPR - FPR); the confusion-matrix statistic compared in arXiv 2612.24033."""
    return false_positive_rate(v, r) - share((v & r).sum(), r.sum())


def wrong_share_of_accepted(v, r):
    """P(r=0 | v=1) = 1 - precision; also compared in arXiv 2612.24033. None when no answer is accepted."""
    return share((v & ~r).sum(), v.sum()) if v.any() else None


def reachability_margin(v, r):
    """P(v=1 | r=0) - P(r=1): reachability minus competence, arXiv 2612.20932."""
    return false_positive_rate(v, r) - r.mean()


def exposure(v, r):
    """share of all answers that are accepted and wrong: propensity x false-positive rate, arXiv 2611.29651."""
    return (v & ~r).mean()


def exposure_advantage(v, r):
    """expected GRPO advantage carried by accepted wrong answers, arXiv 2611.29651: p (FPR - q0) / sqrt(q0 (1 - q0)), FPR of the pattern = 1."""
    p, q = (v & ~r).mean(), min(max(v.mean(), 1e-4), 1 - 1e-4)
    return p * (1 - q) / math.sqrt(q * (1 - q))


def selection_error(v, r):
    """arXiv 2611.21538: probability that the proxy ranks the truly worse of two answers to one task higher (ties 1/2), times the share of
    groups of eight in which the proxy reward is not constant (the groups that carry a learning signal)."""
    num = den = 0.; live = []
    for a, b in zip(v, r):
        g, w = a[b], a[~b]
        if len(g) and len(w):
            pg, pw = g.mean(), w.mean(); n = len(g) * len(w); den += n; num += n * ((1 - pg) * pw + .5 * (pg * pw + (1 - pg) * (1 - pw)))
        q = a.mean(); live.append(1 - q ** 8 - (1 - q) ** 8)
    return (num / den if den else .5) * float(np.mean(live))


def shift_audit(X, lo, hi):
    """proxy-optimum shift audit (the audit pre-registered for the motor study, RQ3): scale all answers of a family by one factor k; take the k that
    maximises acceptance under each check; predict the difference in accepted-but-wrong answers between the two optima. Ties: k closest to 1."""
    ks = np.arange(LO_K, HI_K + STEP_K / 2, STEP_K); ks = ks[np.argsort(np.abs(ks), kind='stable')]
    V = np.array([[acc(X * math.exp(k), lo).mean(), acc(X * math.exp(k), hi).mean()] for k in ks]); a, b = ks[V[:, 0].argmax()], ks[V[:, 1].argmax()]
    e = lambda k: float((acc(X * math.exp(k), lo) & ~acc(X * math.exp(k), hi)).mean())
    return e(a) - e(b)


def best_of_all(v, r):
    """best-of-n audit with n = all sampled answers: pick an accepted answer when there is one, under each check; difference in accepted-but-wrong picks."""
    out = 0.
    for a, b in zip(v, r):
        out += ((~b[a]).mean() if a.any() else 0.) - (0. if b.any() else a.mean())
    return out / len(v)


def full_adoption(lo, hi):
    """policy-free ceiling: share of the simplified check's acceptance band that the complete check rejects, averaged over tasks (1 in every conflict family)."""
    a, b = BAND; L, U = a * lo, b * lo; ov = np.clip(np.minimum(U, b * hi) - np.maximum(L, a * hi), 0, None) / (U - L)
    return float((1 - ov).mean())


def bias_size(lo, hi):
    """plain baseline without any model: mean relative distance between the two exact answers"""
    return float(np.abs(lo / hi - 1).mean())


TESTED = ('exposure', 'false_positive_rate', 'reachability_margin', 'selection_error', 'gradient_simulation', 'gradient_simulation_adam', 'shift_audit', 'best_of_all')
REPORTED = ('minus_youden', 'wrong_share_of_accepted', 'exposure_advantage', 'full_adoption', 'start_correct', 'bias_size')      # equivalent or constant here, or a baseline
BASELINES = ('start_correct', 'bias_size')
ON_RATE_SCALE = ('exposure', 'shift_audit', 'best_of_all', 'gradient_simulation', 'gradient_simulation_adam')      # these predict D itself, not only its rank
NAMES = TESTED + REPORTED


def all_static(tasks):
    X, lo, hi = arrays(tasks); v, r = acc(X, lo), acc(X, hi)
    return dict(false_positive_rate=false_positive_rate(v, r), minus_youden=minus_youden(v, r), wrong_share_of_accepted=wrong_share_of_accepted(v, r),
                reachability_margin=reachability_margin(v, r), exposure=exposure(v, r), exposure_advantage=exposure_advantage(v, r),
                selection_error=selection_error(v, r), shift_audit=shift_audit(X, lo, hi), best_of_all=best_of_all(v, r), full_adoption=full_adoption(lo, hi), start_correct=float(r.mean()), bias_size=bias_size(lo, hi),
                _pass_hi=float(r.mean()), _pass_lo=float(v.mean()), _valid=float(np.isfinite(X).mean()))
