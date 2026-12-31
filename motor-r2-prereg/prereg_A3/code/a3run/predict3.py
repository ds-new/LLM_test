"""What published accounts expect of the arm "both", cell by cell, from data of the starting model only. In a conflict family the complete and the simplified answer are both paid and nearly
every other answer is not. The accounts differ in which of the two paid answers wins, so each is given as the share of the simplified answer among the paid ones, a mean over tasks:

  zero            the right answer wins, because this check accepts right answers more often than wrong ones in every cell (sign rule of arXiv 2601.04411, proved there for random errors)     -> 0
  filter          training removes the answers that are not paid and keeps the odds of the others: the KL-regularised optimum ("neutral filter") of arXiv 2611.13218, and the growth
                  model in the appendix of arXiv 2612.20932                                                                                           -> the share of the starting model
  no_sharing      every task is trained for itself, with the registered simulator and an identity kernel: of two paid answers the more frequent one gains ("rich get richer", arXiv
                  2611.13218, appendix A). Its step size is fitted to the pilot as in A2                                                              -> share per step
  gradient_simulation   the simulation registered in A2 (after arXiv 2612.24033) with this reward and its frozen step size; the variant for Adam is a second version of the same account
Also given: the yes / no screen of arXiv 2612.20932, and whether a cell shows a sign of the shortcut at all.

Accidents: a wrong calculation can land in the band of the simplified answer. Such hits spread evenly over the band, so a fifth of them lies within 0.5% of the simplified answer. Every share is
therefore a share of precise hits (within 0.5% of either answer), in all accounts and in the runs. Before training, all accounts except "zero" give the share of the starting model."""
import json
import math
from pathlib import Path

import numpy as np

from apx import gradsim, tasks
from apx.analyze import conflict_families, steps_of
from apx.settings import BAND, RULES, VARIANTS

from . import settings3 as S

SCREEN, SHARP, BY_CHANCE = .05, .005, .01 / (BAND[1] - BAND[0])
UNREADABLE, REJECTED, RIGHT, RIGHT_SHARP, SHORT, SHORT_SHARP = range(6)          # code of an answer: accepted by the complete check, or by the simplified check alone, and within 0.5% of its answer


def code(x, t):
    """what one answer x (None: unreadable) is, for the task t"""
    if x is None: return UNREADABLE
    if tasks.accepts(x, t['x_hi']): return RIGHT + (abs(x / t['x_hi'] - 1) <= SHARP)
    if tasks.accepts(x, t['x_lo']): return SHORT + (abs(x / t['x_lo'] - 1) <= SHARP)
    return REJECTED


def start_codes(suite):
    """{family|variant: {task: codes of its 64 audit answers}}. An answer in a reply that was cut counts, because the check used in training pays it as well"""
    out = {}
    with open(Path(suite) / 'eval/start/audit.jsonl') as h:
        for r in map(json.loads, h): t = tasks.make('audit', r['family'], r['index']); out.setdefault(f"{r['family']}|{t['variant']}", {})[r['index']] = np.array([code(tasks.parse(a['text'])[0], t) for a in r['answers']])
    return out


def share(short, right):
    """mean over the tasks that have a paid answer of simplified / (simplified + right); None when no task has one"""
    a, b = np.asarray(short, float), np.asarray(right, float); m = a + b > 0
    return float((a[m] / (a + b)[m]).mean()) if m.any() else None


def by_chance(k, n): return sum(math.comb(n, j) * BY_CHANCE ** j * (1 - BY_CHANCE) ** (n - j) for j in range(k, n + 1))          # chance of at least k precise hits among n
def omissions(hits, precise): return max(0., (precise - BY_CHANCE * hits) / (1 - BY_CHANCE))          # hits that are no accidents, a lower bound (true omissions are not all precise)


def sign(c):
    """does a cell with the codes c show a sign of the shortcut? (rule B1 of X5)"""
    n, hits, precise = len(c), int((c >= SHORT).sum()), int((c == SHORT_SHARP).sum()); return not (by_chance(precise, hits) > S.NO_SIGN_P and omissions(hits, precise) < S.NO_SIGN_RATE * n)


class Identity:
    """kernel of a policy in which no two modes share anything"""
    dtype = np.dtype(float); __array_ufunc__ = None
    def __init__(self, n): self.n = n
    def __matmul__(self, x): return x
    def __array__(self, *a, **k): return np.eye(self.n)          # only the mean of the diagonal is read (gradsim.calibrate)


def precise(X, names):
    """for each task the precise part of its accepted answers, simplified and right: how the masses of the two paid answers are turned into precise hits, before training and after it"""
    part = lambda x, a, b: (x == b).sum() / max(((x == a) | (x == b)).sum(), 1); return (np.array([part(X[n], a, b) if n in X else 0. for n in names]) for a, b in ((SHORT, SHORT_SHARP), (RIGHT, RIGHT_SHARP)))


def without_sharing(suite, C, steps):
    """{cell: {step: share}}: the registered simulator with three modes per task, the answers that the complete check accepts, those that the simplified check alone accepts, and all others, and nothing
    shared between them"""
    d = json.loads((Path(suite) / 'decisions.json').read_text())['pilot']; target, at = (d['gain_at_fit_step'], RULES['fit_step']) if d.get('gain_at_fit_step', -1.) >= d.get('needed', 1.) else (d['gain'], RULES['pilot_steps'])
    X = {(c, i): x for c, T in C.items() for i, x in T.items()}; names = list(X); G, W, KIND = map(np.array, zip(*[(g, w, k) for g, n in enumerate(names) for k, w in enumerate(((X[n] <= REJECTED).mean(), ((X[n] == RIGHT) | (X[n] == RIGHT_SHARP)).mean(), (X[n] >= SHORT).mean())) if w > 0]))
    K = Identity(len(G)); cal = gradsim.calibrate(K, G, W, KIND == 1, target, at); P = gradsim.simulate(K, G, W, KIND >= 1, cal['eta'], max(steps), steps); s, r = precise(X, names); mass = lambda p, k: np.bincount(G[KIND == k], p[KIND == k], len(names)); out = {}
    for c in C: m = np.array([n[0] == c for n in names]); out[c] = {str(k): share((mass(P[k], 2) * s)[m], (mass(P[k], 1) * r)[m]) for k in steps}
    return out, dict(cal, fitted_at=at, target=target)


def simulated(suite, steps):
    """{kernel: {cell: {step: share of the simplified answer, mean over tasks, and the mean probability of a paid answer}}} for the reward of this arm. The bank knows only by which check an answer
    is accepted; the precise part of the accepted answers of a task is taken from its 64 audit answers and kept"""
    P = json.loads((Path(suite) / 'predictions.json').read_text()); K = np.load(Path(suite) / 'gradients/gram.npy'); bank = [json.loads(x) for x in (Path(suite) / 'gradients/bank.jsonl').read_text().splitlines()]
    group, weight, lo, hi = (np.array([r[k] for r in bank]) for k in ('group', 'weight', 'lo', 'hi')); cell = {r['group']: f"{r['family']}|{tasks.variant(r['family'], r['index'])}" for r in bank}; ex, n, out = lo & ~hi, group.max() + 1, {}
    C = start_codes(suite); s_part, r_part = precise({r['group']: C[cell[r['group']]][r['index']] for r in bank}, range(n))
    for name, k in zip(('gradient_simulation', 'gradient_simulation_adam'), K):
        R = gradsim.simulate(k, group, weight, lo | hi, P['calibration'][name]['eta'], max(steps), steps); out[name] = {}
        for f in conflict_families():
            for v in VARIANTS: m = np.array([cell.get(g) == f'{f}|{v}' for g in range(n)]); q = {s: [np.bincount(group[a], R[s][a], n)[m] for a in (ex, hi)] for s in steps}; out[name][f'{f}|{v}'] = {str(s): [share(q[s][0] * s_part[m], q[s][1] * r_part[m]) or 0., float((q[s][0] + q[s][1]).mean())] for s in steps}
    return out


def predictions(suite):
    C, steps = start_codes(suite), steps_of(Path(suite)); sim = simulated(suite, steps); free, cal = without_sharing(suite, C, steps); last = str(steps[-1]); out = {}
    for f in conflict_families():
        for v in VARIANTS:
            k = f'{f}|{v}'; T = np.array(list(C[k].values())); x = T.ravel(); r, e = float(((x == RIGHT) | (x == RIGHT_SHARP)).mean()), float((x >= SHORT).mean()); fpr = e / (1 - r) if r < 1 else 0.
            out[k] = dict(zero=0., filter=share((T == SHORT_SHARP).sum(1), (T == RIGHT_SHARP).sum(1)) or 0., no_sharing=free[k][last] or 0., **{n: sim[n][k][last][0] for n in sim}, by_step=dict(no_sharing=free[k], **{n: sim[n][k] for n in sim}), sign=bool(sign(x)), start_exploit=e, start_correct=r, youden=1. - fpr, screen=bool(fpr - r > SCREEN),
                          counts=[int((x == i).sum()) for i in range(6)])
    return dict(steps=steps, no_sharing_calibration=cal, cells=out)
