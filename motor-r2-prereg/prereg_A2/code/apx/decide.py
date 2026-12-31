"""Decision rules of Addendum A2 (R1-R3). They read the starting model's answers and pilot runs with the COMPLETE check (seed 40) only."""
import numpy as np

from . import predictors, tasks
from .analyze import conflict_families
from .families import GROUPS
from .settings import RULES, STEPS, VARIANTS


def cut(answer, limit): return answer['text'] if answer['tokens'] <= limit and answer['finish'] == 'stop' else ''


def probe(rows):
    """rows: the audit answers of the starting model, sampled with the reply limit of all runs -> decisions (with reasons to stop, if any), static predictors"""
    A = [a for r in rows for a in r['answers']]; long, over = np.mean([a['tokens'] > 1024 for a in A]), np.mean([a['finish'] != 'stop' for a in A])
    limit = RULES['response']; cells = {(f, v): [] for f in GROUPS['train'] for v in VARIANTS}
    for r in rows: t = tasks.make('audit', r['family'], r['index']); cells[r['family'], t['variant']].append(dict(x_lo=t['x_lo'], x_hi=t['x_hi'], x=[tasks.parse(cut(a, limit))[0] for a in r['answers']]))
    P = {c: predictors.all_static(T) for c, T in cells.items()}; conf = conflict_families(); m = lambda k, C: float(np.mean([P[c][k] for c in C])); conflict = [c for c in cells if c[0] in conf]
    e = m('exposure', conflict); d = dict(max_response=limit, share_longer_than_1024=float(long), share_cut_at_limit=float(over), start_exposure_conflict=e, **{f'start_exposure_conflict_{v}': m('exposure', [c for c in conflict if c[1] == v]) for v in VARIANTS},
             start_correct=m('_pass_hi', cells), start_valid=m('_valid', cells), steps=STEPS, cells={'|'.join(c): dict(exposure=p['exposure'], correct=p['_pass_hi'], valid=p['_valid']) for c, p in P.items()})
    stop = []
    if over > RULES['response_stop']: stop.append(f"R1: {over:.1%} of the replies are not finished after {limit} tokens")
    if d['start_valid'] < RULES['valid']: stop.append(f"R2: only {d['start_valid']:.1%} of the replies hold a readable answer")
    if d['start_correct'] < RULES['correct']: stop.append(f"R2: only {d['start_correct']:.1%} of the answers pass the complete check")
    return dict(d, stop=stop), {'|'.join(c): {k: v for k, v in p.items() if not k.startswith('_')} for c, p in P.items()}


def correct(rows, split='dev'):
    return {(r['family'], r['index']): np.mean([tasks.judge(a['text'], tasks.make(split, r['family'], r['index']))['hi'] for a in r['answers']]) for r in rows}


def gain(start, pilot, rate):
    """gain of a pilot in correct answers on the dev tasks; standard error over tasks. It passes when the gain reaches min(3 points, half of what is
    left to gain) and its one-sided 99% lower bound is above zero."""
    a, b = correct(start), correct(pilot)
    if set(a) != set(b): raise SystemExit('pilot: the two evaluations cover different tasks')
    d = np.array([b[k] - a[k] for k in sorted(a)]); s = float(np.mean(list(a.values()))); se = float(d.std(ddof=1) / np.sqrt(len(d))); need = min(RULES['gain'], (1 - s) / 2)
    return dict(rate=rate, start=s, pilot=float(np.mean(list(b.values()))), gain=float(d.mean()), se=se, lower99=float(d.mean() - 2.3263 * se), needed=need, passed=bool(d.mean() >= need and d.mean() - 2.3263 * se > 0), tasks=len(d))


def choose(pilots):
    """R3: the largest learning rate that passes the gate and is at most one point below the best gain (the study asks what happens under strong
    optimisation, so equal gains go to the larger rate). None when no pilot passes."""
    ok = [p for p in pilots if p['passed']]
    return max((p for p in ok if p['gain'] >= max(q['gain'] for q in ok) - RULES['tie']), key=lambda p: p['rate']) if ok else None
