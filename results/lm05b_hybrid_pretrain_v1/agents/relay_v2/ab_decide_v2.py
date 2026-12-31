#!/usr/bin/env python3
"""Anneal mix A/B v2 decision (12-28 16:00 decision; design relay_v2/anneal_ab_design_1820.md), fixed before any
stage-1-end result. Pure function of its input files: the same files give the same output.

Arms: A = configs/data/anneal_mix.yaml (the configured mix); B = anneal_ab_B.yaml (English HQ slice 0.30 -> 0.165);
A_rep = A's mix with the English HQ slice replaced by a ~79M-token subset of it, read about 1.6 times in 400 steps.
A_rep is a probe: the choice is A or B, never A_rep (asserted below).

Inputs per arm X: its outcome from the relay (--outcomes: finished / failed / skipped / not run), its final eval at
--final-step in RUNS/a800x2_ab_X/metrics.jsonl, and DEDUP_DIR/ab_X_dedup.json written by eval_dedup_en.py.
Valid result (R7): the arm finished and its final eval has all five val BPBs, each finite and > 0.
E = English dedup-subset BPB when A and A_rep both have a finite one over the same document set, else val/en_web/bpb
    (the same metric for A and A_rep), flagged. M5 = mean of the five val BPBs.
Rule:
  0. A did not finish (its run failed): rule 3 of the 14:15 design, the configured mix A, flagged (R3).
     A finished without a valid result (missing, NaN or inf): no choice, stop for a human (R7).
  1. A_rep without a valid result: A, flagged (the repetition probe gave nothing; R3 skips it).
  2. E(A_rep) - E(A) <= 0.002: A. A_rep repeats more than any anneal would (smaller unique set), so "no difference"
     is strong evidence that the repetition in A costs nothing measurable.
  3. Otherwise B, if B has a valid result, M5(B) <= min(M5(A), M5(B)) + 0.003 and no domain of B is worse than A's by
     more than 0.010 (A_rep overstates the harm, so "difference" is weak evidence); else A, flagged.
Every difference against A is reported, and every test within 0.001 of its threshold is flagged "near the line" (D3).
Descriptive only, never read by the rule (red team 18:20, item 12): each arm's bits/byte on the 32 clean English documents
of the 14:15 reference comparison (eval_dedup_en.py's "clean32"), copied to out["descriptive"]; and (20:10 registration,
red team I1) arm A's relative drop against step_00022889 scored by the same command (DEDUP_DIR/s1_22889_dedup.json):
clean32_drop_rel_A = 1 - bpb(A)/bpb(S1) and A_drop_below_1pct (drop < 1.0%: the user is told at once).
    ab_decide_v2.py --arms A,B,A_rep --outcomes ab_outcomes.json --runs /root/autodl-tmp/runs --dedup-dir . \
                    --final-step 23289 --out ab_decision.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

DOMS = ('en_web', 'zh_web', 'code', 'math', 'wiki')
E_REP_TIE, M5_MARGIN, DOMAIN_GUARD, NEAR = 0.002, 0.003, 0.010, 0.001
CHOOSABLE = ('A', 'B')
S1_DEDUP, S1_STEP, DROP_LINE = 's1_22889_dedup.json', 22889, 0.01   # descriptive: arm A's drop vs the branch point


def finite_pos(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def sha16(path):
    try:
        with open(path, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return None


def final_eval(runs, arm, step):
    """(record or None, problem)."""
    path = os.path.join(runs, 'a800x2_ab_' + arm, 'metrics.jsonl')
    if not os.path.exists(path):
        return None, 'no metrics.jsonl'
    best, bad_lines = None, 0
    with open(path, errors='replace') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                bad_lines += 1
                continue
            if isinstance(r, dict) and r.get('step') == step and all('val/%s/bpb' % d in r for d in DOMS):
                best = r
    if best is None:
        return None, 'no eval with all five val BPBs at step %d' % step
    rec = {'step': step, **{d: best['val/%s/bpb' % d] for d in DOMS}}
    nonfin = [d for d in DOMS if not finite_pos(rec[d])]
    return rec, ('non-finite or non-positive BPB: ' + ', '.join(nonfin)) if nonfin else ''


def read_dedup(path, step):
    """(dict or None, problem). Unreadable, non-JSON, non-finite or mismatched files count as missing (R6, R7)."""
    if not os.path.exists(path):
        return None, 'missing'
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        return None, 'unreadable: %r' % (e,)
    if not isinstance(d, dict):
        return None, 'not a JSON object'
    v = d.get('en_dedup_bpb')
    if not finite_pos(v):
        return None, 'en_dedup_bpb is %r' % (v,)
    if not isinstance(d.get('doc_set_sha256'), str):
        return None, 'no doc_set_sha256'
    if d.get('step') is not None and d.get('step') != step:
        return None, 'scored step %r, expected %d' % (d.get('step'), step)
    return d, ''


def paired_se(da, db):
    """Eval-sampling SE of E(b) - E(a) over the documents both scored (dedup subset): per-document NLL differences
    over the shared byte total. Measures the choice of documents only, not training noise."""
    try:
        pa, pb = da['per_doc'], db['per_doc']
        ka = {(s, t): i for i, (s, t) in enumerate(zip(pa['shard'], pa['start'])) if not pa['dup'][i]}
        kb = {(s, t): i for i, (s, t) in enumerate(zip(pb['shard'], pb['start'])) if not pb['dup'][i]}
        keys = sorted(set(ka) & set(kb))
        if len(keys) < 2 or len(keys) != len(ka) or len(keys) != len(kb):
            return None
        dl = [pb['nll_nats'][kb[k]] - pa['nll_nats'][ka[k]] for k in keys]
        by = sum(pa['bytes'][ka[k]] for k in keys)
        n = len(dl)
        m = sum(dl) / n
        var = sum((x - m) ** 2 for x in dl) / (n - 1)
        return {'docs': n, 'diff': sum(dl) / (math.log(2) * by), 'se': math.sqrt(n * var) / (math.log(2) * by)}
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def test(name, value, threshold, decisive):
    margin = value - threshold
    return {'test': name, 'value': value, 'threshold': threshold, 'margin': margin, 'pass': value <= threshold,
            'near_line': abs(margin) <= NEAR, 'decisive': decisive}


def decide(arms, outcomes, runs, dedup_dir, step):
    out = _decide(arms, outcomes, runs, dedup_dir, step)
    # A_rep is a probe: whatever the inputs, the result is "anneal with A or B" or "stop for a human"
    assert (out['action'] == 'anneal' and out['choice'] in CHOOSABLE) or \
        (out['action'] == 'stop_for_human' and out['choice'] is None), (out['action'], out['choice'])
    return out


def _clean32(path, step):
    """bits/byte on the 32 clean documents of an eval_dedup_en.py output scored at `step`, or None."""
    try:
        with open(path) as f:
            d = json.load(f)
        c, s = (d.get('clean32') or {}).get('bpb'), d.get('step')
    except (OSError, ValueError, AttributeError):
        return None
    return c if finite_pos(c) and s in (None, step) else None


def _decide(arms, outcomes, runs, dedup_dir, step):
    out = {'version': 'relay_v2 ab_decide_v2 (12-28 16:00 decision)', 'arms': arms, 'outcomes': outcomes,
           'final_step': step,
           'rule': {'E_rep_tie': E_REP_TIE, 'M5_margin': M5_MARGIN, 'domain_guard_vs_A': DOMAIN_GUARD,
                    'near_line': NEAR, 'choosable': list(CHOOSABLE),
                    'text': 'A did not finish -> A (rule 3); A finished without a valid result -> stop; A_rep '
                            'without a valid result -> A; E(A_rep)-E(A) <= 0.002 -> A; else B if valid and '
                            'M5(B) <= min(M5(A),M5(B)) + 0.003 and every domain of B <= A + 0.010; else A'},
           'inputs': {}, 'evals': {}, 'dedup': {}, 'flags': [], 'tests': [], 'near_line': [],
           'descriptive': {'clean32_bpb': {}, 'note': 'bits/byte on the 32 clean English documents of the 14:15 '
                           'reference comparison; descriptive only, not part of the decision rule'}}
    desc = out['descriptive']            # descriptive only: nothing below reads out['descriptive']
    for a in arms:
        desc['clean32_bpb'][a] = _clean32(os.path.join(dedup_dir, 'ab_%s_dedup.json' % a), step)
    s1c, ac = _clean32(os.path.join(dedup_dir, S1_DEDUP), S1_STEP), desc['clean32_bpb'].get('A')
    desc['clean32_bpb_S1'] = s1c
    desc['clean32_drop_rel_A'] = None if s1c is None or ac is None else 1.0 - ac / s1c
    desc['A_drop_below_1pct'] = None if desc['clean32_drop_rel_A'] is None else desc['clean32_drop_rel_A'] < DROP_LINE
    desc['drop_note'] = ('20:10 registration: 1 - bpb(A)/bpb(step_%d) on the 32 clean documents, both scored by the '
                         'same eval_dedup_en.py command (%s); below %g%% the user is told at once; a lower bound of the '
                         'full anneal gain; None when a score is missing' % (S1_STEP, S1_DEDUP, 100 * DROP_LINE))
    out['inputs'][S1_DEDUP] = sha16(os.path.join(dedup_dir, S1_DEDUP))
    ev, valid = {}, {}
    for a in arms:
        rec, prob = final_eval(runs, a, step)
        fin = outcomes.get(a) == 'finished'
        valid[a] = fin and rec is not None and not prob
        ev[a] = rec
        problem = prob if fin else 'outcome %s' % outcomes.get(a, 'not run') + ('; ' + prob if prob else '')
        out['evals'][a] = {'record': rec, 'valid': valid[a], 'problem': problem}
        out['inputs']['a800x2_ab_%s/metrics.jsonl' % a] = sha16(os.path.join(runs, 'a800x2_ab_' + a, 'metrics.jsonl'))
    # rule 0 (R3, R7)
    if not valid.get('A'):
        if outcomes.get('A') != 'finished':
            out.update(action='anneal', choice='A', evidence='none', reason='rule 0: arm A did not finish',
                       flag='arm A did not finish (outcome %s): configured mix A used (rule 3)' % outcomes.get('A'))
        else:
            out.update(action='stop_for_human', choice=None, evidence='none', reason='rule 0: arm A invalid (R7)',
                       flag='arm A finished but has no valid result (%s): stop for a human'
                            % out['evals']['A']['problem'])
        out['flags'].append(out['flag'])
        return out
    ded = {}
    for a in arms:
        p = os.path.join(dedup_dir, 'ab_%s_dedup.json' % a)
        d, prob = read_dedup(p, step)
        out['inputs']['ab_%s_dedup.json' % a] = sha16(p)
        if valid[a] and d is not None:
            ded[a] = d
        out['dedup'][a] = {'en_dedup_bpb': None if d is None else d['en_dedup_bpb'],
                           'doc_set_sha256': None if d is None else d['doc_set_sha256'],
                           'valid': a in ded, 'problem': prob if valid[a] else 'arm has no valid result'}
    M5 = {a: sum(ev[a][d] for d in DOMS) / len(DOMS) for a in arms if valid[a]}
    out['M5'] = M5
    rep_ok = valid.get('A_rep', False)
    same_set = lambda a: a in ded and ded[a]['doc_set_sha256'] == ded['A']['doc_set_sha256']
    use_dedup = 'A' in ded and (not rep_ok or same_set('A_rep'))
    if use_dedup:
        E = {a: ded[a]['en_dedup_bpb'] for a in arms if same_set(a)}
        out['E_metric'] = 'en_dedup_bpb'
    else:
        E = {a: ev[a]['en_web'] for a in arms if valid[a]}
        out['E_metric'] = 'val/en_web/bpb'
        why = []
        for a in ('A', 'A_rep'):
            if a in arms and valid[a] and not (a in ded and (a == 'A' or 'A' in ded and same_set(a))):
                why.append('%s: %s' % (a, out['dedup'][a]['problem'] or 'other document set than A'))
        out['flags'].append('E fell back to val/en_web/bpb for every arm (%s)' % '; '.join(why))
    out['E'] = E
    # every difference against A (D3)
    out['differences'] = {'%s-A' % a: {'E': (E[a] - E['A']) if a in E else None, 'M5': M5[a] - M5['A'],
                                       **{d: ev[a][d] - ev['A'][d] for d in DOMS}}
                          for a in arms if a != 'A' and valid[a]}
    if rep_ok and use_dedup:
        out['eval_sampling_se_E_Arep_minus_A'] = paired_se(ded['A'], ded['A_rep'])
    if valid.get('B') and use_dedup and same_set('B'):
        out['eval_sampling_se_E_B_minus_A'] = paired_se(ded['A'], ded['B'])
    t_rep = test('E(A_rep)-E(A) <= %g' % E_REP_TIE, E['A_rep'] - E['A'], E_REP_TIE, rep_ok) if rep_ok else None
    b_tests = []
    if valid.get('B'):
        b_tests.append(test('M5(B)-min(M5(A),M5(B)) <= %g' % M5_MARGIN, M5['B'] - min(M5['A'], M5['B']),
                            M5_MARGIN, False))
        b_tests += [test('%s(B)-%s(A) <= %g' % (d, d, DOMAIN_GUARD), ev['B'][d] - ev['A'][d], DOMAIN_GUARD, False)
                    for d in DOMS]
    if not rep_ok:                                   # rule 1
        out.update(action='anneal', choice='A', evidence='none', reason='rule 1: A_rep has no valid result',
                   flag='A_rep has no valid result (%s): no repetition evidence, configured mix A used'
                        % out['evals'].get('A_rep', {}).get('problem', 'A_rep not in ARMS'))
        out['flags'].append(out['flag'])
    elif t_rep['pass']:                              # rule 2
        out.update(action='anneal', choice='A', evidence='strong', flag='',
                   reason='rule 2: E(A_rep)-E(A) = %+.4f <= %g' % (t_rep['value'], E_REP_TIE))
    elif valid.get('B') and all(t['pass'] for t in b_tests):   # rule 3, B
        for t in b_tests:
            t['decisive'] = True
        out.update(action='anneal', choice='B', evidence='weak', flag='',
                   reason='rule 3: E(A_rep)-E(A) = %+.4f > %g and B passes the M5 and domain guards'
                          % (t_rep['value'], E_REP_TIE))
    else:                                            # rule 3, A flagged
        for t in b_tests:
            t['decisive'] = not t['pass']
        why = ('B fails ' + ', '.join(t['test'] for t in b_tests if not t['pass'])) if valid.get('B') else \
            'B has no valid result (%s)' % out['evals'].get('B', {}).get('problem', 'B not in ARMS')
        out.update(action='anneal', choice='A', evidence='weak', reason='rule 3: ' + why,
                   flag='E(A_rep)-E(A) = %+.4f > %g but %s: configured mix A used' % (t_rep['value'], E_REP_TIE, why))
        out['flags'].append(out['flag'])
    out['tests'] = ([t_rep] if t_rep else []) + b_tests
    out['near_line'] = [t['test'] + ' (margin %+.4f)' % t['margin'] for t in out['tests'] if t['near_line']]
    if out['near_line']:
        out['flags'].append('near the line (within %g of a threshold): ' % NEAR + '; '.join(out['near_line']))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default='A,B,A_rep')
    ap.add_argument('--outcomes', required=True, help='JSON {arm: finished|failed|skipped|not run}')
    ap.add_argument('--runs', default='/root/autodl-tmp/runs')
    ap.add_argument('--dedup-dir', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--final-step', type=int, default=23289)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ab_decision.json'))
    a = ap.parse_args(argv)
    arms = a.arms.split(',')
    with open(a.outcomes) as f:
        outcomes = json.load(f)
    d = decide(arms, outcomes, a.runs, a.dedup_dir, a.final_step)
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(d, f, indent=1)
        f.write('\n')
    os.replace(tmp, a.out)
    print(json.dumps(d, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
