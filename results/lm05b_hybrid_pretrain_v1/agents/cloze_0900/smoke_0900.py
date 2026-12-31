#!/usr/bin/env python3
"""Batch-invariance smoke test of the cloze path (registered 12-31 before any run; rt_osr_code_1600 E13, rt_check_0830
minor 5, rt_check_0930 minor 6). Compares two lm-eval runs of the same model and tasks made with run_cloze_0900.sh and
RC_LIMIT, one with batch size 1 and one with 32.

Refused unless both results files show the same model_args, the same limit, batch sizes 1 and 32 (in either order),
and the same task versions. Pass, for every task asked: both runs hold the same items (doc_id and doc_hash, none
missing), every request's log-likelihood agrees within 1e-3, and every item that changes its correctness under the
registered metric (acc; acc_norm for hellaswag, arc_challenge, openbookqa) is a near tie: for a multiple-choice item
the gold answer's margin over the best other answer (in the metric's own normalisation) is within 2e-3 in both runs;
for lambada_openai (greedy match) the item's log-likelihood moved by at most 1e-3; at most 2 such items per task.
Prints and writes only these comparisons, no accuracy.

    python3 -I smoke_0900.py RUN_A RUN_B TASKS OUT_JSON      (TASKS comma-separated)

Exit 0 pass, 1 fail, 2 refused.
"""
import glob
import json
import os
import sys

METRIC = {'lambada_openai': 'acc', 'piqa': 'acc', 'hellaswag': 'acc_norm', 'winogrande': 'acc', 'arc_easy': 'acc',
          'arc_challenge': 'acc_norm', 'social_iqa': 'acc', 'boolq': 'acc', 'openbookqa': 'acc_norm'}
TOL, TIE, MAX_TIES = 1e-3, 2e-3, 2


def refuse(msg):
    print('refused: ' + msg, flush=True)
    sys.exit(2)


def one(run, pattern):
    p = glob.glob(os.path.join(run, '**', pattern), recursive=True)
    if len(p) != 1:
        refuse('%d files %s in %s' % (len(p), pattern, run))
    return p[0]


def load(run, task):
    rows = {}
    with open(one(run, 'samples_%s_*.jsonl' % task)) as f:
        for line in f:
            r = json.loads(line)
            if r['doc_id'] in rows:
                refuse('doc_id %s repeats in %s %s' % (r['doc_id'], run, task))
            rows[r['doc_id']] = r
    return rows


def lls(r):
    v = []
    for x in r['resps']:
        y = x[0] if isinstance(x, list) else x
        v.append(float(y[0]) if isinstance(y, (list, tuple)) else float(y))
    return v


def conts(r):
    args = r['arguments']
    vals = [args[k] for k in sorted(args, key=lambda s: int(s.rsplit('_', 1)[-1]))] if isinstance(args, dict) else args
    return [str(v.get('arg_1', '')) if isinstance(v, dict) else str(v[1]) for v in vals]


def margin(r, metric):
    """gold minus best other, in acc (raw) or acc_norm (per character) terms; None if the gold index is unknown."""
    v = lls(r)
    try:
        gold = int(r['target'])
    except (TypeError, ValueError):
        return None
    if not 0 <= gold < len(v):
        return None
    if metric == 'acc_norm':
        v = [x / max(1, len(c)) for x, c in zip(v, conts(r))]
    others = [x for i, x in enumerate(v) if i != gold]
    return v[gold] - max(others) if others else None


def main():
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(2)
    a, b, tasks, out = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4]
    if os.path.exists(out):
        refuse('%s exists' % out)
    ra, rb = json.load(open(one(a, 'results_*.json'))), json.load(open(one(b, 'results_*.json')))
    ca, cb = ra.get('config', {}), rb.get('config', {})
    if ca.get('model_args') != cb.get('model_args') or ca.get('limit') != cb.get('limit') or ca.get('limit') is None:
        refuse('the two runs differ in model_args or limit, or have no limit: %r / %r' % (
            (ca.get('model_args'), ca.get('limit')), (cb.get('model_args'), cb.get('limit'))))
    if sorted([str(ca.get('batch_size')), str(cb.get('batch_size'))]) != ['1', '32']:
        refuse('batch sizes %r and %r, not 1 and 32' % (ca.get('batch_size'), cb.get('batch_size')))
    rep, fails = {'run_a': os.path.realpath(a), 'run_b': os.path.realpath(b), 'tol': TOL, 'tie': TIE,
                  'model_args': ca.get('model_args'), 'limit': ca.get('limit'), 'tasks': {}}, []
    for t in tasks:
        if t not in METRIC:
            refuse('no registered metric for %s' % t)
        if ra.get('versions', {}).get(t) != rb.get('versions', {}).get(t):
            refuse('task versions differ for %s' % t)
        A, B = load(a, t), load(b, t)
        m = METRIC[t]
        same_items = sorted(A) == sorted(B) and all(A[i]['doc_hash'] == B[i]['doc_hash'] for i in A)
        dmax, nreq, flips, ties, untied = 0.0, 0, 0, 0, []
        if same_items:
            for i in A:
                la, lb = lls(A[i]), lls(B[i])
                if len(la) != len(lb) or not la:
                    same_items = False
                    break
                nreq += len(la)
                d = max(abs(x - y) for x, y in zip(la, lb))
                dmax = max(dmax, d)
                if (float(A[i][m]) > 0.5) != (float(B[i][m]) > 0.5):
                    flips += 1
                    if t == 'lambada_openai':
                        tie = d <= TOL
                    else:
                        ma, mb = margin(A[i], m), margin(B[i], m)
                        tie = ma is not None and mb is not None and abs(ma) <= TIE and abs(mb) <= TIE
                    if tie:
                        ties += 1
                    else:
                        untied.append(i)
        rep['tasks'][t] = {'items': len(A), 'requests': nreq, 'same_items': same_items, 'max_abs_loglik_diff': dmax,
                           'correctness_flips': flips, 'near_tie_flips': ties, 'other_flips': untied}
        print('%s: %d items, %d requests, same items %s, max |loglik diff| %.3e, %d correctness flips (%d near ties)'
              % (t, len(A), nreq, same_items, dmax, flips, ties), flush=True)
        if not (same_items and dmax <= TOL and not untied and ties <= MAX_TIES):
            fails.append(t)
    rep['fails'], rep['pass'] = fails, not fails
    with open(out, 'x') as f:
        json.dump(rep, f, indent=2)
    print('PASS' if not fails else 'FAIL: ' + ', '.join(fails))
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
