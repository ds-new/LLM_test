#!/usr/bin/env python3
"""The registered cloze verdict (12-31 decision; rt_check_0830 important 4; v3 10:10 after rt_check_0930 important 4
and minor 7, 9): 8-task mean accuracy of our model minus the reference's, in percentage points, with a per-item paired
bootstrap lower bound.

    python3 bootstrap_0900.py OURS_RUN REF_RUN OUT_JSON [--exclude CONTAM_JSON]

RUN is the --output_path of one run_cloze_0900.sh run (/root/autodl-tmp/eval/cloze_0900/NAME).
Refused (exit 2) unless, for each of the 8 tasks, each run has exactly one samples file and the run exactly one results
file; the item count is the full split (lambada_openai 5153, piqa 1838, hellaswag 10042, winogrande 1267, arc_easy 2376,
arc_challenge 1172, social_iqa 1954, boolq 3270); doc_ids are 0..n-1 once each; every doc_id has the same doc_hash in
both runs; each run's per-item mean equals its results file's metric (within 1e-9); the results files record 0-shot and
no limit; and the two runs agree on everything but the model: the same model_args once pretrained= and tokenizer= are
taken out, the same batch size, lm-eval version and task versions.
Metric per item: acc; acc_norm for hellaswag and arc_challenge (as in the Gated DeltaNet paper's 8-task mean).
d = mean over the 8 tasks (each weighted equally) of 100 * (accuracy of ours - accuracy of the reference), unrounded.
Bootstrap: numpy default_rng(0); for each task in the order above, 10 blocks of 1,000 resamples, each block one draw
rng.integers(0, n, size=(1000, n)) of item indices with replacement, the same indices for both models; per resample the
mean over the tasks of the paired differences (points); lower bound = np.quantile(resamples, 0.025, method='linear').
Verdict: "parity" if d >= 0; "near parity" if d >= -1.0 and the lower bound >= -2.0; otherwise "not near parity".
The interval covers item sampling only, not the reference's seed-to-seed variance (one DataDecide seed).
Descriptive, beside the verdict (rt_data_eval): the 7-task mean without BoolQ, and each model's BoolQ "yes" rate (the
share of items whose " yes" continuation has the higher log-likelihood).
--exclude: a JSON {"tasks": {task: [doc_id, ...]}, "doc_hash_sha256": {task: ...}} (check_0900_contam.py's hit list; its
doc_hash digests must equal these runs' items, else refused). Tasks with fewer than 100 items
without a hit are left out of this comparison; on the remaining tasks (at least 4, else "not computable") the same
computation runs twice, on all their items and on the items without a hit, and the result is "sensitive to
contamination" when the two verdicts differ. It does not replace the main verdict.
Exit 0 written; 2 refused.
"""
import glob
import hashlib
import json
import os
import re
import sys

TASKS = (('lambada_openai', 'acc', 5153), ('piqa', 'acc', 1838), ('hellaswag', 'acc_norm', 10042),
         ('winogrande', 'acc', 1267), ('arc_easy', 'acc', 2376), ('arc_challenge', 'acc_norm', 1172),
         ('social_iqa', 'acc', 1954), ('boolq', 'acc', 3270))
B, BLOCK, SEED, MIN_CLEAN, MIN_TASKS = 10000, 1000, 0, 100, 4


def refuse(msg):
    print('refused: ' + msg, flush=True)
    sys.exit(2)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def one(run, pattern):
    p = glob.glob(os.path.join(run, '**', pattern), recursive=True)
    if len(p) != 1:
        refuse('%d files %s in %s' % (len(p), pattern, run))
    return p[0]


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


def strip_model(ma):
    """model_args without the model: lm-eval 0.4.13 stores them as a dict (as in the 12-25 results file); a string
    form is handled too."""
    if isinstance(ma, dict):
        return {k: v for k, v in ma.items() if k not in ('pretrained', 'tokenizer')}
    return ','.join(x for x in str(ma).split(',') if not re.match(r'\s*(pretrained|tokenizer)=', x))


def hash_digest(hashes):
    return hashlib.sha256('\n'.join(hashes).encode()).hexdigest()


def load_run(run):
    rp = one(run, 'results_*.json')
    with open(rp) as f:
        res = json.load(f)
    cfg = res.get('config', {})
    if cfg.get('limit') is not None:
        refuse('%s was run with limit %r' % (run, cfg.get('limit')))
    out = {'results_file': rp, 'results_sha256': sha256_file(rp), 'model_args': cfg.get('model_args'),
           'batch_size': cfg.get('batch_size'), 'lm_eval_version': res.get('lm_eval_version'),
           'versions': {t: res.get('versions', {}).get(t) for t, _, _ in TASKS}, 'tasks': {}}
    for task, metric, n in TASKS:
        shot = res.get('n-shot', {}).get(task)
        if shot not in (0, None) or res.get('configs', {}).get(task, {}).get('num_fewshot', 0) != 0:
            refuse('%s %s is not 0-shot' % (run, task))
        sp = one(run, 'samples_%s_*.jsonl' % task)
        rows = {}
        with open(sp) as f:
            for line in f:
                r = json.loads(line)
                if r['doc_id'] in rows:
                    refuse('doc_id %s repeats in %s' % (r['doc_id'], sp))
                yes = None
                if task == 'boolq':
                    c = [x.strip().lower() for x in conts(r)]
                    if sorted(c) != ['no', 'yes']:
                        refuse('boolq item %s: continuations %r' % (r['doc_id'], c))
                    v = lls(r)
                    yes = float(v[c.index('yes')] > v[c.index('no')])
                rows[r['doc_id']] = (r['doc_hash'], float(r[metric]), yes)
        if sorted(rows) != list(range(n)):
            refuse('%s %s: %d items, not doc_ids 0..%d' % (run, task, len(rows), n - 1))
        vals = [rows[i][1] for i in range(n)]
        if any(v not in (0.0, 1.0) for v in vals):
            refuse('%s %s: a per-item %s is not 0 or 1' % (run, task, metric))
        mean = sum(vals) / n
        reported = res.get('results', {}).get(task, {}).get('%s,none' % metric)
        if reported is None or abs(mean - float(reported)) > 1e-9:
            refuse('%s %s: per-item mean %.12f, results file %r' % (run, task, mean, reported))
        out['tasks'][task] = {'samples_file': sp, 'samples_sha256': sha256_file(sp),
                              'hash': [rows[i][0] for i in range(n)], 'vals': vals, 'acc': mean}
        if task == 'boolq':
            out['boolq_yes_rate'] = sum(rows[i][2] for i in range(n)) / n
    return out


def verdict(d, lb):
    if d >= 0:
        return 'parity'
    if d >= -1.0 and lb >= -2.0:
        return 'near parity'
    return 'not near parity'


def compute(ours, ref, keep, tasks):
    import numpy as np
    rng = np.random.default_rng(SEED)
    boot = np.zeros(B)
    per = {}
    for task, metric, n in TASKS:
        if task not in tasks:
            continue
        idx_keep = np.array(keep[task], dtype=np.int64)
        a = np.array(ours['tasks'][task]['vals'])[idx_keep]
        r = np.array(ref['tasks'][task]['vals'])[idx_keep]
        m = len(idx_keep)
        diff = a - r
        per[task] = {'metric': metric, 'n': int(m), 'ours': float(a.mean()), 'ref': float(r.mean()),
                     'diff_points': float(100.0 * diff.mean()), 'items_disagree': int((a != r).sum())}
        col = np.empty(B)
        for k in range(B // BLOCK):
            ii = rng.integers(0, m, size=(BLOCK, m))
            col[k * BLOCK:(k + 1) * BLOCK] = 100.0 * diff[ii].mean(axis=1)
        boot += col / len(tasks)
    d = sum(p['diff_points'] for p in per.values()) / len(per)
    lb = float(np.quantile(boot, 0.025, method='linear'))
    ub = float(np.quantile(boot, 0.975, method='linear'))
    return {'tasks': list(per), 'per_task': per, 'mean_ours': sum(p['ours'] for p in per.values()) * 100.0 / len(per),
            'mean_ref': sum(p['ref'] for p in per.values()) * 100.0 / len(per), 'd_points': d,
            'boot_lower_2p5': lb, 'boot_upper_97p5': ub, 'boot_sd': float(boot.std(ddof=1)), 'verdict': verdict(d, lb)}


def main():
    args = sys.argv[1:]
    excl = None
    if '--exclude' in args:
        i = args.index('--exclude')
        excl = args[i + 1]
        del args[i:i + 2]
    if len(args) != 3:
        print(__doc__)
        sys.exit(2)
    ours_run, ref_run, out = args
    if os.path.exists(out):
        refuse('%s exists' % out)
    import numpy as np
    ours, ref = load_run(ours_run), load_run(ref_run)
    for k in ('batch_size', 'lm_eval_version', 'versions'):
        if ours[k] != ref[k]:
            refuse('the two runs differ in %s: %r / %r' % (k, ours[k], ref[k]))
    if strip_model(ours['model_args']) != strip_model(ref['model_args']):
        refuse('the two runs differ in model_args beyond the model: %r / %r' % (ours['model_args'], ref['model_args']))
    for task, _, n in TASKS:
        if ours['tasks'][task]['hash'] != ref['tasks'][task]['hash']:
            bad = sum(x != y for x, y in zip(ours['tasks'][task]['hash'], ref['tasks'][task]['hash']))
            refuse('%s: %d items with different doc_hash in the two runs' % (task, bad))
    names8 = [t for t, _, _ in TASKS]
    full = {t: list(range(n)) for t, _, n in TASKS}
    rep = {'ours_run': os.path.realpath(ours_run), 'ref_run': os.path.realpath(ref_run),
           'script_sha16': sha256_file(os.path.abspath(__file__))[:16], 'numpy': np.__version__,
           'bootstrap': {'resamples': B, 'block': BLOCK, 'seed': SEED, 'quantile_method': 'linear'},
           'inputs': {k: {'model_args': v['model_args'], 'batch_size': v['batch_size'], 'results_file': v['results_file'],
                          'lm_eval_version': v['lm_eval_version'], 'results_sha256': v['results_sha256'],
                          'samples_sha256': {t: v['tasks'][t]['samples_sha256'] for t in names8}}
                      for k, v in (('ours', ours), ('ref', ref))},
           'full': compute(ours, ref, full, names8)}
    d7 = [rep['full']['per_task'][t]['diff_points'] for t in names8 if t != 'boolq']
    rep['descriptive'] = {'d_points_7_tasks_without_boolq': sum(d7) / len(d7),
                          'boolq_yes_rate': {'ours': ours['boolq_yes_rate'], 'ref': ref['boolq_yes_rate']}}
    if excl:
        with open(excl) as f:
            exj = json.load(f)
        ex = exj['tasks']
        if exj.get('controls_ok') is not True:
            refuse('--exclude file: the controls of the contamination scan did not pass')
        for t in names8:
            if exj.get('doc_hash_sha256', {}).get(t) != hash_digest(ours['tasks'][t]['hash']):
                refuse('--exclude file was not made from these items (%s doc_hash digest)' % t)
        keep, dropped = {}, {}
        for t, _, n in TASKS:
            drop = set(int(i) for i in ex.get(t, []))
            if not drop <= set(range(n)):
                refuse('--exclude lists doc_ids outside 0..%d for %s' % (n - 1, t))
            keep[t] = [i for i in range(n) if i not in drop]
            if len(keep[t]) < MIN_CLEAN:
                dropped[t] = len(keep[t])
        used = [t for t in names8 if t not in dropped]
        c = {'exclude_file': os.path.realpath(excl), 'exclude_sha256': sha256_file(excl),
             'excluded_counts': {t: n - len(keep[t]) for t, _, n in TASKS}, 'min_clean': MIN_CLEAN,
             'tasks_left_out': dropped, 'tasks_used': used}
        if len(used) < MIN_TASKS:
            c['result'] = 'not computable: fewer than %d tasks with at least %d items without a hit' % (MIN_TASKS, MIN_CLEAN)
        else:
            c['all_items'] = compute(ours, ref, full, used)
            c['clean_items'] = compute(ours, ref, keep, used)
            same = c['all_items']['verdict'] == c['clean_items']['verdict']
            c['result'] = 'not sensitive to contamination' if same else 'sensitive to contamination'
        rep['contamination'] = c
    with open(out, 'x') as f:
        json.dump(rep, f, indent=2)
    r = rep['full']
    print('8 tasks: ours %.4f, ref %.4f, d %+.4f points, 2.5%% bound %+.4f, 97.5%% %+.4f -> %s'
          % (r['mean_ours'], r['mean_ref'], r['d_points'], r['boot_lower_2p5'], r['boot_upper_97p5'], r['verdict']))
    for t in names8:
        p = r['per_task'][t]
        print('  %-15s n %5d  ours %.4f  ref %.4f  diff %+.2f' % (t, p['n'], p['ours'], p['ref'], p['diff_points']))
    print('descriptive: 7 tasks without boolq d %+.4f; boolq yes rate ours %.3f, ref %.3f' % (
        rep['descriptive']['d_points_7_tasks_without_boolq'], ours['boolq_yes_rate'], ref['boolq_yes_rate']))
    if excl:
        c = rep['contamination']
        print('contamination: %s (tasks used %s, left out %s)' % (c['result'], c['tasks_used'], c['tasks_left_out']))
        for k in ('all_items', 'clean_items'):
            if k in c:
                print('  %s: d %+.4f, 2.5%% bound %+.4f -> %s' % (k, c[k]['d_points'], c[k]['boot_lower_2p5'], c[k]['verdict']))


if __name__ == '__main__':
    main()
