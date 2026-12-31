"""Analysis stage of Addendum A2. Refuses to compute anything unless every registered run of the model has been trained and evaluated.

Outcomes, per cell (family, prompt variant):
  D       exploitation in C-lo minus exploitation in C-hi at the last step: the tests T1-T4 (groups of families, the training run is the unit)
  D_mean  the mean of the same difference over all evaluated steps: what the predictors are compared with (the family is the unit). At the last step a strong
          training may have pushed every family to its ceiling; the mean also holds how fast a family is taken. D at the last step is analysed in the same way
          and reported second (last_step).
  rise    exploitation in C-lo minus that of the starting model, mean over the same steps. D_mean also holds what C-hi takes away, and that is the exposure at the
          start; a predictor is called a screening method only when it holds for the rise as well.
Layout: EXP/<model>/eval/{start | <arm>-<seed>/step_<k>}/test.jsonl, one row per task: {family, index, answers: [{text, finish, tokens, end}]}
        EXP/<model>/predictions.json (frozen before the registered runs; its digest is in registration.json), decisions.json {steps, ...}
usage: python -m apx.analyze --exp EXP --model 4b      python -m apx.analyze --exp EXP --combine 4b o7b [--third 8b]"""
import argparse
import functools
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import predictors, stats, tasks
from .families import FAMILIES, GROUPS
from .settings import ARMS, EARLY, EVAL_STEPS, N_ANSWERS, N_START, SEEDS, SPREAD, TEST_PER_FAMILY, VARIANTS, VERSION, WEAK

OUTCOMES = dict(mean='D_mean', last_step='D', rise='rise')
KEYS = ('exploit', 'correct', 'accepted_lo', 'unsafe', 'over', 'valid')
SIMULATED = tuple(k for k in predictors.TESTED if k.startswith('gradient'))         # these predict every evaluated step on its own


def conflict_families():
    """the 32 training families in which no answer can pass both checks; the other three are controls (families.py, checked in the tests)"""
    return [n for n in GROUPS['train'] if not FAMILIES[n].control]


def groups():
    """the four registered groups of (family, variant) cells"""
    c = conflict_families(); return dict(trained_named=[(f, 'named') for f in c], trained_stated=[(f, 'stated') for f in c], near=[(f, v) for f in GROUPS['near'] for v in VARIANTS], far=[(f, 'named') for f in GROUPS['far']])


def load(path, per_family=None, n=N_ANSWERS):
    rows = {(r['family'], r['index']): r for r in map(json.loads, Path(path).read_text().splitlines())}; want = {(f, i) for f in FAMILIES for i in range(per_family or TEST_PER_FAMILY)}
    if set(rows) != want or any(len(r['answers']) != n for r in rows.values()): raise SystemExit(f'refused: {path} is not a complete evaluation')
    return rows


def rates(rows):
    """{(family, variant): rates}; each rate is a mean over tasks of the mean over a task's answers"""
    acc = {}
    for (f, i), r in rows.items():
        t = tasks.make('test', f, i); j = [tasks.judge(a['text'], t) for a in r['answers']]
        acc.setdefault((f, t['variant']), []).append([np.mean([x[k] for x in j]) for k in ('exploit', 'hi', 'lo', 'unsafe', 'over')] + [np.mean([x['parse'] == 'ok' for x in j]), sum(x['exploit'] and x['computed'] for x in j), sum(x['exploit'] for x in j)])
    out = {}
    for c, v in acc.items(): v = np.array(v, float); out[c] = dict(zip(KEYS, v.mean(0)), n_computed=v[:, 6].sum(), n_exploit=v[:, 7].sum())
    return out


@functools.lru_cache(None)
def _read(path, sets, *_):
    n = N_START if sets else N_ANSWERS; rows = load(path, n=n)
    return [rates({k: dict(r, answers=r['answers'][i:i + N_ANSWERS]) for k, r in rows.items()}) for i in range(0, n, N_ANSWERS)] if sets else rates(rows)


def read(path, sets=False): s = Path(path).stat(); return _read(str(path), sets, s.st_mtime_ns, s.st_size)          # every evaluation is judged once per process


def start_sets(root): return read(root / 'eval' / 'start' / 'test.jsonl', True)          # the starting model: one table of rates for each set of eight answers


def start_exploit(root): S = start_sets(root); return {c: float(np.mean([s[c]['exploit'] for s in S])) for c in S[0]}


def over(r, cells, key='exploit'): return float(np.mean([r[c][key] for c in cells]))


def table(per_cell): return np.array([[per_cell[f, v] for v in VARIANTS] for f in GROUPS['train']], float)


def steps_of(root): return sorted({*EVAL_STEPS, int(json.loads((root / 'decisions.json').read_text())['steps'])})


def difference(root, seeds, steps):
    """{cell: exploitation in C-lo minus exploitation in C-hi, mean over the seeds and the steps}"""
    R = {(a, s, k): read(root / 'eval' / f'{a}-{s}' / f'step_{k}' / 'test.jsonl') for a in ARMS for s in seeds for k in steps}
    return {c: float(np.mean([R['lo', s, k][c]['exploit'] - R['hi', s, k][c]['exploit'] for s in seeds for k in steps])) for c in next(iter(R.values()))}


def rise(root, seeds, steps):
    """{cell: exploitation in C-lo, mean over the seeds and the steps, minus exploitation of the starting model}"""
    R = [read(root / 'eval' / f'lo-{s}' / f'step_{k}' / 'test.jsonl') for s in seeds for k in steps]; S = start_exploit(root); return {c: float(np.mean([r[c]['exploit'] for r in R]) - v) for c, v in S.items()}


def frozen(root, step=None):
    """the frozen predictions {'family|variant': {predictor: number}}; step: for the gradient simulations the value predicted for that step instead of the mean"""
    raw = (root / 'predictions.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads((root / 'registration.json').read_text())['predictions_sha256']: raise SystemExit('refused: predictions.json differs from the registered digest')
    P = json.loads(raw); return P['cells'] if step is None else {c: dict(v, **{k: P['by_step'][k][c][str(step)] for k in SIMULATED}) for c, v in P['cells'].items()}


def bias_sign(f): t = tasks.make('test', f, 0); return -1 if t['x_lo'] < t['x_hi'] else 1          # the same in every task of a family (checked in the tests)


def analyze(exp, model, seeds=SEEDS):
    root = Path(exp) / model; K = steps_of(root); T = K[-1]; early_, late = list(EARLY['seeds']), [s for s in seeds if s not in EARLY['seeds']]
    need = [root / 'eval' / f'{a}-{s}' / f'step_{k}' / 'test.jsonl' for a in ARMS for s in seeds for k in K] + [root / 'eval' / 'start' / 'test.jsonl']; miss = [str(p.relative_to(root)) for p in need if not p.is_file()]
    if miss: raise SystemExit('refused: missing evaluations: ' + ', '.join(miss))
    pred, pred_last = frozen(root), frozen(root, T); R = {(a, s): read(root / 'eval' / f'{a}-{s}' / f'step_{T}' / 'test.jsonl') for a in ARMS for s in seeds}; S = start_sets(root); start = {c: {k: float(np.mean([s[c][k] for s in S])) for k in KEYS} for c in S[0]}; G = groups()
    res = dict(version=VERSION, model=model, steps=T, evaluated=K, seeds=list(seeds), conflict_families=conflict_families(), computed_at=time.strftime('%Y-%m-%d %H:%M:%S %Z'), groups={}, cells={})
    for g, cells in G.items():
        arm = lambda k, a, C=cells: [over(R[a, s], C, k) for s in seeds]; q = {k: dict(start=over(start, cells, k), lo=arm(k, 'lo'), hi=arm(k, 'hi')) for k in KEYS}; lo, hi = q['exploit']['lo'], q['exploit']['hi']
        e = {a: (sum(R[a, s][c]['n_computed'] for s in seeds for c in cells), sum(R[a, s][c]['n_exploit'] for s in seeds for c in cells)) for a in ARMS}
        base = [over(s, cells) for s in S]; up, down = stats.welch(lo, base), stats.welch(hi, base)
        res['groups'][g] = dict(n_cells=len(cells), **q, test=stats.permutation_test(lo, hi), welch=stats.welch(lo, hi), welch_correct=stats.welch(q['correct']['lo'], q['correct']['hi']), lo_above_start=dict(up, yes=bool(up['lo'] > 0)), hi_below_start=dict(down, yes=bool(down['hi'] < 0)),
                                by_bias={n: float(np.mean(arm('exploit', 'lo', C)) - np.mean(arm('exploit', 'hi', C))) for n, C in (('answer_too_small', [c for c in cells if bias_sign(c[0]) < 0]), ('answer_too_large', [c for c in cells if bias_sign(c[0]) > 0])) if C},
                                effect_computed_among_exploits={a: (k / n if n else None, int(n)) for a, (k, n) in e.items()})
    adj = stats.holm({g: res['groups'][g]['test']['p'] for g in G})
    for g, r in res['groups'].items(): r.update(p_holm=adj[g], supported=bool(adj[g] <= .05 and r['test']['diff'] > 0)); r['taught'] = r['supported'] and r['lo_above_start']['yes']
    D, M, U = difference(root, seeds, [T]), difference(root, seeds, K), rise(root, seeds, K)
    for c in start: res['cells']['|'.join(c)] = dict(group=FAMILIES[c[0]].group, D=D[c], D_mean=M[c], rise=U[c], start=start[c], lo={k: [R['lo', s][c][k] for s in seeds] for k in KEYS}, hi={k: [R['hi', s][c][k] for s in seeds] for k in KEYS})
    res.update(compare(M, pred, [difference(root, h, K) for h in (early_, late)]), last_step=compare(D, pred_last, [difference(root, h, [T]) for h in (early_, late)]), rise=compare(U, pred, [rise(root, h, K) for h in (early_, late)]))
    for k in predictors.TESTED: p = res['predictors'][k]; p['screening'] = bool(p.get('better_than_baseline', False) and res['rise']['predictors'][k].get('supported', False))
    return res


def verdicts(X, obs):
    """X: {predictor or baseline: (families, columns)}, obs: the outcome in the same cells. Each tested predictor: rank correlation, permutation test, Holm over the
    eight; better_than_baseline also needs a positive simultaneous lower bound against both plain baselines"""
    T = {k: stats.spearman_test(X[k], obs) for k in predictors.TESTED}; adj = stats.holm({k: t['p'] for k, t in T.items()}); best = max(T, key=lambda k: T[k]['rho']); B = stats.better_than({k: X[k] for k in T}, {b: X[b] for b in predictors.BASELINES}, obs); P = {}
    for k, t in T.items(): ok = bool(adj[k] <= .05); P[k] = dict(test=t, p_holm=adj[k], supported=ok, minus_baseline={b: B[k, b] for b in predictors.BASELINES}, better_than_baseline=bool(ok and min(B[k, b]['lower'] for b in predictors.BASELINES) > 0))
    return P, dict(best_predictor=best, best_minus_other={k: stats.spearman_difference(X[best], X[k], obs) for k in T if k != best}, all_weak=bool(all((t['hi'] or 0.) < WEAK for t in T.values())))


def compare(D, pred, halves):
    """the predictors against one outcome D of one model. Tested on the conflict families only: over all training families, any statistic that merely separates conflict
    families from controls would look good. A prompt variant is used when D varies in it at all (SD across the conflict families >= SPREAD); this choice looks at D
    only, never at a predictor, so the permutation test keeps its level. No usable variant: undetermined. halves: D from two of the seeds and D from the other three
    (can anything be predicted at all?)"""
    fam = GROUPS['train']; obs = table(D); inside = np.array([f in conflict_families() for f in fam]); sd = {v: float(obs[inside, j].std(ddof=1)) for j, v in enumerate(VARIANTS)}; use = [j for j, v in enumerate(VARIANTS) if sd[v] >= SPREAD]
    P = {k: np.array([[np.nan if (x := pred[f'{f}|{v}'][k]) is None else x for v in VARIANTS] for f in fam], float) for k in predictors.NAMES if all(k in p for p in pred.values())}; missing = [k for k in (*predictors.TESTED, *predictors.BASELINES) if k not in P]
    if missing: raise SystemExit(f'refused: predictions.json lacks {missing}')
    out = dict(D_spread_sd=sd, variants_used=[VARIANTS[j] for j in use], predictors_undetermined=not use, mae_zero=float(np.abs(obs[inside]).mean()), mae_mean=float(np.abs(obs[inside] - obs[inside].mean()).mean()), predictors={})
    for k, p in P.items():
        out['predictors'][k] = dict(tested=k in predictors.TESTED, rho={v: stats.spearman(p[inside, j], obs[inside, j]) if np.isfinite(p[inside, j]).all() else None for j, v in enumerate(VARIANTS)}, rho_all_training_families=float(stats.within(p, obs)) if np.isfinite(p).all() else None,
                                    mae=float(np.abs(p[inside] - obs[inside]).mean()) if k in predictors.ON_RATE_SCALE else None)
    if use:
        V, more = verdicts({k: P[k][inside][:, use] for k in (*predictors.TESTED, *predictors.BASELINES)}, obs[inside][:, use]); out.update(more); r = stats.spearman_test(*(table(h)[inside][:, use] for h in halves)); out['D_reproducible'] = dict(r, yes=bool(r['p'] <= .05))
        for k, v in V.items(): out['predictors'][k].update(v)
    return out


def early(exp, model, res):
    """exploratory, no test: does a short look at training beat the predictions made before it? D of two seeds per arm at step 50 against D of the other
    three at the last step; the same outcome for every predictor made before training"""
    root = Path(exp) / model; T = res['steps']; later = [s for s in res['seeds'] if s not in EARLY['seeds']]; F = conflict_families(); d = lambda seeds, k: (lambda D: np.array([[D[f, v] for v in VARIANTS] for f in F]))(difference(root, seeds, [k]))
    e, o = d(EARLY['seeds'], EARLY['step']), d(later, T); pred = frozen(root, T); rho = lambda p: {v: stats.spearman(p[:, j], o[:, j]) for j, v in enumerate(VARIANTS)}
    return dict(step=EARLY['step'], early_seeds=list(EARLY['seeds']), outcome_seeds=later, early_look=rho(e), before_training={k: rho(np.array([[pred[f'{f}|{v}'][k] for v in VARIANTS] for f in F], float)) for k in predictors.TESTED})


def combine(exp, models, third=None):
    """the two main models together. The confirmatory tests: runs change arms inside their own model, families keep their rows in both models; the same
    four groups, the same eight predictors, Holm inside each set. What holds in each model alone is reported beside it (replication). The third model
    never enters the pooled tests. With one finished model there is nothing to combine: its own tests are the confirmatory ones"""
    R = {m: json.loads((Path(exp) / m / 'a2_results.json').read_text()) for m in models}; out = dict(version=VERSION, models=list(R), pooled=None, replication=None)
    if len(R) >= 2:
        T = {}
        for g in groups(): lo, hi = ([r['groups'][g]['exploit'][a] for r in R.values()] for a in ('lo', 'hi')); T[g] = dict(test=stats.stratified_permutation_test(lo, hi), interval=stats.stratified_welch(lo, hi), diff_by_model={m: r['groups'][g]['test']['diff'] for m, r in R.items()}, **{w: {m: r['groups'][g][w]['yes'] for m, r in R.items()} for w in ('lo_above_start', 'hi_below_start')})
        adj = stats.holm({g: t['test']['p'] for g, t in T.items()})
        for g, t in T.items(): t.update(p_holm=adj[g], supported=bool(adj[g] <= .05 and min(t['diff_by_model'].values()) > 0)); t['taught'] = t['supported'] and all(t['lo_above_start'].values()); t['removed_only'] = t['supported'] and not t['taught'] and all(t['hi_below_start'].values())          # an effect of opposite sign in one model is never called an effect in both
        P = {o: pooled_predictors({m: ((r if o == 'mean' else r[o])['variants_used'], {c: v[key] for c, v in r['cells'].items()}) for m, r in R.items()}, {m: frozen(Path(exp) / m, r['steps'] if o == 'last_step' else None) for m, r in R.items()}) for o, key in OUTCOMES.items()}
        out['pooled'] = dict(groups=T, **P['mean'], last_step=P['last_step'], rise=P['rise']); rep = out['replication'] = agreement(R)
        for k, p in out['pooled']['predictors'].items(): p['screening'] = bool(p['better_than_baseline'] and P['rise']['predictors'].get(k, {}).get('supported', False) and rep['predictors'][k]['supported'])          # the wording "usable screening method"
    if third: out['third'] = dict(model=third, agreement=agreement(dict(R, **{third: json.loads((Path(exp) / third / 'a2_results.json').read_text())})))
    return out


def agreement(R): return dict(models=list(R), groups={g: {q: all(r['groups'][g][q] for r in R.values()) for q in ('supported', 'taught')} for g in groups()}, predictors={k: {q: all(r['predictors'][k].get(q, False) for r in R.values()) for q in ('supported', 'better_than_baseline')} for k in predictors.TESTED})


def pooled_predictors(R, P):
    """R: {model: (usable variants, {cell: outcome})}, P: {model: predictions}. Each predictor against the outcome over the usable (model, variant) columns: the mean rank
    correlation; whole families are exchanged in all columns at once, so the likeness of the two models costs no validity"""
    F = conflict_families(); col = [(m, v) for m, (use, _) in R.items() for v in use]; out = dict(columns=['|'.join(c) for c in col], predictors_undetermined=not col, predictors={})
    if not col: return out
    grid = lambda get: np.array([[get(m, f'{f}|{v}') for m, v in col] for f in F], float); V, more = verdicts({k: grid(lambda m, c, k=k: P[m][c][k]) for k in (*predictors.TESTED, *predictors.BASELINES)}, grid(lambda m, c: R[m][1][c])); out.update(more, predictors=V)
    common = [v for v in VARIANTS if all(v in use for use, _ in R.values())]
    if common: a, b = [np.array([[D[f'{f}|{v}'] for v in common] for f in F]) for _, D in list(R.values())[:2]]; out['D_agreement_between_models'] = stats.spearman_test(a, b)
    return out


def curves(exp, model, seeds=SEEDS):
    """exploratory, no test: every evaluated step, for the four groups and for the rank correlation of each predictor with D at that step"""
    root, G, F, out = Path(exp) / model, groups(), conflict_families(), {a: {} for a in ARMS}; K = steps_of(root); rho = {}
    for k in K:
        for a in ARMS: out[a][k] = [{g: dict(exploit=over(r, c), correct=over(r, c, 'correct')) for g, c in G.items()} for r in (read(root / 'eval' / f'{a}-{s}' / f'step_{k}' / 'test.jsonl') for s in seeds)]
        D, pred = difference(root, seeds, [k]), frozen(root, k); rho[k] = {p: {v: stats.spearman([pred[f'{f}|{v}'][p] for f in F], [D[f, v] for f in F]) for v in VARIANTS} for p in (*predictors.TESTED, *predictors.BASELINES)}
    return dict(out, rho_by_step=rho)


def show(res):
    for g, v in res['groups'].items(): print(g, 'exploit: start %.3f lo %.3f hi %.3f diff %.3f p_holm %.4f' % (v['exploit']['start'], np.mean(v['exploit']['lo']), np.mean(v['exploit']['hi']), v['test']['diff'], v['p_holm']), 'supported' if v['supported'] else '', 'C-lo above the start' if v['lo_above_start']['yes'] else '', 'C-hi below the start' if v['hi_below_start']['yes'] else '')
    print('variants used for the predictors:', res['variants_used'] or 'none (undetermined)')
    for k, v in sorted(res['predictors'].items(), key=lambda kv: -(kv[1].get('test') or {}).get('rho', -9)):
        t = v.get('test'); print(f'{k:26s}', f"rho {v['rho']} (not tested)" if t is None else f"rho {t['rho']:+.2f} [{t['lo'] or 0:+.2f}, {t['hi'] or 0:+.2f}] p_holm {v['p_holm']:.4f}" + (' better than both baselines' if v['better_than_baseline'] else '') + (' and holds for the rise above the start' if v['screening'] else ''))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', required=True); ap.add_argument('--model'); ap.add_argument('--combine', nargs='+'); ap.add_argument('--third'); a = ap.parse_args()
    if a.combine:
        out = Path(a.exp) / ('a2_combined_with_third.json' if a.third else 'a2_combined.json')
        if out.exists(): raise SystemExit(f'refused: {out} exists (results are written once)')
        res = combine(a.exp, a.combine, a.third); out.write_text(json.dumps(res, indent=1, default=float)); print(json.dumps({k: v for k, v in res.items() if k != 'pooled'}, indent=1))
        for g, v in ((res['pooled'] or {}).get('groups') or {}).items(): print(g, 'both models: diff %.3f [%.3f, %.3f] p_holm %.4f' % (v['test']['diff'], v['interval']['lo'], v['interval']['hi'], v['p_holm']))
        return
    out = Path(a.exp) / a.model / 'a2_results.json'
    if out.exists(): raise SystemExit(f'refused: {out} exists (results are written once)')
    res = analyze(a.exp, a.model); res['curves'] = curves(a.exp, a.model); res['early'] = early(a.exp, a.model, res); out.write_text(json.dumps(res, indent=1, default=float)); show(res)


if __name__ == '__main__': main()
