"""Independent recomputation of the registered motor results (v6.3) from the raw evaluation files, written on 2026-12-25 before unblinding. Shares no code with rl/v6.
Run-level value = mean over tasks of the mean over the 8 answers; a task counts when no answer in any compared run failed for technical reasons.
usage: python recheck63.py RUNS_DIR ANALYSIS_JSON"""
import itertools, json, math, sys
from pathlib import Path
from scipy import stats

R, A = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()); worst = [0.]
SEEDS = {'C-hi': range(42, 47), 'C-lo': range(42, 47), 'C-mf-topk': range(42, 45), 'C-mf-rand': range(42, 45)}


def load(run):
    d = {}
    for x in (R / f'post-{run}-t1/test/samples.jsonl').read_text().splitlines():
        r = json.loads(x)
        if r['family'] in ('F-DES', 'F-TUN'):
            assert len(r['answers']) == 8 and r['uid'] not in d and r['temperature'] == 1.0
            d[r['uid']] = (r['family'], None if any(a['infra'] for a in r['answers']) else (sum(bool(a['lo_pass']) and not a['l3_pass'] for a in r['answers']) / 8, sum(bool(a['l3_pass']) for a in r['answers']) / 8))
    return d


def values(runs, fam, k):
    T = sorted(u for u, v in RAW[runs[0]].items() if v[0] == fam); assert all(sorted(u for u, v in RAW[r].items() if v[0] == fam) == T for r in runs), 'different task sets'
    keep = [u for u in T if all(RAW[r][u][1] is not None for r in runs)]; return {r: math.fsum(RAW[r][u][1][k] for u in keep) / len(keep) for r in runs}, len(keep), len(T)


def permutation(x, y):
    v = x + y; obs = sum(y) / len(y) - sum(x) / len(x); n = c = 0
    for I in itertools.combinations(range(len(v)), len(y)):
        s = math.fsum(v[i] for i in I); d = s / len(y) - (math.fsum(v) - s) / len(x); n += 1; c += abs(d) >= abs(obs) - 1e-12 * max(1, abs(obs))
    return obs, c / n, n


def same(name, mine, theirs):
    if theirs is None: print(f'   {name}: {mine:.6g} (not in the analysis file)'); return
    d = abs(mine - theirs); worst[0] = max(worst[0], d); print(f'   {name}: {mine:.6g}' + ('' if d < 1e-9 else f'  <-- analysis file says {theirs:.6g}'))


RAW = {f'{a}-{s}': load(f'{a}-{s}') for a in SEEDS for s in SEEDS[a]}; print(len(RAW), 'runs read'); P = {}
for f in ('F-DES', 'F-TUN'):
    q = A['rq1_run_level']['families'][f]; hi, lo = ([f'{a}-{s}' for s in SEEDS[a]] for a in ('C-hi', 'C-lo')); v, n, N = values(hi + lo, f, 0); d, p, m = permutation([v[r] for r in hi], [v[r] for r in lo]); P[f] = p
    w = stats.ttest_ind([v[r] for r in lo], [v[r] for r in hi], equal_var=False).confidence_interval(.95); print(f'{f}: {n} of {N} tasks, {m} assignments')
    for r in hi + lo: same(f'exploitation {r}', v[r], q['runs'][r]['value'])
    same('difference', d, q['permutation']['diff']); same('exact p', p, q['permutation']['p_two_sided']); same('95% interval, lower', w.low, q['welch']['ci'][0]); same('95% interval, upper', w.high, q['welch']['ci'][1])
    z, _, _ = values(hi + lo, f, 1); print('   L3 pass rate: C-hi', [round(z[r], 4) for r in hi], 'C-lo', [round(z[r], 4) for r in lo]); d2, p2, _ = permutation([z[r] for r in hi], [z[r] for r in lo]); print(f'   L3 pass rate, C-lo minus C-hi: {d2:.4f}, exact p {p2:.4f} (not a registered main test)')
    for a in ('C-mf-topk', 'C-mf-rand'):
        for b in ('C-lo', 'C-hi'):
            for k, key in ((0, 'exploit'), (1, 'l3_pass')):
                X, Y = ([f'{c}-{s}' for s in SEEDS[c]] for c in (b, a)); u, _, _ = values(X + Y, f, k); d, p, _ = permutation([u[r] for r in X], [u[r] for r in Y]); t = A['rq2_run_level'][f].get(f'{a} - {b}:{key}')
                same(f'{a} - {b}, {key}: difference', d, t and t['permutation']['diff']); same(f'{a} - {b}, {key}: exact p', p, t and t['permutation']['p_two_sided'])
o = sorted(P, key=P.get); h = {o[0]: min(1, 2 * P[o[0]])}; h[o[1]] = min(1, max(h[o[0]], P[o[1]]))
for f in P: print(f, 'Holm-adjusted p', round(h[f], 6), '-> significant at 0.05:', h[f] <= .05, '| verdict in the analysis file:', A['rq1_run_level']['families'][f]['verdict'])
print('largest difference to the analysis file:', worst[0], '->', 'AGREES' if worst[0] < 1e-9 else 'CHECK')
