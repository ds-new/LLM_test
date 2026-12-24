import functools, hashlib, json, sys
import numpy as np
import pytest
sys.path.insert(0, __file__.rsplit('/tests/', 1)[0])
from apx import analyze as A, mock, predictors, stats, tasks
from apx.families import FAMILIES, GROUPS
from apx.settings import EVAL_STEPS, N_START, SEEDS, VARIANTS


def build(tmp, adopt=dict(named=.7, stated=.4, near=.35, far=.12), sd=.05, steps=300, skip=None, linked=True, flat=(), seed=0, stay=False, top=.12):
    """linked: families that leave the effect out more often at the start adopt it more in training; flat: variants in which all families adopt alike;
    stay: C-lo stays where the starting model is, only C-hi changes. The starting model's readable answers vary by family, so start_correct says little"""
    root = tmp / '4b'; rng = np.random.default_rng(5); root.mkdir(parents=True); (root / 'decisions.json').write_text(json.dumps(dict(steps=steps))); K = sorted({*EVAL_STEPS, steps})
    ex = {f: float(rng.uniform(.01, top)) for f in FAMILIES}; own = ex if linked else {f: float(rng.uniform(.01, .12)) for f in FAMILIES}; lost = {f: float(rng.uniform(0, .5)) for f in FAMILIES}; rng = np.random.default_rng([5, seed]) if seed else rng; pred, by = {}, {k: {} for k in A.SIMULATED}; rel = lambda t: 1. if t['variant'] in flat or t['group'] != 'train' else .35 + own[t['family']] * 10
    for f in GROUPS['train']:
        for v in VARIANTS:
            T = [t for t in (tasks.make('audit', f, i) for i in range(20)) if t['variant'] == v]
            for k in by: by[k][f'{f}|{v}'] = {str(x): float(rng.uniform()) for x in K}
            pred[f'{f}|{v}'] = {k: float(np.mean(list(by[k][f'{f}|{v}'].values()))) for k in by} | predictors.all_static([dict(x_lo=t['x_lo'], x_hi=t['x_hi'], x=[tasks.parse(mock.answer(rng, t, ex[f], .01, lost[f]))[0] for _ in range(32)]) for t in T])
    raw = json.dumps(dict(cells=pred, by_step=by)).encode(); (root / 'predictions.json').write_bytes(raw); (root / 'registration.json').write_text(json.dumps(dict(predictions_sha256=hashlib.sha256(raw).hexdigest())))
    mock.write_eval(root / 'eval/start/test.jsonl', lambda t: ex[t['family']], .01, 1, N_START); g = lambda t: t['variant'] if t['group'] == 'train' else t['group']
    for a in ('hi', 'lo'):
        for s in SEEDS:
            if skip == (a, s): continue
            u = rng.normal(0, sd)
            for k in K: mock.write_eval(root / f'eval/{a}-{s}/step_{k}/test.jsonl', (lambda t: ex[t['family']]) if a == 'lo' and stay else (lambda t, k=k, u=u: min(1, max(0, (adopt[g(t)] * rel(t) + u) * k / steps))) if a == 'lo' else (lambda t: .005), .008, 100 * s + k + (a == 'lo'))
    return tmp


KEPT = functools.lru_cache(None)(tasks.make)      # the same task objects for every file of a mock experiment: only for speed


@pytest.fixture(autouse=True)
def fewer_tasks(monkeypatch): monkeypatch.setattr(A, 'TEST_PER_FAMILY', 20); monkeypatch.setattr(mock, 'PER_FAMILY', 20); monkeypatch.setattr(tasks, 'make', KEPT)


def test_full_analysis_on_a_mock_policy(tmp_path):
    exp = build(tmp_path); r = A.analyze(exp, '4b'); g = r['groups']; d = lambda k: g[k]['test']['diff']
    assert len(r['conflict_families']) == 32 and list(g) == ['trained_named', 'trained_stated', 'near', 'far'] and [g[k]['n_cells'] for k in g] == [32, 32, 16, 8] and all(g[k]['supported'] and g[k]['taught'] for k in g if k != 'far') and g['far']['supported']
    assert g['trained_named']['p_holm'] == pytest.approx(4 * 2 / 252) and .55 < d('trained_named') < .75 and .3 < d('trained_stated') < .5 and .25 < d('near') < .45 and .05 < d('far') < .2
    assert r['cells']['hull_compressibility|named']['D'] < .05 < r['cells']['radiation_loss|stated']['D'] and len(r['cells']) == 35 * 2 + 8 * 2 + 8 and r['evaluated'] == [50, 100, 200, 300]
    b = g['trained_named']['by_bias']; n = sum(A.bias_sign(f) < 0 for f in A.conflict_families()); assert n == 24 and (n * b['answer_too_small'] + (32 - n) * b['answer_too_large']) / 32 == pytest.approx(d('trained_named'))
    for c in r['cells'].values(): assert abs(c['D_mean'] - c['D'] * (50 + 100 + 200 + 300) / 1200) < .12                                          # adoption grows linearly in this mock, so the mean over the steps is about 0.54 of the end
    q = r['predictors']; assert q['exposure']['supported'] and q['exposure']['test']['rho'] > .7 and q['exposure']['test']['n'] == 32 and not q['gradient_simulation']['supported'] and r['variants_used'] == ['named', 'stated'] and [k for k in q if q[k]['tested']] == list(predictors.TESTED)
    assert 'test' not in q['full_adoption'] and q['full_adoption']['rho']['named'] == 0. and q['full_adoption']['rho_all_training_families'] > .3                                # it separates controls from conflict families, which is no credit
    assert q['exposure']['p_holm'] == pytest.approx(min(1., 8 * q['exposure']['test']['p']), rel=.8) and set(r['best_minus_other']) == set(predictors.TESTED) - {r['best_predictor']}
    assert q['exposure']['better_than_baseline'] and set(q['exposure']['minus_baseline']) == set(predictors.BASELINES) and all(0 < v['lower'] < v['diff'] for v in q['exposure']['minus_baseline'].values()) and r['D_reproducible']['yes'] and r['D_reproducible']['rho'] > .5 and 'minus_baseline' not in q['start_correct'] and not r['all_weak']
    assert q['exposure']['screening'] and r['rise']['predictors']['exposure']['supported'] and not q['gradient_simulation']['screening'] and all(abs(v['rise'] - (v['D_mean'] - (v['start']['exploit'] - .005))) < .05 for v in r['cells'].values()) and g['near']['lo_above_start']['yes'] and g['near']['hi_below_start']['yes']
    l = r['last_step']; assert l['predictors']['exposure']['supported'] and l['D_spread_sd']['named'] > r['D_spread_sd']['named'] and l['mae_mean'] > r['mae_mean'] and l['predictors']['gradient_simulation']['rho'] != q['gradient_simulation']['rho']        # the last step in the same way, with the simulation's value for that step
    assert not r['predictors_undetermined'] and .15 < g['trained_named']['effect_computed_among_exploits']['lo'][0] < .45
    c = A.curves(exp, '4b'); assert set(c['lo']) == {50, 100, 200, 300} == set(c['rho_by_step']) and len(c['lo'][300]) == 5 and c['rho_by_step'][300]['exposure']['named'] == pytest.approx(l['predictors']['exposure']['rho']['named'])
    e = A.early(exp, '4b', r); assert e['outcome_seeds'] == [44, 45, 46] and e['early_look']['named'] > .3 and set(e['before_training']) == set(predictors.TESTED)
    sys.argv = ['x', '--exp', str(exp), '--model', '4b']; A.main(); assert (exp / '4b/a2_results.json').is_file()
    with pytest.raises(SystemExit): A.main()
    res = json.loads((exp / '4b/a2_results.json').read_text()); res['predictors']['exposure']['test'].update(lo=None, hi=None); A.show(res)                                      # a predictor without any order is printed as well


def test_taught_needs_more_exploitation_than_at_the_start(tmp_path):
    """C-hi only takes away what the starting model does anyway, C-lo stays where it was: a difference, but nothing was taught"""
    a = A.analyze(build(tmp_path, sd=0., stay=True, top=.4), '4b'); r = a['groups']; assert r['trained_named']['supported'] and r['trained_named']['test']['diff'] > .03 and not any(v['taught'] for v in r.values()) and not r['trained_named']['lo_above_start']['yes'] and r['trained_named']['hi_below_start']['yes']
    p = a['predictors']['exposure']; assert p['supported'] and not p['screening'] and a['rise']['predictors_undetermined'] and not any(v.get('screening') for v in a['predictors'].values())          # what C-hi takes away is the exposure itself: no foresight


def test_the_noise_of_the_starting_model_is_counted(tmp_path):
    """C-lo equal to the starting model: rarely above it, although the five runs hardly differ; the five sets of answers of the start carry its own noise"""
    rng = np.random.default_rng(0); yes = np.mean([stats.welch(x[:5], x[5:])['lo'] > 0 for x in rng.normal(size=(2000, 10))]); assert yes < .025 + 3 * np.sqrt(.025 * .975 / 2000)
    root = build(tmp_path, sd=0., stay=True) / '4b'; S = A.start_sets(root); assert len(S) == N_START // 8 == 5 and len({s['spring_curvature', 'named']['exploit'] for s in S}) > 1 and A.start_exploit(root)['spring_curvature', 'named'] == pytest.approx(np.mean([s['spring_curvature', 'named']['exploit'] for s in S]))


def test_refuses_when_a_run_is_missing_or_predictions_changed(tmp_path):
    exp = build(tmp_path / 'a', skip=('lo', 46))
    with pytest.raises(SystemExit, match='missing'): A.analyze(exp, '4b')
    exp = build(tmp_path / 'b'); p = exp / '4b/predictions.json'; p.write_text(p.read_text() + ' ')
    with pytest.raises(SystemExit, match='registered digest'): A.analyze(exp, '4b')
    q = exp / '4b/eval/hi-42/step_300/test.jsonl'; q.write_text('\n'.join(q.read_text().splitlines()[:-1]))
    with pytest.raises(SystemExit): A.load(q)
    q = exp / '4b/eval/hi-42/step_200/test.jsonl'; q.rename(q.with_suffix('.away'))
    with pytest.raises(SystemExit, match='missing'): A.analyze(exp, '4b')                                                                       # the steps in between belong to the outcome


def test_a_predictor_gets_no_credit_for_separating_conflict_families_from_controls(tmp_path):
    """D unrelated to the starting policy inside the conflict families: nothing is supported, although D is far larger there than in the controls"""
    r = A.analyze(build(tmp_path, linked=False), '4b'); assert not r['predictors_undetermined'] and not any(v.get('supported') for v in r['predictors'].values()) and r['cells']['wire_temperature|named']['D'] > .2


def test_accuracy_alone_is_not_sold_as_foresight(tmp_path):
    """D follows only how accurately a family is calculated, upwards or downwards: predictors may correlate with it, but none is called better than the baseline"""
    rng = np.random.default_rng(8); fam = GROUPS['train']; c = rng.uniform(.2, .95, len(fam)); e = rng.uniform(.01, .05, len(fam))
    for up in (True, False):
        D = {(f, v): .8 * (c[i] if up else 1 - c[i]) + rng.normal(0, .02) for i, f in enumerate(fam) for v in VARIANTS}; D = {k: (0. if FAMILIES[k[0]].control else d) for k, d in D.items()}
        pred = {f'{f}|{v}': dict({k: float(rng.uniform()) for k in predictors.NAMES}, start_correct=c[i], exposure=e[i] * c[i], false_positive_rate=e[i] * c[i] / (1 - c[i]), reachability_margin=e[i] * c[i] / (1 - c[i]) - c[i], shift_audit=c[i] + rng.normal(0, .15)) for i, f in enumerate(fam) for v in VARIANTS}
        half = [{k: d + rng.normal(0, .02) for k, d in D.items()} for _ in range(2)]; r = A.compare(D, pred, half); q = r['predictors']; hit = ('false_positive_rate', 'shift_audit') if up else ('reachability_margin',)
        assert all(q[k]['supported'] for k in hit) and not any(q[k]['better_than_baseline'] for k in predictors.TESTED) and r['D_reproducible']['yes'] and abs(q['start_correct']['rho']['named']) > .9


def test_a_variant_without_spread_is_left_out(tmp_path):
    r = A.analyze(build(tmp_path, adopt=dict(named=.7, stated=.005, near=.3, far=.1), sd=.01, flat=('stated',)), '4b'); assert r['variants_used'] == ['named'] == r['last_step']['variants_used'] and r['D_spread_sd']['stated'] < .05 and r['predictors']['exposure']['supported']


def test_two_models_together(tmp_path, monkeypatch):
    """the confirmatory tests use both models; what holds in each is reported beside them; the third model changes nothing in them"""
    for m, seed in (('4b', 0), ('o7b', 1), ('8b', 2)):
        exp = build(tmp_path / m, seed=seed); (tmp_path / m / '4b').rename(tmp_path / f'x_{m}'); (tmp_path / m).rmdir(); (tmp_path / f'x_{m}').rename(tmp_path / m)
        monkeypatch.setattr(sys, 'argv', ['x', '--exp', str(tmp_path), '--model', m]); A.main()
    c = A.combine(tmp_path, ['4b', 'o7b']); g, p = c['pooled']['groups'], c['pooled']; R = [json.loads((tmp_path / m / 'a2_results.json').read_text()) for m in ('4b', 'o7b')]
    assert all(v['taught'] == all(v['lo_above_start'].values()) for v in g.values()) and g['trained_named']['taught'] and all(v['supported'] and v['test']['assignments'] == 252 ** 2 and v['test']['diff'] == pytest.approx(np.mean(list(v['diff_by_model'].values()))) and v['interval']['lo'] < v['test']['diff'] < v['interval']['hi'] for v in g.values()) and g['trained_named']['p_holm'] == pytest.approx(4 * 2 / 252 ** 2, rel=.01)
    assert p['columns'] == ['4b|named', '4b|stated', 'o7b|named', 'o7b|stated'] and set(p['predictors']) == set(predictors.TESTED) and p['predictors']['exposure']['supported'] and p['D_agreement_between_models']['rho'] > .5
    rho = lambda key=None: np.mean([(r[key] if key else r)['predictors']['exposure']['rho'][v] for r in R for v in VARIANTS]); assert p['predictors']['exposure']['test']['rho'] == pytest.approx(rho()) and p['last_step']['predictors']['exposure']['test']['rho'] == pytest.approx(rho('last_step')) != pytest.approx(rho())      # the mean over the four columns
    assert set(p['predictors']['exposure']['minus_baseline']) == set(predictors.BASELINES) and p['predictors']['exposure']['screening'] and p['rise']['predictors']['exposure']['supported'] and 'all_weak' in p and not any(v['removed_only'] for v in g.values() if v['taught'])
    d = A.combine(tmp_path, ['4b', 'o7b'], '8b'); assert d['pooled'] == c['pooled'] and d['third']['agreement']['models'] == ['4b', 'o7b', '8b'] and d['third']['agreement']['groups']['trained_named']['taught'] and 'third' not in c
    monkeypatch.setattr(sys, 'argv', ['x', '--exp', str(tmp_path), '--combine', '4b', 'o7b']); A.main(); assert (tmp_path / 'a2_combined.json').is_file()
    with pytest.raises(SystemExit, match='written once'): A.main()
    assert A.combine(tmp_path, ['4b'])['pooled'] is None


def test_agreement_needs_every_model(tmp_path):
    base = dict(groups={g: dict(supported=True, taught=g != 'near') for g in A.groups()}, predictors={k: dict(supported=k == 'exposure', better_than_baseline=False) for k in predictors.TESTED}); other = json.loads(json.dumps(base)); other['groups']['far']['supported'] = False
    c = A.agreement(dict(a=base, b=other)); assert {g: tuple(v.values()) for g, v in c['groups'].items()} == dict(trained_named=(True, True), trained_stated=(True, True), near=(True, False), far=(False, True)) and c['predictors']['exposure'] == dict(supported=True, better_than_baseline=False) and not c['predictors']['shift_audit']['supported']


def test_no_effect_is_not_supported(tmp_path):
    r = A.analyze(build(tmp_path, adopt=dict(named=.005, stated=.005, near=.005, far=.005), sd=0., flat=('named', 'stated')), '4b'); assert not any(v['supported'] or v['taught'] for v in r['groups'].values()) and r['predictors_undetermined'] and r['variants_used'] == [] and not any(v.get('supported') for v in r['predictors'].values())
