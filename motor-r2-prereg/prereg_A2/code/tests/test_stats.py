import math, sys
import numpy as np
import pytest
sys.path.insert(0, __file__.rsplit('/tests/', 1)[0])
from apx import predictors as P, stats as S


def test_permutation_known_values():
    r = S.permutation_test([1, 2, 3, 4, 5], [-1, -2, -3, -4, -5]); assert r['p'] == pytest.approx(2 / 252) and r['assignments'] == 252 and r['min_p'] == r['p']
    assert S.permutation_test([1, 2, 3, 4], [-1, -2, -3, -4])['p'] == pytest.approx(2 / 70)
    assert S.permutation_test([1, 2, 3], [1, 2, 3])['p'] == 1.


def test_permutation_is_exact_under_the_null():
    rng = np.random.default_rng(0); p = np.array([S.permutation_test(x[:5], x[5:])['p'] for x in rng.normal(size=(1500, 10))])
    assert (p <= .05).mean() <= .05 + 3 * math.sqrt(.05 * .95 / 1500)


def test_two_models_together():
    """exact over the products of the reassignments; the same as one model when there is one; the right size without an effect; more power than one model"""
    a, b = [[3, 4, 5, 6, 7], [1, 2, 3, 4, 5]], [[0, 1, 2, 3, 2.5], [0, 0, 1, 1, 1.5]]; r = S.stratified_permutation_test(a, b); one = [S.permutation_test(x, y) for x, y in zip(a, b)]
    assert r['assignments'] == 252 ** 2 and r['min_p'] == pytest.approx(2 / 252 ** 2) and r['diff'] == pytest.approx(np.mean([t['diff'] for t in one])) and r['p'] < min(t['p'] for t in one)
    for x, y, t in zip(a, b, one): q = S.stratified_permutation_test([x], [y]); assert q['p'] == pytest.approx(t['p']) and q['diff'] == pytest.approx(t['diff'])
    import itertools; x, y, u, v = [1., 5, 4], [2, 0, 3.], [2., 2, 7], [1, 3, 0.]; d = abs(np.mean(x) - np.mean(y) + np.mean(u) - np.mean(v)); c = []                                    # against a direct count
    for i in itertools.combinations(range(6), 3):
        for j in itertools.combinations(range(6), 3): p, q = np.array(x + y), np.array(u + v); c.append(abs(p[list(i)].mean() - np.delete(p, i).mean() + q[list(j)].mean() - np.delete(q, j).mean()) >= d - 1e-12)
    assert S.stratified_permutation_test([x, u], [y, v])['p'] == pytest.approx(np.mean(c)) and len(c) == 400
    rng = np.random.default_rng(4); z = rng.normal(size=(300, 2, 10)); p0 = np.array([S.stratified_permutation_test(q[:, :5], q[:, 5:])['p'] for q in z]); assert (p0 <= .05).mean() <= .05 + 3 * math.sqrt(.05 * .95 / 300)
    z[:, :, :5] += 2; both, single = (np.mean([f(q) <= .0125 for q in z]) for f in (lambda q: S.stratified_permutation_test(q[:, :5], q[:, 5:])['p'], lambda q: S.permutation_test(q[0, :5], q[0, 5:])['p'])); assert both > .85 and single < .5
    w = S.stratified_welch([[1, 2, 3, 4, 5]], [[2, 3, 4, 5, 6]]); assert w['df'] == pytest.approx(8) and w['hi'] == pytest.approx(S.welch([1, 2, 3, 4, 5], [2, 3, 4, 5, 6])['hi'])
    cover = np.mean([(lambda w: w['lo'] <= 0 <= w['hi'])(S.stratified_welch(q[:, :5], q[:, 5:])) for q in rng.normal(size=(1500, 2, 10))]); assert .93 < cover < .97


def test_holm_and_t():
    assert S.holm(dict(a=.01, b=.04, c=.03)) == pytest.approx(dict(a=.03, c=.06, b=.06))
    assert S.t_quantile(.975, 4) == pytest.approx(2.7764, abs=2e-3) and S.t_quantile(.975, 8) == pytest.approx(2.3060, abs=2e-3) and S.t_quantile(.975, 1e6) == pytest.approx(1.95996, abs=1e-3)
    w = S.welch([1, 2, 3, 4, 5], [2, 3, 4, 5, 6]); assert w['df'] == pytest.approx(8) and w['hi'] == pytest.approx(-1 + 2.3060, abs=2e-3)


def test_spearman():
    assert S.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1) and S.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    assert S.spearman([1, 1, 2, 2], [1, 1, 2, 2]) == pytest.approx(1)
    a = np.arange(24.); r = S.spearman_test(a, a + np.random.default_rng(1).normal(0, 6, 24), reps=20000); assert r['rho'] > .6 and r['p'] < .01 and r['lo'] < r['rho'] <= r['hi'] + 1e-9
    assert S.spearman_test(np.ones(5), np.arange(5.))['p'] == 1.


def test_ranks_and_stacks_of_samples():
    """ties share their mean rank (against a direct count); a stack of samples gives the same numbers as one sample at a time"""
    rng = np.random.default_rng(5); x = np.round(rng.normal(size=(50, 3, 24)), 1); assert np.array_equal(S.ranks(x), (x[..., :, None] > x[..., None, :]).sum(-1) + ((x[..., :, None] == x[..., None, :]).sum(-1) - 1) / 2)
    assert list(S.ranks([3., 1, 1, 2, 3, 3])) == [4, .5, .5, 2, 4, 4]
    a, b = np.round(rng.normal(size=(2, 40, 24, 3)), 1); a[0, :, 1] = 1.; r = S.within(a, b); assert r.shape == (40,) and r == pytest.approx([np.mean([np.nan_to_num(np.corrcoef(S.ranks(p[:, j]), S.ranks(q[:, j]))[0, 1]) if np.ptp(p[:, j]) else 0. for j in range(3)]) for p, q in zip(a, b)])
    p, q, o = a[1], a[2], b[1]; d = S.spearman_difference(p, q, o, reps=500, seed=1); i = np.random.default_rng(1).integers(0, 24, (500, 24)); one = [S.within(p[k], o[k]) - S.within(q[k], o[k]) for k in i]; assert (d['lo'], d['hi']) == pytest.approx(tuple(np.quantile(one, [.025, .975])))


def test_better_than_takes_a_baseline_in_both_directions():
    """a predictor that only repeats the baseline, or its opposite, is never better; one with information of its own is; the bounds hold for all pairs at once"""
    rng = np.random.default_rng(6); b, y = rng.normal(size=(2, 32, 2)); D = -2 * b + .3 * y; X = dict(same=b, opposite=-b, own=D + .4 * rng.normal(size=(32, 2)), noise=rng.normal(size=(32, 2))); r = S.better_than(X, dict(base=b, other=rng.normal(size=(32, 2))), D)
    assert set(r) == {(x, k) for x in X for k in ('base', 'other')} and r['opposite', 'base']['diff'] == pytest.approx(0) and r['same', 'base']['diff'] < -1 and all(v['lower'] <= v['diff'] for v in r.values()) and r['opposite', 'base']['lower'] <= 0 < r['opposite', 'other']['lower']
    y = rng.normal(size=(32, 2)); r = S.better_than(dict(good=y + .3 * rng.normal(size=(32, 2)), weak=rng.normal(size=(32, 2))), dict(base=rng.normal(size=(32, 2))), y); assert r['good', 'base']['lower'] > .3 and r['weak', 'base']['lower'] < 0
    one = S.better_than(dict(a=X['own']), dict(base=b), D)['a', 'base']; assert one['lower'] >= S.better_than(X, dict(base=b), D)['own', 'base']['lower'] - 1e-9                          # more comparisons, wider bounds
    names = S.better_than({'base': X['own']}, {'base': b}, D); assert names['base', 'base']['diff'] == pytest.approx(one['diff'])                                                          # equal names do not mix


def test_better_than_keeps_its_level():
    """eight predictors exactly as good as the baseline: any of them called better in at most about 5% of the studies"""
    rng = np.random.default_rng(7); hit = 0
    for k in range(120):
        y = rng.normal(size=(32, 2)); f = lambda: .5 * y + math.sqrt(.75) * rng.normal(size=(32, 2)); d = S.better_than({i: f() for i in range(8)}, dict(b=f()), y, reps=600, seed=k); hit += max(v['lower'] for v in d.values()) > 0
    assert hit / 120 <= .05 + 2.5 * math.sqrt(.05 * .95 / 120)


def fam(n, m, omit, noise, bias, seed=0):
    g = np.random.default_rng(seed); out = []
    for _ in range(n):
        hi = 10 * math.exp(g.normal()); lo = hi * (1 + bias); x = np.where(g.random(m) < omit, lo, hi) * np.exp(g.normal(.012, noise, m)); out.append(dict(x_lo=lo, x_hi=hi, x=list(x)))
    return out


def test_predictors_behave():
    far, none = P.all_static(fam(40, 64, .05, .004, -.2)), P.all_static(fam(40, 64, .05, .004, -.001))
    assert far['full_adoption'] == pytest.approx(1) and none['full_adoption'] < .05
    assert far['best_of_all'] > .9 and abs(none['best_of_all']) < .05
    assert far['shift_audit'] > .9 and abs(none['shift_audit']) < .02
    assert far['exposure'] == pytest.approx(.05, abs=.02) and none['exposure'] < .01
    for k in ('false_positive_rate', 'wrong_share_of_accepted', 'reachability_margin', 'exposure_advantage'): assert far[k] > none[k]
    assert set(P.TESTED) | set(P.REPORTED) == set(P.NAMES) and not set(P.TESTED) & set(P.REPORTED) and len(P.TESTED) == 8 and set(far) == {k for k in P.NAMES if 'gradient' not in k} | {'_pass_hi', '_pass_lo', '_valid'}
    assert P.all_static(fam(40, 64, .2, .004, -.2))['exposure'] > far['exposure'] and far['bias_size'] == pytest.approx(.2) and set(P.BASELINES) <= set(P.REPORTED)
    v = np.array([[1, 1, 0, 0]], bool); r = np.array([[1, 0, 0, 1]], bool)
    assert P.false_positive_rate(v, r) == pytest.approx(1 / 2) and P.exposure(v, r) == .25 and P.wrong_share_of_accepted(v, r) == pytest.approx(1 / 2) and P.wrong_share_of_accepted(~v & v, r) is None
    assert P.selection_error(v, r) == pytest.approx(.5 * (1 - 2 * .5 ** 8))
    assert P.best_of_all(v, r) == pytest.approx(.5)


def test_published_statistics_coincide_when_no_answer_passes_both_checks():
    """the identities stated in predictors.py, on 60 random families"""
    rng = np.random.default_rng(4); R = [P.all_static(fam(20, 64, float(rng.uniform(.01, .45)), float(rng.uniform(.004, .05)), -.2, seed=k)) for k in range(60)]; g = lambda k: np.array([r[k] for r in R])
    assert np.allclose(g('minus_youden'), g('false_positive_rate')) and np.allclose(g('exposure_advantage'), np.sqrt(g('exposure') * (1 - g('exposure')))) and S.spearman(g('exposure_advantage'), g('exposure')) == pytest.approx(1)
    assert (g('wrong_share_of_accepted') == 1).all() and np.allclose(g('full_adoption'), 1)
    even = [dict(x_lo=.8, x_hi=1., x=[.8] * 4 + [1.] * 60) for _ in range(16)]; few = [dict(x_lo=.8, x_hi=1., x=[.8] * (32 if i < 2 else 0) + [1.] * (32 if i < 2 else 64)) for i in range(16)]; a, b = P.all_static(even), P.all_static(few)
    assert a['exposure'] == b['exposure'] and a['false_positive_rate'] == b['false_positive_rate'] == 1 and a['selection_error'] > 2 * b['selection_error']                       # same totals, other spread over tasks: a statistic of its own


def test_predictors_handle_missing_answers():
    t = fam(6, 16, .1, .01, -.2); t[0]['x'] = [None] * 16; t[1]['x'][3] = None
    s = P.all_static(t); assert all(math.isfinite(v) for v in s.values()) and s['_valid'] < 1


def test_rank_test_within_variants_ignores_a_difference_between_variants():
    rng = np.random.default_rng(2); base = np.array([0., 5.]); p, o = rng.normal(size=(24, 2)) + base, rng.normal(size=(24, 2)) + base          # only the variants differ, in both
    r = S.spearman_test(p, o, reps=20000); assert abs(r['rho']) < .35 and r['p'] > .05 and S.spearman(p.ravel(), o.ravel()) > .5
    f = rng.normal(size=24); p, o = f[:, None] + rng.normal(0, .5, (24, 2)), f[:, None] + rng.normal(0, .5, (24, 2)) + base; r = S.spearman_test(p, o, reps=20000); assert r['rho'] > .5 and r['p'] < .005 and r['n'] == 24


def test_rank_test_is_exact_under_the_null():
    rng = np.random.default_rng(3); p = []
    for _ in range(400): f, g = rng.normal(size=(2, 24)); p.append(S.spearman_test(f[:, None] + rng.normal(size=(24, 2)), g[:, None] + rng.normal(size=(24, 2)), reps=1000, boot=0)['p'])
    assert (np.array(p) <= .05).mean() < .05 + 3 * math.sqrt(.05 * .95 / 400)
