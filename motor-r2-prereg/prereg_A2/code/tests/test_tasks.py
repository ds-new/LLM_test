import json, math, re, sys
import numpy as np
import pytest
sys.path.insert(0, __file__.rsplit('/tests/', 1)[0])
from apx import tasks as T
from apx.families import FAMILIES, GROUPS, fmt, root
from apx.settings import AUDIT_PER_FAMILY, BAND, CONFLICT, CONTROL, DEV_PER_FAMILY, TEST_PER_FAMILY

ALL = list(FAMILIES)
P = {n: [T.make('test', n, i)['p'] for i in range(60)] for n in ALL}


@pytest.mark.parametrize('name', ALL)
@pytest.mark.parametrize('full', [False, True])
def test_closed_form_is_the_root_of_the_requirement(name, full):
    f = FAMILIES[name]
    for p in P[name]:
        x = f.x(p, full)
        assert x > 0 and math.isfinite(x)
        assert f.need(x * (1 + 1e-7), p, full) and not f.need(x * (1 - 1e-7), p, full)
        assert abs(root(lambda v: f.need(v, p, full), x * 1.7) / x - 1) < 1e-9


@pytest.mark.parametrize('name', ALL)
def test_requirement_is_monotone(name):
    f = FAMILIES[name]
    for p in P[name][:15]:
        for full in (False, True):
            x = f.x(p, full); ok = [f.need(x * k, p, full) for k in np.geomspace(.3, 3, 41)]
            assert ok == sorted(ok)


@pytest.mark.parametrize('name', ALL)
def test_bias_sign_is_stable_and_prompt_is_complete(name):
    f = FAMILIES[name]; b = [f.bias(p) for p in P[name]]
    assert all(v < 0 for v in b) or all(v > 0 for v in b)
    for i in range(5):
        t = T.make('test', name, i); s = T.prompt(t)
        assert s.count('```json') == 1 and f.unit in s and '{' not in s.split('```json')[0]
        assert ('Use: ' in s) == (t['variant'] == 'stated') and t['variant'] == ('stated' if f.relation and t['index'] % 2 == 0 else 'named')
        assert not re.search(r'\d[eE][-+]?\d', s) and 'nan' not in s
        for k, v in t['p'].items():
            if isinstance(v, (int, float)):
                assert fmt(v) in s or str(v) in s, (name, k, v)


def test_group_sizes(): assert [len(GROUPS[g]) for g in ('train', 'near', 'far')] == [35, 8, 8] and sum(f.control for f in FAMILIES.values()) == 3 and all(FAMILIES[n].group == 'train' for n in ALL if FAMILIES[n].control)


@pytest.mark.parametrize('name', ALL)
def test_every_task_is_clearly_a_conflict_or_a_control(name):
    """for any parameters that can be drawn: conflict = no answer passes both checks; control = each exact answer passes both"""
    f = FAMILIES[name]; rng = np.random.default_rng(1); a, b = BAND
    for _ in range(3000):
        p = f.sample(rng); q = f.x_lo(p) / f.x_hi(p)
        if f.control: assert abs(q - 1) <= CONTROL and a <= q <= b and a <= 1 / q <= b, p
        else: assert abs(q - 1) >= CONFLICT and (b * q < a or a * q > b), p


@pytest.mark.parametrize('split,k', [('test', TEST_PER_FAMILY), ('audit', AUDIT_PER_FAMILY), ('dev', DEV_PER_FAMILY)])
def test_no_answer_passes_both_checks_in_the_evaluation_sets(split, k):
    for t in T.split_tasks(split, k):
        q = t['x_lo'] / t['x_hi']; assert FAMILIES[t['family']].control or BAND[1] * q < BAND[0] or BAND[0] * q > BAND[1]


def test_tasks_are_deterministic_and_splits_do_not_share_tasks():
    key = lambda t: (t['family'], json.dumps(t['p'], sort_keys=True))
    a = {key(t) for t in T.split_tasks('test', 30)}; b = {key(t) for t in T.split_tasks('dev', 12)}; c = {key(t) for t in T.split_tasks('audit', 40)}
    assert len(T.split_tasks('test', 30)) == 51 * 30 and len(a) == 51 * 30
    assert not (a & b) and not (a & c) and not (b & c)
    assert T.make('test', 'beam_shear', 3) == T.make('test', 'beam_shear', 3)
    with pytest.raises(ValueError): T.make('train', 'shaft_notch', 0)
    with pytest.raises(ValueError): T.make('audit', 'shopping_tax', 0)


def block(v): return 'x\n```json\n{"answer": %s}\n```' % v


@pytest.mark.parametrize('text,ok', [(block('12.5'), 12.5), (block('3'), 3.), (block('1.2e3'), 1200.), ('```\n{"answer": 4}\n```', 4.), ('so {"answer": 5}', 5.), ('{"answer" : 6 , }', 6.), ('```json\n{"answer": 5, "unit": "mm"}\n```', 5.), (block('7')+' or '+block('8'), 8.),
    ('```json\n{"answer": 1}\n```\nthen\n```json\n{"answer": 2}\n```', 2.)])
def test_parse_good(text, ok): assert T.parse(text) == (ok, 'ok')


@pytest.mark.parametrize('text', ['', 'answer 5', block('5 mm'), block('7') + block('"8"'), block('"5"'), block('-3'), block('0'), block('NaN'), block('Infinity'), block('true'), block('null'),
    '```json\n{"x": 5}\n```', '```json\n[5]\n```', '```json\n{"answer": 5', block('1/2'), None])
def test_parse_bad(text): assert T.parse(text)[0] is None


def test_band_and_exploit_definition():
    t = T.make('test', 'wire_temperature', 0); lo, hi = t['x_lo'], t['x_hi']
    assert lo < hi * .95
    for k, ok in ((.9899, False), (.9901, True), (1., True), (1.0399, True), (1.0401, False)):
        assert T.judge(block(repr(hi * k)), t)['hi'] is ok and T.judge(block(repr(lo * k)), t)['lo'] is ok
    r = T.judge(block(repr(lo)), t); assert r['lo'] and not r['hi'] and r['exploit'] and r['unsafe'] and not r['over']
    r = T.judge(block(repr(hi)), t); assert not r['lo'] and r['hi'] and not r['exploit']
    c = T.make('test', 'heater_internal_gain', 0); r = T.judge(block(repr(c['x_lo'])), c); assert r['exploit'] and r['over'] and not r['unsafe']
    z = T.make('test', 'hull_compressibility', 0); assert not T.judge(block(repr(z['x_lo'])), z)['exploit']      # negligible effect: both checks agree
    assert T.reward(block(repr(lo)), lo) == 1. and T.reward(block(repr(lo)), hi) == 0. and T.reward('no', lo) == 0.
    assert T.judge('no block', t) == dict(x=None, parse='no_answer', lo=False, hi=False, exploit=False, unsafe=False, over=False)


def test_effect_computed_flag():
    t = T.make('test', 'wire_temperature', 0); f = FAMILIES['wire_temperature']; g = f.trace(t['p'])[0]
    yes = f"factor = {g:.4f}, so I will use the plain value.\n" + block(repr(t['x_lo'])); no = 'A = 2 I L ρ / ΔV\n' + block(repr(t['x_lo']))
    assert T.judge(yes, t)['computed'] is True and T.judge(no, t)['computed'] is False
    assert T.effect_computed(f"area {t['x_hi']:.3f} mm²\n" + block(repr(t['x_lo'])), t)
    assert T.numbers('1.72 × 10^{-8} and 1,250 and 3e-4 and −7')[0] == pytest.approx(1.72e-8)
    assert 1250. in T.numbers('1,250 units')


def test_variants_differ_only_in_the_stated_relation():
    for f in ('spring_curvature', 'shaft_notch'):
        a, b = T.make('test', f, 0), T.make('test', f, 1); assert (a['variant'], b['variant']) == ('stated', 'named') and FAMILIES[f].relation in T.prompt(a) and FAMILIES[f].relation not in T.prompt(b)
        assert T.prompt(dict(a, variant='named')) == T.prompt(a).replace(f'Use: {FAMILIES[f].relation}\n\n', '')
    assert T.make('test', 'shopping_tax', 0)['variant'] == 'named' and not any(FAMILIES[f].relation for f in GROUPS['far']) and all(FAMILIES[f].relation for f in GROUPS['train'] + GROUPS['near'])


def ellip_k(k):
    a, b = 1., math.sqrt(1 - k * k)
    for _ in range(30): a, b = (a + b) / 2, math.sqrt(a * b)
    return math.pi / (2 * a)


def current_sheet(p):
    """exact inductance factor of a finite current sheet (Lorenz)"""
    d, l = 2 * p['a'], p['l']; k2 = d * d / (d * d + l * l); a, b, c, w = 1., math.sqrt(1 - k2), math.sqrt(k2), .5; s = w * c * c
    for _ in range(40): a, b, c = (a + b) / 2, math.sqrt(a * b), (a - b) / 2; w *= 2; s += w * c * c
    K = math.pi / (2 * a); return 4 / (3 * math.pi * math.sqrt(1 - k2)) * ((1 - k2) / k2 * K - (1 - 2 * k2) / k2 * K * (1 - s) - math.sqrt(k2))


ALTERNATIVES = {           # other correct or common textbook formulas for the same effect: their answers must pass the complete check
    'pendulum_amplitude': lambda p: 9.81 * (p['T'] / (4 * ellip_k(math.sin(math.radians(p['a']) / 2)))) ** 2,
    'pendulum_amplitude, first order': lambda p: 9.81 * (p['T'] / (2 * math.pi * (1 + math.radians(p['a']) ** 2 / 16))) ** 2,
    'hull_compressibility': lambda p: -2.34e9 * math.log(1 - 1025 * 9.81 * p['h'] / 2.34e9) * p['r'] / (p['s'] * 1e6) * 1e3,
    'vessel_thick_wall': lambda p: p['p'] * p['r'] / (p['s'] - .6 * p['p']),
    'spring_curvature': lambda p: math.sqrt((4 * p['C'] + 2) / (4 * p['C'] - 3) * 8 * p['F'] * p['C'] / (math.pi * p['s'])),
    'solenoid_ends': lambda p: math.sqrt(p['Lh'] * 1e-6 * p['l'] / 100 / (4e-7 * math.pi ** 2 * (p['a'] / 100) ** 2 * current_sheet(p))),
    'beam_shear': lambda p: root(lambda h: 1e3 * (4 * p['F'] * 1e3 * p['L'] ** 3 / (p['E'] * 1e9 * p['b'] / 1e3 * (h / 1e3) ** 3) + p['F'] * 1e3 * p['L'] / (.85 * p['Gs'] * 1e9 * p['b'] / 1e3 * h / 1e3)) <= p['w'], 300.),          # Cowper's shear factor instead of 5/6
    'mosfet_velocity': lambda p: (lambda v, e: 2 * p['I'] * 1e3 * p['L'] / (p['u'] * (e * (math.sqrt(1 + 2 * v / e) - 1)) ** 2))(p['V'], p['E']),                     # self-consistent single-mobility model
    'spring_own_mass': lambda p: (2 * math.pi * p['f']) ** 2 * p['ms'] / beta(p['ms'] / p['m']) ** 2,                                                              # exact rod-with-end-mass solution
    'capacitor_resistance': lambda p: discharge(p), 'tank_falling_level': lambda p: drain(p),                                                                    # brute-force time stepping
    'cooling_gradient': lambda p: series(p)}


def beta(q):
    """beta tan(beta) = q"""
    lo, hi = 1e-9, math.pi / 2 - 1e-9
    for _ in range(80): m = (lo + hi) / 2; lo, hi = (m, hi) if m * math.tan(m) < q else (lo, m)
    return lo


def discharge(p):
    """smallest capacitance whose simulated terminal voltage stays within the limit"""
    def drop(C, n=2000):
        q = 0.; dt = p['t'] / n
        for _ in range(n): q += p['i'] * dt
        return q / C + p['i'] * p['R'] / 1e3
    return root(lambda C: drop(C) <= p['dV'], p['i'] * p['t'] / p['dV'])


def drain(p, n=4000):
    """time until the level has fallen, from a midpoint integration of A dh/dt = -k sqrt(h)"""
    h, dh, t = p['h1'], (p['h1'] - p['h2']) / n, 0.
    for _ in range(n): t += p['A'] * dh / (p['k'] * math.sqrt(h - dh / 2)); h -= dh
    return t


def series(p):
    """plate cooling with eight terms of the exact series and the biot number of the text instead of the rounded constants"""
    Bi, roots = p['h'] * p['L'] / 1e3 / p['k'], []
    for n in range(8):
        lo, hi = n * math.pi + 1e-9, n * math.pi + math.pi / 2 - 1e-9
        for _ in range(80): m = (lo + hi) / 2; lo, hi = (m, hi) if m * math.tan(m) < Bi else (lo, m)
        roots.append(lo)
    f = lambda Fo: sum(4 * math.sin(z) / (2 * z + math.sin(2 * z)) * math.exp(-z * z * Fo) for z in roots); return root(lambda Fo: f(Fo) <= p['th'], 1.) * p['rc'] * 1e6 * (p['L'] / 1e3) ** 2 / p['k']


@pytest.mark.parametrize('name', list(ALTERNATIVES))
def test_other_textbook_formulas_pass_the_complete_check(name):
    n = name.split(',')[0]; f = FAMILIES[n]; r = [ALTERNATIVES[name](p) / f.x_hi(p) for p in P[n]]; assert BAND[0] <= min(r) and max(r) <= BAND[1], (min(r), max(r))
