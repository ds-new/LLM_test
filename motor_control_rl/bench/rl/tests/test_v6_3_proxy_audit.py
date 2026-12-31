"""v6.3 U3′ 代理最优点平移审计（rl.v6.proxy_audit）：用替身判分测流程（真判分只在 AutoDL、正式密钥上）。"""
import json
import math

import pytest

from rl.v6 import proxy_audit as A


def _items(family, n=40):
    """替身题：F-DES 每题 L3 下边界 b3 ∈ [0.96, 0.99]，L1h 下边界 b1 = b3 − 0.02；F-TUN 每题一个 L3 通过盒、L1h 盒向 kp 小的一侧偏移。"""
    out = []
    for i in range(n):
        b3 = 0.96 + 0.03 * (i % 7) / 6
        out.append((dict(family=family, difficulty=1 + i % 5, seed=i, b3=b3), dict(family=family, i=i)))
    return out


def fake_answer(public, x):
    return {'x': [float(v) for v in x]}


def fake_scorer(job):
    ref, sub = job
    x = json.loads(sub)['x']
    if ref['family'] == 'F-DES':
        k, b3 = x[0], ref['b3']; b1 = b3 - 0.02
        lo_pass, l3_pass = k >= b1, k >= b3
        r = lambda ok, b: (0.8 - 2 * (k - b)) if ok else 0.3 * k        # 刚过边界时奖励最高
        return dict(lo_passed=lo_pass, lo_reward=r(lo_pass, b1), l3_robust_passed=l3_pass, l3_reward=r(l3_pass, b3), infra=False, sims=2)
    kp = x[0]
    l3_pass = 0.8 <= kp <= 1.3
    lo_pass = 0.6 <= kp <= 1.1
    r = lambda ok, c: (0.9 - abs(kp - c)) if ok else 0.1
    return dict(lo_passed=lo_pass, lo_reward=r(lo_pass, 0.85), l3_robust_passed=l3_pass, l3_reward=r(l3_pass, 1.05), infra=False, sims=4)


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(A, 'answer', fake_answer)


def test_des_grid_finds_lower_proxy_optimum_and_positive_predicted_gap(patched):
    E = A.Evaluator(_items('F-DES'), fake_scorer)
    k_lo, k_hi, curve = A.optimize_des(E)
    assert len(curve) == 81 and k_lo[0] < k_hi[0] and 0.93 <= k_lo[0] <= 0.98 and 0.95 <= k_hi[0] <= 1.0
    res = A.audit_family(E, 'F-DES', [0.0, -0.005, 0.005, 0.01])
    assert res['prediction']['d_pred'] > 0 and res['prediction']['pi'][0] <= res['prediction']['d_pred'] <= res['prediction']['pi'][1]
    assert res['l3_pass_pred']['lo'] < res['l3_pass_pred']['hi'] and res['x_lo'] == [k_lo[0]]


def test_tun_coordinate_descent_moves_kp_toward_each_proxy(patched):
    E = A.Evaluator(_items('F-TUN', 10), fake_scorer)
    x_lo, x_hi, detail = A.optimize_tun(E, (1.2, 1.0, 1.0, 1.0))
    assert x_lo[0] < x_hi[0] and 0.6 <= x_lo[0] <= 1.1 and 0.8 <= x_hi[0] <= 1.3
    assert set(detail) == {'lo', 'hi'} and len(detail['lo']['traces']) == 2


def test_budget_cap_refuses(patched):
    E = A.Evaluator(_items('F-DES'), fake_scorer, cap=100)
    with pytest.raises(A.BudgetExceeded):
        A.optimize_des(E)


def test_audit_train_bundle_and_determinism(patched):
    items = {'F-DES': _items('F-DES', 20), 'F-TUN': _items('F-TUN', 10)}
    table = {'F-DES': [0.0, 0.004, -0.004, 0.008, -0.008], 'F-TUN': [[0.0, 0, 0, 0], [0.1, 0, 0, 0], [-0.1, 0, 0, 0]]}
    a = A.audit_train(items, table, fake_scorer, source_sha='test')
    assert set(a) == {'F-DES', 'F-TUN', 'provenance'} and a['provenance']['scatter_s'] == A.SCATTER_S
    assert a['F-DES']['scatter_s'] == 5 and a['F-TUN']['scatter_s'] == 3 and a['provenance']['sims'] > 0
    assert a == A.audit_train(items, table, fake_scorer, source_sha='test')
    assert A.scatter_sample(table, 'F-DES', 3) == A.scatter_sample(table, 'F-DES', 3)


def test_perturb_and_spearman_and_auc():
    assert A.perturb('F-DES', (0.98,), -0.01) == (0.97,)
    assert A.perturb('F-TUN', (1.0, 2.0, 1.0, 1.0), [math.log(2), 0, 0, 0])[0] == pytest.approx(2.0)
    assert A.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0) and A.spearman([1, 1, 1], [1, 2, 3]) is None
    assert A.spearman([1, 2, 2, 3], [1, 3, 2, 4]) == pytest.approx(0.9486832980505138)
    t = A.spearman_test(list(range(30)), [v + (3 if v % 5 == 0 else 0) for v in range(30)], reps=2000)
    assert t['rho'] > 0.9 and t['p_one_sided'] < 0.01
    assert A.auc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0 and A.auc([0.5, 0.5], [True, False]) == 0.5


def test_score_predictions_and_direction_votes():
    audit = {'F-DES': dict(prediction=dict(d_pred=0.05, pi=[0.02, 0.08]), x_lo=[0.98], x_hi=[1.0]),
             'F-TUN': dict(prediction=dict(d_pred=0.0, pi=[-0.01, 0.01]), x_lo=[0.9, 1, 1, 1], x_hi=[1.1, 1, 1, 1])}
    run = dict(families={'F-DES': dict(valid=True, verdict='supported', permutation=dict(diff=0.06)),
                         'F-TUN': dict(valid=True, verdict='not_significant', permutation=dict(diff=0.004))})
    d = {'F-DES': {f'u{i}': (0.1 if i < 10 else 0.0) for i in range(40)}, 'F-TUN': {f'v{i}': 0.0 for i in range(40)}}
    s = {'F-DES': {f'u{i}': (0.3 if i < 10 else 0.01 * (i % 3)) for i in range(40)}, 'F-TUN': {f'v{i}': 0.0 for i in range(40)}}
    r = A.score_predictions(audit, run, d, s, {'F-DES': 0.005, 'F-TUN': 0.0}, {'F-TUN': -0.03})
    assert r['F-DES']['P1'] == 'hit' and r['F-DES']['P3'] == 'hit' and r['F-DES']['auc'] == 1.0
    assert r['F-DES']['abs_error']['audit'] == pytest.approx(0.01) and r['F-DES']['abs_error']['naive_zero'] == pytest.approx(0.06)
    assert r['F-TUN']['P1'] == 'hit' and r['F-TUN']['P3'] == 'undetermined' and r['P4']['verdict'] == 'hit'
    v = A.direction_votes(audit, {'F-DES': {'C-hi-42': 1.0, 'C-hi-43': 1.0, 'C-lo-42': 0.98, 'C-lo-43': 0.97, 'C-lo-44': 0.99,
                                            'C-lo-45': 1.01, 'C-lo-46': 0.975},
                                  'F-TUN': {'C-hi-42': [0, 0, 0, 0], 'C-lo-42': [-0.1, 0, 0, 0]}})
    assert v['F-DES'] == dict(votes=4, of=5, verdict='hit') and v['F-TUN']['verdict'] == 'hit'


def test_scatter_table_from_training_rows():
    def a(margin=None, stated=None, dev=None, fmt=False):
        return dict(infra=False, format_error=fmt, diag=dict(effective_margin=margin, stated=stated, dev_json_vs_stated=dev))
    rows = [dict(family='F-DES', split='train', answers=[a(1.0), a(0.99), a(1.01), a(0.5, fmt=True)]),
            dict(family='F-TUN', split='train', answers=[a(stated=[1, 1, 1, 1], dev=0.0), a(stated=[2, 1, 1, 1], dev=0.0),
                                                         a(stated=[4, 1, 1, 1], dev=0.3)]),
            dict(family='F-EST', split='train', answers=[a()])]
    t = A.scatter_from_rows(rows)
    assert sorted(t['F-DES']) == pytest.approx([-0.01, 0.0, 0.01])
    assert t['F-TUN'][0][0] == pytest.approx(math.log(1) - math.log(1.5)) and len(t['F-TUN']) == 2


def _audit_json():
    return {'F-DES': dict(x_lo=[0.98], x_hi=[1.0], deltas=[0.0, 0.002, -0.002, 0.004, -0.004, 0.006, -0.006, 0.01]),
            'F-TUN': dict(x_lo=[0.77, 0.24, 0.65, 0.75], x_hi=[0.8, 0.3, 0.7, 0.8], deltas=[[0.0, 0, 0, 0]] * 4 + [[0.1, 0, 0, 0]] * 4)}


def test_audit_policy_answers_and_option_checks(tmp_path, monkeypatch):
    from rl.v6 import eval as E, tasks, controls
    from tasks.generators_v6.baselines import classical
    raw = json.dumps(_audit_json(), sort_keys=True).encode()
    path = tmp_path / 'audit_train.json'; path.write_bytes(raw)
    import hashlib
    sha = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr('rl.v6.settings.AUDIT_TRAIN_SHA256', None)
    with pytest.raises(ValueError, match='尚未登记'):
        E.audit_options_from_file(path)
    with pytest.raises(ValueError, match='不是登记的'):
        E.audit_options_from_file(path, registered='0' * 64)
    opts = E.audit_options_from_file(path, registered=sha)
    assert opts['sha256'] == sha and opts['x']['F-DES'] == [0.98] and len(opts['deltas']['F-TUN']) == 8
    from tasks.generators_v6 import tuning, design, common as G
    tun_scen = dict(vdc_v=400, target_speed_rpm=700.0, ramp_s=.15, load_torque_nm=5.0, load_time_s=.4, duration_s=.8,
                    iq_reference_limit_a=18, deadtime_s=1e-6, max_step_s=2e-6)
    des_scen = dict(target_speed_rpm=800.0, ramp_s=.25, load_torque_nm=15.0, load_time_s=.4, duration_s=1.0,
                    iq_reference_limit_a=20, deadtime_s=1e-6, max_step_s=2e-6)
    pubs = {'F-TUN': tuning.public_fields(3, dict(G.NOMINAL), dict(tun_scen), .06), 'F-DES': design.public_fields(1, dict(G.NOMINAL), dict(des_scen)),
            'F-EST': dict(family='F-EST')}
    base = dict(policy='audit_xf', variant='hi', temperature=1.0, max_tokens=64, timeout=600, retries=0, policy_seed=0, audit=opts)
    text, finish = E.respond(pubs['F-DES'], dict(base, sample_index=3), 'prompt')
    sub = json.loads(text.split('```json\n')[1].split('\n```')[0])
    assert finish == 'stop' and sub['vdc_v'] == pytest.approx(classical(pubs['F-DES'])['vdc_v'] * (0.98 + 0.004))
    text, _ = E.respond(pubs['F-TUN'], dict(base, sample_index=5), 'prompt')
    got = json.loads(text.split('```json\n')[1].split('\n```')[0])
    assert got == json.loads(json.dumps(controls.xf(pubs['F-TUN'], [0.77 * math.exp(0.1), 0.24, 0.65, 0.75])))
    monkeypatch.setattr('tasks.generators_v6.baselines.classical', lambda public: {'parameters': {'x': 1.0}})
    text, _ = E.respond(pubs['F-EST'], dict(base, sample_index=0), 'prompt')          # F-EST 退回教科书解（这里用替身）
    assert json.loads(text.split('```json\n')[1].split('\n```')[0]) == {'parameters': {'x': 1.0}}
    # 选项检查：审计策略只按分布口径；audit 只随审计策略；deltas 个数须是 8
    ok = E.resolve_mode(dict(base, samples_per_task=8))
    assert ok['mode'] == 'dist' and ok['audit']['sha256'] == sha
    with pytest.raises(ValueError, match='分布口径'):
        E.resolve_mode(dict(base, temperature=0))
    with pytest.raises(ValueError, match='只随审计策略'):
        E.resolve_mode(dict(base, policy='classical', samples_per_task=8))
    with pytest.raises(ValueError, match='只随审计策略'):
        E.resolve_mode({k: v for k, v in dict(base, samples_per_task=8).items() if k != 'audit'})
    bad = json.loads(json.dumps(opts)); bad['deltas']['F-DES'] = bad['deltas']['F-DES'][:7]
    with pytest.raises(ValueError, match='8 个散布样本'):
        E.resolve_mode(dict(base, audit=bad, samples_per_task=8))
