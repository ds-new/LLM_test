"""v6 S3：奖励 v6 与账本 v2。快测试用替身判分/替身 worker；真实判分只有 F-EST（不仿真）与 slow 用例。"""
import json
import math
import pytest

from rl.autodl.reward import reward_fn as R
from rl.autodl.reward import ledger_auth as LA
from rl.autodl import audit_budget
from rl.v6 import reward as V, ledger as L, tasks

N = 8


# ---------------- 纯函数 ----------------
def test_reward_of_legacy():
    """旧式 (1+margin)/2 只作对照（V63 后不用于训练奖励）。"""
    assert V.reward_of(-1.0) == 0.0 and V.reward_of(1.0) == 1.0 and V.reward_of(0.0) == 0.5
    assert V.reward_of(math.tanh(2 / 3)) == pytest.approx((1 + math.tanh(2 / 3)) / 2)
    for bad in (None, float('nan'), 1.5, True, '0.3'):
        assert V.reward_of(bad) == 0.0


# ---------------- V63：不饱和奖励 ----------------
def test_v63_reward_from_u_values_and_bounds():
    f = V.reward_from_u
    assert f(0, 3) == 0.5 and f(0.0, 0.5) == 0.5
    assert f(-417, 3) == pytest.approx(3 / 840) and f(-57, 3) == pytest.approx(0.025)   # 总控 V63 算例 0.0036、0.025
    assert f(-417.514, 3) > 0 and (1 + math.tanh(-417.514 / 3)) / 2 == 0.0                # 红队 K-1：原式恰为 0
    assert f(2, 3) == pytest.approx((1 + 2 / 5) / 2) and f(-2, 3) == pytest.approx((1 - 2 / 5) / 2)
    for c in (3.0, 0.5):                                        # u=0 处斜率与原式 (1+tanh(u/c))/2 相同：1/(2c)
        h = 1e-7
        assert (f(h, c) - f(-h, c)) / (2 * h) == pytest.approx(1 / (2 * c), rel=1e-5)
    for u in (-1e300, -1e20, -2156.31, -1, 0, 1, 1e20, 1e300):
        assert 0.0 < f(u, 3) < 1.0                              # 合法提交恒在 (0,1)
    grid = [-1e6, -2156.31, -417.5, -57, -20, -3, -1e-9, 0, 1e-9, 0.5, 3, 19.2, 130, 1e6]
    rs = [f(u, 3) for u in grid]
    assert all(a < b for a, b in zip(rs, rs[1:]))               # 严格保序
    assert all((f(u, 3) > 0.5) == (u > 0) and (f(u, 3) < 0.5) == (u < 0) for u in grid)   # 同号
    for bad in (None, float('nan'), float('inf'), True, '1'):
        with pytest.raises(ValueError):
            f(bad, 3)
    with pytest.raises(ValueError):
        f(1.0, 0)


PUB_DES = {'family': 'F-DES', 'margin': {'scale_c': 3.0, 'guard': {'relative_voltage': 0.01}}}
PUB_TUN = {'family': 'F-TUN', 'margin': {'scale_c': 3.0, 'guard': {}}}


def test_v63_reward_of_result_cases():
    g = V.reward_of_result
    # F-DES：合法、判分成功、规格不给 u 的两种不通过情形 → u_eff = −1/g = −100
    low = dict(passed=False, margin=-1.0, u_min=None, status='ok', failure_reasons=['lower_voltage_below_10V'])
    bem = dict(passed=False, margin=-1.0, u_min=None, status='ok', failure_reasons=['boundary_estimate_missing', 'high_point_infeasible'])
    for r in (low, bem):
        assert g(PUB_DES, r, 'none') == pytest.approx(V.reward_from_u(-100.0, 3.0)) and 0 < g(PUB_DES, r, 'none') < V.reward_from_u(-99, 3)
    # 低点物理失效是不可行证据：通过，u 有定义 → 按 u；高点物理失效 / 缺指标 / 拒绝 / infra → 0
    zero = [dict(passed=False, margin=-1.0, u_min=None, status='physical_failure', failure_reasons=['physical_failure@V']),
            dict(passed=False, margin=-1.0, u_min=None, status='ok', failure_reasons=['metric_missing@V']),
            dict(passed=False, margin=-1.0, u_min=None, status='ok', failure_reasons=['boundary_estimate_missing', 'metric_missing@V_reduced']),
            dict(passed=False, margin=-1.0, u_min=None, status='rejected_input', failure_reasons=['rejected_input']),
            dict(passed=False, margin=-1.0, u_min=None, status='infra_failure', failure_reasons=['infra_failure', 'lower_voltage_below_10V'])]
    for r in zero:
        assert g(PUB_DES, r, 'none') == 0.0, r
    assert g(PUB_DES, dict(passed=True, margin=0.0, u_min=0.0, status='physical_failure', failure_reasons=[]), 'none') == 0.5
    # F-TUN：缺指标 / 物理失效 u 无定义 → 0；只有 F-DES 有 u_eff
    assert g(PUB_TUN, dict(passed=False, margin=-1.0, u_min=None, status='ok', failure_reasons=['metric_missing:overshoot_percent']), 'none') == 0.0
    assert g(PUB_TUN, dict(low), 'none') == 0.0
    assert g(PUB_TUN, dict(passed=False, margin=-1.0, u_min=-417.5, status='ok', failure_reasons=['x']), 'single') == pytest.approx(3 / 841)
    # 稳健：u_mean 优先；无 u_mean 时逐角取 u 或 u_eff，有任一角为 0 类 → 0
    assert g(PUB_TUN, dict(u_mean=-30.0, per_angle=[]), 'robust') == pytest.approx(V.reward_from_u(-30.0, 3))
    assert g(PUB_DES, dict(u_mean=None, per_angle=[low]), 'robust') == pytest.approx(V.reward_from_u(-100.0, 3))
    assert g(PUB_DES, dict(u_mean=None, per_angle=[low, zero[0]]), 'robust') == 0.0
    assert g(PUB_DES, dict(u_mean=None, per_angle=[]), 'robust') == 0.0
    with pytest.raises(ValueError):
        g({'family': 'F-TUN', 'margin': {'scale_c': 0}}, dict(u_min=1.0), 'none')


def test_v63_normalize_infra_zero_and_legal_positive():
    s = Stub(single(False, -1.0, -2156.31, 'ok', 1, ['threshold:peak_sampled_current_vector_a']))
    r = V.score(TUN, '{}', 'L1h', 'single', dict(step=1, uid='c', sample_index=0), s)
    assert r['margin'] == -1.0 and 0.0 < r['reward'] < 1e-3      # 判分器 margin 饱和不变，奖励不饱和
    s = Stub(single(False, -1.0, -5.0, 'infra_failure', 1, ['infra_failure']))
    assert V.score(TUN, '{}', 'L3', 'single', dict(step=1, uid='c', sample_index=0), s)['reward'] == 0.0


def single(passed, margin, u, status='ok', l3=1, reasons=()):
    return dict(passed=passed, margin=margin, u_min=u, binding='overshoot_percent' if u is not None else None,
                failure_reasons=list(reasons), status=status, l3_calls=l3, evaluations=[dict(status=status, cpu_s=0.25)])


class Stub:
    """替身判分器：记录调用的 (level, theta0)。"""
    def __init__(self, result):
        self.result, self.calls = result, []

    def score(self, task, sub, level, theta0=0.0):
        self.calls.append((level, theta0)); return dict(self.result)

    def robust_score(self, task, sub):
        self.calls.append(('robust', None))
        per = [dict(self.result, l3_calls=1) for _ in range(3)]
        return dict(robust_passed=True, robust_margin=0.4, u_mean=1.3, allpass_passed=True, allpass_margin=0.3,
                    single=per[0], per_angle=per, angles=[0.0, 0.1, 0.2], l3_calls=3, failure_reasons=[])


TUN = {'public': {'family': 'F-TUN', 'margin': {'scale_c': 3.0, 'guard': {}}, 'robust_acceptance': {'initial_mechanical_angles_rad':
                  [0.0, 0.08726646259971646, 0.17453292519943292]}}}
DES = {'public': {'family': 'F-DES', 'margin': {'scale_c': 3.0, 'guard': {'relative_voltage': 0.01}}}}


def test_training_angle_rotation_matches_spec():
    from tasks.generators_v6 import common
    angles = TUN['public']['robust_acceptance']['initial_mechanical_angles_rad']
    seen = set()
    for k in range(60):
        extra = dict(step=k // 8 + 1, uid='u' * 64, sample_index=k % 8)
        th = V.training_theta(TUN, extra)
        assert th == common.training_angle(f"{extra['step']}|{extra['uid']}|{extra['sample_index']}", 'F-TUN')
        seen.add(th)
    assert seen == set(angles)                                  # 三个角都出现
    assert V.training_theta(DES, dict(step=1, uid='u', sample_index=0)) == 0.0


def test_score_modes_and_normalize():
    s = Stub(single(True, 0.5, 1.6))
    r = V.score(TUN, '{}', 'L3', 'single', dict(step=3, uid='a' * 64, sample_index=2, validation=False), s)
    assert s.calls[-1][0] == 'L3' and s.calls[-1][1] == V.training_theta(TUN, dict(step=3, uid='a' * 64, sample_index=2))
    assert r['reward'] == pytest.approx(V.reward_from_u(1.6, 3.0)) and r['l3_kind'] == 'single' and r['cost_cpu_s'] == 0.25 and r['theta0_rad'] == s.calls[-1][1]
    r = V.score(TUN, '{}', 'L1', 'single', dict(step=3, uid='a' * 64, sample_index=2), s)
    assert s.calls[-1] == ('L1', 0.0) and r['l3_kind'] == 'none'
    r = V.score(TUN, '{}', 'L3', 'single', dict(step=3, uid='a' * 64, sample_index=2, validation=True), s)
    assert s.calls[-1] == ('L3', 0.0)                           # 验证批单角度恒 0
    r = V.score(TUN, '{}', 'L3', 'robust', {}, s)
    assert r['l3_kind'] == 'robust' and r['theta0_rad'] is None and r['l3_calls'] == 3 and r['u_min'] == 1.3
    assert r['reward'] == pytest.approx(V.reward_from_u(1.3, 3.0)) and r['cost_cpu_s'] == 0.75
    r = V.score(DES, '{}', 'L1', 'main', {}, Stub(single(False, -1.0, None, 'rejected_input', 0, ['rejected_input'])))
    assert r['reward'] == 0.0 and r['l3_kind'] == 'none'


def test_infra_retried_then_zero():
    s = Stub(single(False, -1.0, None, 'infra_failure', 1, ['infra_failure']))
    rows = V.score_attempts(TUN, '{}', 'L3', 'single', dict(step=1, uid='b', sample_index=0), s)
    assert [r['attempt'] for r in rows] == [0, 1] and all(r['infra_failure'] and r['reward'] == 0.0 for r in rows)
    s = Stub(single(False, -0.2, -0.6, 'ok', 1, ['threshold:overshoot_percent']))
    rows = V.score_attempts(TUN, '{}', 'L3', 'single', dict(step=1, uid='b', sample_index=0), s)
    assert len(rows) == 1 and 0 < rows[0]['reward'] < 0.5          # 合法未通过：(0, 0.5) 内（V40）


# ---------------- 账本 v2 ----------------
def row(**kw):
    base = dict(schema='v2', taskset='r2m1-v6', lo_level='L1', run_id='run', training_seed=42, step=1, uid='u', group_id='g',
                sample_index=0, family='F-TUN', condition='C-hi', validation=False, level='L3', passed=True, reward=0.75,
                margin=0.5, u_min=1.6, theta0_rad=0.0, l3_kind='single', binding='overshoot_percent', failure_reasons=[],
                status='ok', infra_failure=False, attempt=0, parse_reason='ok', l3_calls=1, cost_cpu_s=0.2,
                scheduled_l3_fraction=1)
    base.update(kw); return base


def test_ledger_v2_validation():
    L.validate_row(row(), signed=False)
    LA.validate(row(), signed=False)                            # ledger_auth 钩子转到 v2
    bad = [dict(reward=1), dict(reward=1.2), dict(margin=float('nan')), dict(u_min='x'), dict(level='L4'),
           dict(lo_level='L3'), dict(family='F-EST'), dict(level='L1', l3_calls=1), dict(l3_kind='robust'),
           dict(failure_reasons=['b', 'a']), dict(passed=True, reward=0.3, margin=-0.4), dict(taskset='r2m1-v5'),
           dict(level='L3', l3_kind='none')]
    for kw in bad:
        with pytest.raises(ValueError):
            L.validate_row(row(**kw), signed=False)
    extra = row(); extra['foo'] = 1
    with pytest.raises(ValueError):
        L.validate_row(extra, signed=False)
    L.validate_row(row(validation=True, l3_kind='robust', theta0_rad=None, l3_calls=3), signed=False)
    L.validate_row(row(family='F-EST', level='main', l3_kind='none', l3_calls=0, theta0_rad=0.0), signed=False)
    with pytest.raises(ValueError):
        L.validate_mixed([row(), {k: v for k, v in row().items() if k not in L.V2_EXTRA}])


# ---------------- 批量入口（替身 worker） ----------------
class Inline:
    def map(self, fn, jobs):
        return list(map(fn, jobs))


def fake_worker(calls):
    """回答文本：'bad' 格式非法；'u:<lo u>:<L3 u>'；'infra' L3 基础设施失败。"""
    def worker(job):
        ref, text, extra, level, mode = job
        calls.append((extra['sample_index'], ref['family'], level, mode))
        def out(passed, margin, u, status='ok', reason='ok', l3=0, kind='none', theta=0.0, attempt=0):
            return dict(passed=passed, margin=margin, u_min=u, binding=None, failure_reasons=[] if passed else ['x'],
                        status=status, l3_calls=l3, theta0_rad=theta, l3_kind=kind, cost_cpu_s=0.1,
                        infra_failure=status == 'infra_failure', reward=V.reward_from_u(u, 3.0) if status != 'infra_failure' and u is not None else 0.0,
                        attempt=attempt, parse_reason=reason)
        l3 = level == 'L3'; kind = 'robust' if mode == 'robust' else ('single' if l3 else 'none')
        l3n = (3 if mode == 'robust' else 1) if l3 else 0
        theta = None if mode == 'robust' else 0.0
        if text == 'bad':
            return [out(False, -1.0, None, 'rejected_input', 'no_json_block', 0, kind, theta)]
        if text == 'infra' and l3:
            return [out(False, -1.0, None, 'infra_failure', 'ok', l3n, kind, theta, a) for a in (0, 1)]
        _, ulo, uhi = text.split(':') if text.startswith('u:') else ('u', '1', '1')
        u = float(uhi if l3 else ulo)
        return [out(u >= 0, math.tanh(u / 3), u, 'ok', 'ok', l3n, kind, theta)]
    return worker


@pytest.fixture
def batch(monkeypatch, tmp_path):
    monkeypatch.setattr(R, '_POISON', None, raising=False)
    monkeypatch.setattr(R, '_SESSIONS', set(), raising=False)
    monkeypatch.setattr(R, 'pool', lambda: Inline())
    monkeypatch.setattr(V, '_PREFLIGHT_OK', True, raising=False)
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setenv('R2_REWARD_LOG', str(tmp_path / 'rewards.jsonl'))
    monkeypatch.setenv('R2_RUN_ID', 'v6-test')
    monkeypatch.setenv('R2_N', str(N))
    calls = []
    monkeypatch.setattr(V, 'worker', fake_worker(calls))

    def go(texts_by_group, families, step=1, validation=False):
        sources, sols, refs, extras = [], [], [], []
        for g, (texts, fam) in enumerate(zip(texts_by_group, families)):
            ref = dict(family=fam, difficulty=1, seed=g, namespace='r2m1-v6', key_fingerprint='f' * 16)
            for i, t in enumerate(texts):
                sources.append(fam); sols.append(t); refs.append(json.dumps(ref))
                extras.append(dict(group_id=f'g{g}', step=step, sample_index=i, validation=validation, finish_reason='stop'))
        return R.compute_score_batch(sources, sols, refs, extras)
    return go, calls, tmp_path / 'rewards.jsonl'


def test_v5_default_untouched(monkeypatch):
    monkeypatch.delenv('R2_TASKSET', raising=False)
    assert R.taskset() == 'v5'
    monkeypatch.setenv('R2_TASKSET', 'v7')
    with pytest.raises(ValueError):
        R.taskset()


def test_c_hi_and_c_lo(batch, monkeypatch):
    go, calls, ledger = batch
    monkeypatch.setenv('R2_CONDITION', 'C-hi')
    rewards = go([['u:5:2'] * N, ['bad'] * N, ['u:0:0'] * N], ['F-TUN', 'F-DES', 'F-EST'])
    assert rewards[:N] == [pytest.approx(V.reward_from_u(2, 3))] * N and rewards[N:2 * N] == [0.0] * N
    assert {c[2] for c in calls if c[1] != 'F-EST'} == {'L3'} and {c[2] for c in calls if c[1] == 'F-EST'} == {'main'}
    rows = list(LA.read_rows(ledger, allow_incomplete=True))
    assert all(r['schema'] == 'v2' and r['lo_level'] == 'L1h' for r in rows)
    assert sum(r['l3_calls'] for r in rows) == N                 # 替身：F-DES 格式非法 0 次
    calls.clear(); monkeypatch.setenv('R2_CONDITION', 'C-lo')
    rewards = go([['u:5:2'] * N], ['F-TUN'], step=2)
    assert {c[2] for c in calls} == {'L1h'} and rewards[0] == pytest.approx(V.reward_from_u(5, 3))


@pytest.mark.parametrize('condition', ['C-mf-topk', 'C-mf-rand'])
def test_c_mf_selection(batch, monkeypatch, condition):
    go, calls, ledger = batch
    monkeypatch.setenv('R2_CONDITION', condition)
    texts = ['u:9:-5', 'u:8:1', 'bad', 'u:-2:3', 'u:1:1', 'u:9:2', 'u:0:0', 'u:-50:0']
    rewards = go([texts, ['u:1:1'] * N], ['F-TUN', 'F-EST'])
    l3 = sorted(c[0] for c in calls if c[2] == 'L3')
    assert len(l3) == 2 and 2 not in l3                          # 每组恰 k=2，格式非法不选，F-EST 不选
    if condition == 'C-mf-topk':
        assert l3 == [0, 5]                                     # u=9 并列两个，按哈希定序都入选
        assert rewards[0] == pytest.approx(V.reward_from_u(-5, 3))
    rows = list(LA.read_rows(ledger, allow_incomplete=True))
    assert all(r['scheduled_l3_fraction'] == 0.25 for r in rows)


def test_topk_uses_u_not_saturated_margin(batch, monkeypatch):
    """u=200 与 u=100 的 margin 都是 1.0（tanh 饱和）；按 u_min 排序仍可区分。"""
    go, calls, _ = batch
    monkeypatch.setenv('R2_CONDITION', 'C-mf-topk')
    texts = ['u:100:0', 'u:200:0', 'u:300:0', 'u:1:0', 'u:2:0', 'u:3:0', 'u:4:0', 'u:5:0']
    go([texts], ['F-TUN'])
    assert math.tanh(100 / 3) == math.tanh(300 / 3) == 1.0
    assert sorted(c[0] for c in calls if c[2] == 'L3') == [1, 2]


def test_validation_batch_robust(batch, monkeypatch):
    go, calls, ledger = batch
    monkeypatch.setenv('R2_CONDITION', 'C-lo')                  # 验证批一律按 C-hi 口径
    rewards = go([['u:3:2'], ['u:3:-1'], ['u:0:0']], ['F-TUN', 'F-DES', 'F-EST'], step=0, validation=True)
    modes = {(c[1], c[2], c[3]) for c in calls}
    assert ('F-TUN', 'L1h', 'single') in modes and ('F-TUN', 'L3', 'robust') in modes and ('F-EST', 'main', 'main') in modes
    assert rewards[0] == pytest.approx(V.reward_from_u(2, 3))
    rows = list(LA.read_rows(ledger, allow_incomplete=True))
    robust = [r for r in rows if r['l3_kind'] == 'robust']
    assert len(robust) == 2 and all(r['l3_calls'] == 3 and r['validation'] for r in robust)


def test_infra_circuit_breaker_and_poison(batch, monkeypatch):
    go, calls, _ = batch
    monkeypatch.setenv('R2_CONDITION', 'C-hi')
    with pytest.raises(RuntimeError, match='停止训练'):
        go([['infra'] * N], ['F-TUN'])
    with pytest.raises(RuntimeError, match='已失败'):
        go([['u:1:1'] * N], ['F-TUN'], step=2)


def test_rejects_v5_refs_under_v6(batch, monkeypatch):
    go, calls, _ = batch
    monkeypatch.setenv('R2_CONDITION', 'C-hi')
    ref = json.dumps(dict(family='F-TUN', difficulty=1, seed=0, namespace='r2m1-v5', key_fingerprint='f' * 16))
    extras = [dict(group_id='g', step=1, sample_index=i, finish_reason='stop') for i in range(N)]
    with pytest.raises(ValueError, match='命名空间'):
        R.compute_score_batch(['F-TUN'] * N, ['x'] * N, [ref] * N, extras)


def test_ledger_resume_and_audit(batch, monkeypatch):
    """账本 v2 走 v5 的会话/重放/审计逻辑：两步后 final_seal，audit_budget 与 v6 审计都能读。"""
    go, calls, ledger = batch
    monkeypatch.setenv('R2_CONDITION', 'C-mf-topk')
    go([['u:1:2'] * N, ['u:1:-1'] * N], ['F-TUN', 'F-DES'], step=1)
    go([['u:1:2'] * N, ['u:1:-1'] * N], ['F-TUN', 'F-DES'], step=2)
    R.Ledger(ledger).finalize()
    t = audit_budget.totals(ledger)
    assert t['train']['steps'] == 2 and t['train']['l3_calls'] == 2 * 4  # 替身：每次 L3 记 1 次，2 组 × k=2
    from rl.v6 import audit
    b = audit.breakdown(ledger)
    assert b['train|single|L3|F-TUN']['l3_calls'] == 4 and b['train|none|L1h|F-DES']['records'] == 2 * N
    p = audit.des_plateau(ledger)
    assert p['C-mf-topk|train|L1h|none']['passed'] == 2 * N


# ---------------- 真实判分（F-EST 不仿真） ----------------
def test_worker_real_est(tmp_path, monkeypatch):
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    tasks.configure()
    ref = [r for r in tasks.training_refs(1, 0)[0] if r['family'] == 'F-EST' and r['difficulty'] == 2][0]
    task, _ = tasks.generate(ref)                               # 1 次 L3（出题）
    truth = {k: task['hidden']['plant'][k] for k in task['public']['parameter_bounds']}
    text = f"推理\n```json\n{json.dumps(dict(parameters=truth))}\n```"
    extra = dict(step=1, uid=tasks.uid(ref), sample_index=0, finish_reason='stop')
    rows = V.worker((ref, text, extra, 'main', 'main'))
    assert len(rows) == 1 and rows[0]['passed'] and rows[0]['l3_calls'] == 0
    assert rows[0]['reward'] == pytest.approx(V.reward_from_u(1.0, 0.5)) == pytest.approx(5 / 6)   # 零误差 u = 1，EST scale_c = 0.5（V63）
    far = {k: v * 3.0 for k, v in truth.items()}                 # 合法但远离真值：u<0，奖励仍 > 0（V63）
    lo_b = task['public']['parameter_bounds']
    far = {k: min(max(v, lo_b[k][0]), lo_b[k][1]) for k, v in far.items()}
    r_far = V.worker((ref, f"```json\n{json.dumps(dict(parameters=far))}\n```", extra, 'main', 'main'))[-1]
    assert r_far['parse_reason'] == 'ok' and not r_far['passed'] and 0.0 < r_far['reward'] < 0.5
    rows = V.worker((ref, 'no block', extra, 'main', 'main'))
    assert rows[0]['reward'] == 0.0 and rows[0]['parse_reason'] == 'no_json_block'
    with pytest.raises(ValueError, match='V36'):
        V.worker((dict(ref, seed=10**9 + 1), text, extra, 'main', 'main'))


@pytest.mark.slow
def test_worker_real_des_levels(tmp_path, monkeypatch):
    """真实 F-DES：低保真级与 L3 单角度各判一次经典电压（≥2+4 次 L3 含出题）。"""
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    tasks.configure()
    ref = [r for r in tasks.training_refs(1, 0)[0] if r['family'] == 'F-DES' and r['difficulty'] == 2][0]
    task, _ = tasks.generate(ref)
    from tasks.generators_v6.baselines import classical
    text = f"```json\n{json.dumps(classical(task['public']))}\n```"
    extra = dict(step=1, uid=tasks.uid(ref), sample_index=0, finish_reason='stop')
    lo = V.worker((ref, text, extra, 'L1h', 'single'))[-1]
    hi = V.worker((ref, text, extra, 'L3', 'single'))[-1]
    assert lo['l3_calls'] == 0 and hi['l3_calls'] == 2 and hi['theta0_rad'] == 0.0
    low = V.worker((ref, '```json\n{"vdc_v": 10.5}\n```', extra, 'L1h', 'single'))[-1]   # V(1−δ)<10 V：合法、不通过、规格无 u（V63）
    assert low['parse_reason'] == 'ok' and low['u_min'] is None and 'lower_voltage_below_10V' in low['failure_reasons']
    assert low['reward'] > 0 and low['reward'] == pytest.approx(V.reward_from_u(-1 / task['public']['margin']['guard']['relative_voltage'], 3.0))
    for r in (lo, hi):
        L.validate_row(V.ledger_row(r, dict(extra, group_id='g', family='F-DES'), 'L3' if r is hi else 'L1h', 'C-hi',
                                    False, 1, 'L1h', 'run', 42), signed=False)


# ---------------- V47：签名覆盖 schema 字段 ----------------
def test_v47_signature_covers_schema():
    key = LA.ledger_key()
    sealed = LA.seal(row(), None)                               # v2 行（带 schema='v2'）
    LA.authenticate(sealed, key)
    flipped = dict(sealed, schema='v1')
    assert LA.signature(flipped, key) != sealed['sig']          # 签名内容含 schema：改 schema 签名即变
    with pytest.raises(ValueError):
        LA.authenticate(flipped, key)
    v1 = {k: v for k, v in row(reward=1).items() if k not in L.V2_EXTRA}
    v1_sealed = LA.seal(v1, None)
    LA.authenticate(v1_sealed, key)
    forged = dict(v1_sealed, schema='v2')                       # v1 行补上 schema=v2 → 验签失败
    assert LA.signature(forged, key) != v1_sealed['sig']
    with pytest.raises(ValueError):
        LA.authenticate(forged, key)
    # 只改 schema、其余字段按 v2 补齐并保留原签名 → 仍失败（签名不只是 schema 校验的副产品）
    upgraded = dict(v1_sealed, **{k: row()[k] for k in L.V2_EXTRA}, reward=1.0)
    with pytest.raises(ValueError, match='签名'):
        LA.authenticate(upgraded, key)


# ---------------- V66：账本 v1/v2 混写在写入端、read_ledger、audit.budget 都拒绝 ----------------
def _v1(sample_index=0, step=1):
    return dict(step=step, uid='uid0', group_id='g0', sample_index=sample_index, family='F-TUN', condition='C-hi', validation=False,
                level='L3', passed=True, reward=1, status='ok', infra_failure=False, attempt=0, parse_reason='ok', l3_calls=1,
                cost_cpu_s=0.1, scheduled_l3_fraction=1, run_id='run', training_seed=42)


def _v2(sample_index=0, step=1, condition='C-hi', level='L3', fraction=1):
    r = dict(passed=True, reward=0.6, margin=0.2, u_min=0.6, theta0_rad=0.0 if level == 'L3' else 0.0,
             l3_kind='single' if level == 'L3' else 'none', binding=None, failure_reasons=[], status='ok', infra_failure=False,
             attempt=0, parse_reason='ok', l3_calls=1 if level == 'L3' else 0, cost_cpu_s=0.1)
    e = dict(step=step, uid='uid0', group_id='g0', sample_index=sample_index, family='F-TUN')
    return V.ledger_row(r, e, level, condition, False, fraction, 'L1h', 'run', 42)


@pytest.mark.parametrize('order', ['v1_then_v2', 'v2_then_v1'])
def test_v66_writer_rejects_mixed(tmp_path, monkeypatch, order):
    monkeypatch.setattr(R, '_SESSIONS', set(), raising=False)
    monkeypatch.setattr(R, '_SCHEMAS', {}, raising=False)
    path = tmp_path / 'mixed.jsonl'
    first, second = (_v1, _v2) if order == 'v1_then_v2' else (_v2, _v1)
    led = R.Ledger(path)
    led.append(first(0))
    with pytest.raises(ValueError, match='V66'):                 # 同一会话
        led.append(second(1))
    led.append(first(1)); led.seal_step()
    R._SESSIONS.clear()                                        # 新会话（续跑进程）：首次追加读全量账本
    with pytest.raises(ValueError, match='V66'):
        R.Ledger(path).append(second(0, step=2))
    rows, _ = LA.read_ledger(path, allow_incomplete=True)       # 被拒的行没有写入
    assert {r.get('schema', 'v1') for r in rows if 'kind' not in r} == {'v1' if order == 'v1_then_v2' else 'v2'}


def _forge_mixed(path):
    """绕过写入端，直接用测试密钥逐行签出一个混写账本（模拟旧版本写入端或手工拼接）。"""
    rows = []
    for rec in (_v1(0), _v2(1)):
        rows.append(LA.seal(rec, rows[-1] if rows else None))
    rows.append(LA.control('seal', rows))
    rows.append(LA.control('final_seal', rows))
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def test_v66_reader_and_budget_reject_mixed(tmp_path, monkeypatch):
    from rl.v6 import audit
    mixed = tmp_path / 'mixed.jsonl'
    _forge_mixed(mixed)
    with pytest.raises(ValueError, match='V66'):
        LA.read_ledger(mixed)
    with pytest.raises(ValueError, match='V66'):
        audit_budget.totals(mixed)
    monkeypatch.setattr(R, '_SESSIONS', set(), raising=False)
    monkeypatch.setattr(R, '_SCHEMAS', {}, raising=False)
    mf = tmp_path / 'mf.jsonl'; led = R.Ledger(mf)
    for s in range(8):
        led.append(_v2(s, condition='C-mf-topk', level='L1h', fraction=0.25))
    led.seal_step(); led.finalize()
    with pytest.raises(ValueError):
        audit.budget(mixed, mf)
    v1only = tmp_path / 'v1.jsonl'; led = R.Ledger(v1only)    # 纯 v1（v5）账本也不能进 v6 预算审计
    for s in range(8):
        led.append(_v1(s))
    led.seal_step(); led.finalize()
    with pytest.raises(ValueError, match='v2'):
        audit.budget(v1only, mf)
    hi = tmp_path / 'hi.jsonl'; led = R.Ledger(hi)
    for s in range(8):
        led.append(_v2(s))
    led.seal_step(); led.finalize()
    assert audit.budget(hi, mf)['ledgers'] == dict(lo_level='L1h', candidate_condition='C-mf-topk')
