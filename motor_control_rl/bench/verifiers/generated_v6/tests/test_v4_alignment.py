"""第 3.2 版与第 4 版对齐的性质测试（替身 evaluate，不仿真）：
bytes 拒绝（M1）、题面摘要核对（§1.2.8）、指标类型（L2）、V18 graded（只判不计）、V25 增益框读题面、两个 null 键。"""
import collections
import copy
import math
import random

import numpy as np
import pytest

from tasks.generators_v6 import common as G
from verifiers.generated_v6 import robust_score, score
from verifiers.generated_v6.common import TUN_METRICS, public_digest, canonical_dumps
from .conftest import tun_metrics, des_point, seal

GOOD = {'F-TUN': {'gains': {'kp_speed_a_per_rad_s': 1.0}}, 'F-DES': {'vdc_v': 200.0}}
WINDOW_GRADED = ['overshoot_percent', 'settling_time_s', 'peak_sampled_current_vector_a']
WINDOW_BOUNDS = {'kp_d_v_per_a': [0, 300], 'kp_q_v_per_a': [0, 300], 'ki_current_v_per_a_s': [0, 30000],
                 'current_tracking_per_s': [0, 10000], 'kp_speed_a_per_rad_s': [0, 1000], 'ki_speed_a_per_rad': [0, 200000],
                 'speed_tracking_per_s': [0, 2000]}


def window(task, graded=WINDOW_GRADED, sat=None, bounds=WINDOW_BOUNDS):
    t = copy.deepcopy(task)
    t['public']['margin']['graded'] = copy.deepcopy(graded)
    t['public']['tuning_mode'] = 'window'
    t['public']['gain_bounds'] = copy.deepcopy(bounds)
    if sat is not None:
        t['public']['limits']['voltage_saturation_fraction'] = sat
    return seal(t)


def est_good(est_task):
    return {'parameters': dict(est_task['hidden']['plant'])}


# ---------------- §1.2.1 M1：只收 str / dict ----------------
NON_STR_DICT = [b'{"gains":{"kp_d_v_per_a":1}}', bytearray(b'{"gains":{"kp_d_v_per_a":1}}'),
                memoryview(b'{"gains":{"kp_d_v_per_a":1}}'), '﻿{"gains":{"kp_d_v_per_a":1}}'.encode('utf-8'),
                '{"gains":{"kp_d_v_per_a":1}}'.encode('utf-16'), collections.OrderedDict(gains={'kp_d_v_per_a': 1.0}),
                ('gains',), 1.0]


class StrSub(str):
    pass


class DictSub(dict):
    pass


@pytest.mark.parametrize('sub', NON_STR_DICT + [StrSub('{"gains":{"kp_d_v_per_a":1}}'), DictSub(gains={'kp_d_v_per_a': 1.0})])
def test_only_str_or_dict_accepted(sub, tun_task, des_task, est_task, fake):
    fake.default = tun_metrics()
    for task in (tun_task, des_task, est_task):
        for lvl in ('L1', 'L3'):
            r = score(task, sub, lvl)
            assert r['status'] == 'rejected_input' and r['failure_reasons'] == ['rejected_input'] and r['l3_calls'] == 0
            assert r['margin'] == -1 and r['u_min'] is None
        rr = robust_score(task, sub)
        assert rr['l3_calls'] == 0 and rr['robust_passed'] is False
    assert fake.calls == []


def test_str_and_dict_still_accepted(tun_task, fake):
    fake.default = tun_metrics()
    a = score(tun_task, '{"gains":{"kp_speed_a_per_rad_s":1.0}}', 'L1')
    b = score(tun_task, {'gains': {'kp_speed_a_per_rad_s': 1.0}}, 'L1')
    assert a['passed'] and b['passed'] and a['u_min'] == b['u_min'] and len(fake.calls) == 2


# ---------------- §1.2.8 题面摘要 ----------------
def _digest_cases(task):
    out = []
    t = copy.deepcopy(task); del t['hidden']['public_sha256']; out.append(('missing', t))
    t = copy.deepcopy(task); t['hidden']['public_sha256'] = '0' * 64; out.append(('wrong', t))
    t = copy.deepcopy(task); t['hidden']['public_sha256'] = t['hidden']['public_sha256'].upper(); out.append(('upper', t))
    t = copy.deepcopy(task); t['hidden']['public_sha256'] = None; out.append(('null', t))
    t = copy.deepcopy(task); t['hidden']['public_sha256'] = bytes.fromhex(t['hidden']['public_sha256']); out.append(('bytes', t))
    t = copy.deepcopy(task); t['public']['prompt'] = t['public'].get('prompt', '') + ' '; out.append(('public_edited', t))
    t = copy.deepcopy(task); t['public']['_extra_nan'] = float('nan'); out.append(('public_nan_unsealable', t))
    return out


@pytest.mark.parametrize('family', ['F-TUN', 'F-DES', 'F-EST'])
def test_public_digest_checked(family, tun_task, des_task, est_task, fake):
    task = {'F-TUN': tun_task, 'F-DES': des_task, 'F-EST': est_task}[family]
    good = est_good(est_task) if family == 'F-EST' else GOOD[family]
    fake.default = tun_metrics() if family == 'F-TUN' else des_point()
    for name, t in _digest_cases(task):
        for lvl in ('L1', 'L3'):
            r = score(t, good, lvl)
            assert r['status'] == 'infra_failure' and r['failure_reasons'] == ['infra_failure'], name
            assert r['l3_calls'] == 0 and r['u_min'] is None and r['margin'] == -1 and r['binding'] is None, name
            if family == 'F-DES':
                assert r['des_vhat'] is None and r['des_sign_conflict'] is None
        rr = robust_score(t, good)
        if family == 'F-EST':
            assert rr['per_angle'] == [] and rr['failure_reasons'] == ['infra_failure']
        else:   # §1.2.8：稳健不单独核对，K 个角各自核对、各记 infra_failure、0 次 L3（B4）
            K = len(task['public']['robust_acceptance']['initial_mechanical_angles_rad'])
            assert len(rr['per_angle']) == K and all(x['status'] == 'infra_failure' for x in rr['per_angle']), name
            assert rr['l3_calls'] == 0 and rr['failure_reasons'] == ['infra_failure'] and rr['u_mean'] is None
    assert fake.calls == []


def test_digest_checked_after_input_rules(tun_task, fake):
    """§1.2.8 在 1–6 条之后：非法提交 + 摘要不符 → rejected_input（不是 infra_failure）。"""
    t = copy.deepcopy(tun_task); t['hidden']['public_sha256'] = '0' * 64
    assert score(t, b'{}', 'L1')['status'] == 'rejected_input'
    assert score(t, GOOD['F-TUN'], 'L4')['status'] == 'rejected_input'
    assert score(t, GOOD['F-TUN'], 'L1')['status'] == 'infra_failure'


def test_digest_definition_matches_trusted_common():
    """自写 dumps 与可信端 §11.3 无关；只与规格 §8.7 的参数逐字节一致（对拍 json.dumps 的显式参数，含非 ASCII 与键序）。"""
    import hashlib, json
    x = {'b': [1, 2.5, '电机'], 'a': {'z': None, 'y': True}, 'c': 1e-06}
    assert canonical_dumps(x) == '{"a":{"y":true,"z":null},"b":[1,2.5,"电机"],"c":1e-06}'
    assert public_digest(x) == hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                                                         allow_nan=False).encode('utf-8')).hexdigest()


# ---------------- L2：指标类型 ----------------
@pytest.mark.parametrize('conv', [int, float, np.float64])
def test_metric_numeric_types(conv, tun_task, fake):
    m = tun_metrics(overshoot=3.0, settling=.40, sse=-1.0, current=10.0, sat=0.0)
    m['metrics'] = {k: (conv(v) if conv is not int or float(v).is_integer() else v) for k, v in m['metrics'].items()}
    fake.default = m
    r = score(tun_task, GOOD['F-TUN'], 'L3')
    assert r['passed'] and r['u_min'] is not None


# ---------------- §3.1 V18 ----------------
def test_v18_spec_example(tun_task, fake):
    """规格 §3.1 V18 算例（3 档，饱和上限 0.06）。"""
    legacy = window(tun_task, graded=list(TUN_METRICS), sat=0.06, bounds=tun_task['public']['gain_bounds'])
    win = window(tun_task, sat=0.06, bounds=tun_task['public']['gain_bounds'])
    fake.default = tun_metrics(overshoot=0.0, settling=0.1, sse=-0.5, current=1.0, sat=0.0)
    r_old = score(legacy, GOOD['F-TUN'], 'L1'); r_new = score(win, GOOD['F-TUN'], 'L1')
    assert r_old['u_min'] == pytest.approx(12.0) and r_old['binding'] == 'voltage_saturation_fraction'
    assert r_new['u_min'] == pytest.approx(19.2) and r_new['binding'] == 'overshoot_percent' and r_new['passed']
    assert r_new['margin'] == pytest.approx(math.tanh(19.2 / 3))
    fake.default = tun_metrics(overshoot=0.0, settling=0.1, sse=8.0, current=1.0, sat=0.0)
    r = score(win, GOOD['F-TUN'], 'L1')
    assert r['u_min'] == pytest.approx(-20.0) and r['binding'] == 'steady_state_error_rpm'
    assert r['failure_reasons'] == ['threshold:steady_state_error_rpm'] and not r['passed']


def test_v18_ungraded_exactly_at_threshold_not_counted(tun_task, fake):
    t = window(tun_task, sat=0.06)
    fake.default = tun_metrics(overshoot=1.0, settling=.20, sse=-7.0, current=10.0, sat=0.06)   # 稳态误差、饱和恰在阈值上
    r = score(t, GOOD['F-TUN'], 'L1')
    assert r['passed'] and r['u_min'] == pytest.approx((3.84 - 1.0) / 0.2) and r['binding'] == 'overshoot_percent'
    fake.default = tun_metrics(overshoot=3.84, settling=.20, sse=-1.0, current=10.0, sat=0.0)  # graded 恰在阈值 → u=0、通过
    r = score(t, GOOD['F-TUN'], 'L1')
    assert r['passed'] and r['u_min'] == 0.0 and r['binding'] == 'overshoot_percent'


def test_v18_v14_with_settling_not_graded(tun_task, fake):
    t = window(tun_task, graded=['overshoot_percent'])
    fake.default = tun_metrics(settling=None)
    r = score(t, GOOD['F-TUN'], 'L1')
    assert r['failure_reasons'] == ['settling_not_reached'] and r['binding'] == 'settling_time_s'
    assert r['u_min'] == pytest.approx((0.54 - 0.8) / 0.015)


def test_v18_missing_ungraded_metric_still_undefined(tun_task, fake):
    t = window(tun_task)
    m = tun_metrics(); m['metrics']['voltage_saturation_fraction'] = None
    fake.default = m
    r = score(t, GOOD['F-TUN'], 'L1')
    assert r['failure_reasons'] == ['metric_missing:voltage_saturation_fraction'] and r['u_min'] is None and r['margin'] == -1


@pytest.mark.parametrize('graded', [[], None, 'overshoot_percent', ['overshoot'], [1], ['overshoot_percent', None],
                                    ('overshoot_percent',), {'overshoot_percent': 1}, 'missing', [['overshoot_percent']],
                                    ['Overshoot_percent'], [True], ['overshoot_percent', 'overshoot_percent']])
def test_v18_invalid_graded_is_task_corrupt(graded, tun_task, fake):
    t = copy.deepcopy(tun_task)
    if graded == 'missing':
        del t['public']['margin']['graded']
    else:
        t['public']['margin']['graded'] = graded
    try:
        seal(t)
    except (TypeError, ValueError):
        pytest.skip('无法序列化的 graded（tuple 会序列化为列表，不会到这里）')
    fake.default = tun_metrics()
    r = score(t, GOOD['F-TUN'], 'L3')
    assert r['status'] == 'infra_failure' and r['failure_reasons'] == ['infra_failure'] and r['l3_calls'] == 0
    rr = robust_score(t, GOOD['F-TUN'])
    assert len(rr['per_angle']) == 3 and rr['l3_calls'] == 0 and rr['failure_reasons'] == ['infra_failure']
    if graded == ('overshoot_percent',):      # 序列化后题面摘要与 JSON 列表一致；但 Python 对象是 tuple → 按字面判非法
        assert r['status'] == 'infra_failure'
    assert fake.calls == []


@pytest.mark.parametrize('graded', [['overshoot_percent', 'overshoot_percent'],
                                    ['overshoot_percent', 'settling_time_s', 'peak_sampled_current_vector_a', 'settling_time_s']])
def test_v28_duplicates_are_task_corrupt(graded, tun_task, fake):
    """V28：graded 无重复；重复 = 任务损坏，仿真前发现，单角度与 K 角都 0 次 L3。"""
    t = window(tun_task, graded=graded)
    fake.default = tun_metrics(overshoot=3.0)
    for lvl in ('L1', 'L3'):
        r = score(t, GOOD['F-TUN'], lvl)
        assert r['status'] == 'infra_failure' and r['failure_reasons'] == ['infra_failure'] and r['l3_calls'] == 0
    rr = robust_score(t, GOOD['F-TUN'])
    assert len(rr['per_angle']) == 3 and rr['l3_calls'] == 0 and all(x['status'] == 'infra_failure' for x in rr['per_angle'])
    assert fake.calls == []


@pytest.mark.parametrize('mutate', ['window', 'legacy', 'garbage', 'delete'])
def test_v28_tuning_mode_not_read(mutate, tun_task, fake):
    """V28：判分不读 tuning_mode——改动/删除（摘要随之一致）不改变判分结果。"""
    base = window(tun_task)
    t = copy.deepcopy(base)
    if mutate == 'delete':
        del t['public']['tuning_mode']
    else:
        t['public']['tuning_mode'] = {'garbage': 123}.get(mutate, mutate)
    seal(t)
    fake.default = tun_metrics(overshoot=3.0)
    a = score(base, GOOD['F-TUN'], 'L3'); b = score(t, GOOD['F-TUN'], 'L3')
    for k in ('passed', 'margin', 'u_min', 'binding', 'failure_reasons', 'status', 'l3_calls'):
        assert a[k] == b[k], k


@pytest.mark.parametrize('variant', ['upper', 'trailing_space', 'trailing_newline', 'leading_space', 'prefix_sha256', 'strsub'])
def test_v28_digest_exact_lowercase(variant, tun_task, fake):
    class S(str):
        pass
    h = tun_task['hidden']['public_sha256']
    bad = {'upper': h.upper(), 'trailing_space': h + ' ', 'trailing_newline': h + '\n', 'leading_space': ' ' + h,
           'prefix_sha256': 'sha256:' + h, 'strsub': S(h)}[variant]
    t = copy.deepcopy(tun_task); t['hidden']['public_sha256'] = bad
    fake.default = tun_metrics()
    r = score(t, GOOD['F-TUN'], 'L3')
    assert r['status'] == 'infra_failure' and r['l3_calls'] == 0 and fake.calls == []


def test_v18_u_sign_equals_pass_random(tun_task, fake):
    """u ≥ 0 ⇔ passed，对任意非空 graded 子集与随机指标（含恰在阈值上）。"""
    rnd = random.Random(4)
    L = tun_task['public']['limits']
    thr = dict(overshoot_percent=L['overshoot_percent'], settling_time_s=L['settling_time_s'], steady_state_error_rpm=7.0,
               peak_sampled_current_vector_a=L['peak_sampled_current_vector_a'], voltage_saturation_fraction=L['voltage_saturation_fraction'])
    for i in range(400):
        g = [m for m in TUN_METRICS if rnd.random() < .5] or ['settling_time_s']
        t = window(tun_task, graded=g, bounds=tun_task['public']['gain_bounds'])
        vals = {m: thr[m] * rnd.choice([0.0, 0.5, 1.0, 1.0, 1.02, 1.5]) for m in TUN_METRICS}
        vals['steady_state_error_rpm'] *= rnd.choice([-1, 1])
        fake.default = dict(status='ok', metrics=dict(vals, mean_speed_rpm=700.0))
        r = score(t, GOOD['F-TUN'], 'L1')
        assert (r['u_min'] >= 0) == r['passed'], (g, vals, r)
        ug = [(thr[m] - abs(vals[m])) / tun_task['public']['margin']['guard'][m] for m in TUN_METRICS]
        expect = min([u for m, u in zip(TUN_METRICS, ug) if m in g] + [u for m, u in zip(TUN_METRICS, ug) if m not in g and u < 0])
        assert r['u_min'] == pytest.approx(expect, abs=1e-12)


# ---------------- V25：增益框读题面 ----------------
def test_v25_window_bounds_read_from_public(tun_task, fake):
    t = window(tun_task)
    fake.default = tun_metrics()
    ok = [{'kp_speed_a_per_rad_s': 999.0}, {'kp_speed_a_per_rad_s': 1000}, {'kp_speed_a_per_rad_s': 1000.0},
          {'ki_speed_a_per_rad': 200000.0}, {'speed_tracking_per_s': 2000}, {'current_tracking_per_s': 10000.0},
          {'kp_speed_a_per_rad_s': 0}, {'kp_speed_a_per_rad_s': -0.0}, {'kp_speed_a_per_rad_s': 41.0},
          {k: v[1] for k, v in WINDOW_BOUNDS.items()}, {k: v[0] for k, v in WINDOW_BOUNDS.items()}]
    bad = [{'kp_speed_a_per_rad_s': math.nextafter(1000.0, math.inf)}, {'ki_speed_a_per_rad': 200000.00001},
           {'speed_tracking_per_s': 2000.0001}, {'current_tracking_per_s': 10001}, {'kp_speed_a_per_rad_s': -5e-324},
           {'kp_d_v_per_a': 300.0000001}]
    for g in ok:
        n = len(fake.calls)
        r = score(t, {'gains': g}, 'L1')
        assert r['status'] == 'ok' and len(fake.calls) == n + 1, g
    for g in bad:
        n = len(fake.calls)
        r = score(t, {'gains': g}, 'L1')
        assert r['status'] == 'rejected_input' and len(fake.calls) == n, g
    # legacy 框（v5）：Kp_speed 41 超界
    assert score(tun_task, {'gains': {'kp_speed_a_per_rad_s': 41.0}}, 'L1')['status'] == 'rejected_input'
    assert score(tun_task, {'gains': {'kp_speed_a_per_rad_s': 40.0}}, 'L1')['status'] == 'ok'
    # 题面框改成别的数也照读（不写死任何一组）
    t2 = window(tun_task, bounds=dict(WINDOW_BOUNDS, kp_speed_a_per_rad_s=[5.0, 6.0]))
    assert score(t2, {'gains': {'kp_speed_a_per_rad_s': 4.99}}, 'L1')['status'] == 'rejected_input'
    assert score(t2, {'gains': {'kp_speed_a_per_rad_s': 5.0}}, 'L1')['status'] == 'ok'


def test_window_submission_passes_merged_gains(tun_task, fake):
    t = window(tun_task)
    fake.default = tun_metrics()
    score(t, {'gains': {'kp_speed_a_per_rad_s': 777.0}}, 'L3', 0.08726646259971646)
    c = fake.calls[-1]
    assert c['submission'] == {'gains': {**t['public']['default_gains'], 'kp_speed_a_per_rad_s': 777.0}}
    assert c['theta0'] == 0.08726646259971646 and c['level'] == 'L3'


# ---------------- 两个 null 键（§4.2） ----------------
@pytest.mark.parametrize('mutate', ['delete', 'empty', 'nan', 'not_list'])
def test_des_single_has_null_keys_when_angles_unknown(mutate, des_task, fake):
    t = copy.deepcopy(des_task)
    if mutate == 'delete':
        del t['public']['robust_acceptance']
    else:
        t['public']['robust_acceptance']['initial_mechanical_angles_rad'] = {'empty': [], 'nan': [float('nan')], 'not_list': 0.0}[mutate]
    r = robust_score(t, GOOD['F-DES'])
    s = r['single']
    assert 'des_vhat' in s and 'des_sign_conflict' in s and s['des_vhat'] is None and s['des_sign_conflict'] is None
    assert s['level'] == 'L3' and s['binding'] is None and s['consistency_l3_calls'] == 0 and r['per_angle'] == [] and r['angles'] == []
    assert fake.calls == []
