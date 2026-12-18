"""v6 S2：按条件的提示、public 原样、低保真级说明对源码、提交长度上限。真实仿真只有 1 道 F-EST 出题（1 次 L3）。"""
import json
import re
from pathlib import Path
import pytest

from rl.v6 import prompt as P, parse, fidelity, tasks

ROOT = Path(__file__).resolve().parents[2]
FENCE = '```'


@pytest.fixture(scope='module')
def est_task(tmp_path_factory):
    import os
    tasks.configure()
    old = os.environ['R2_CACHE_DIR']
    os.environ['R2_CACHE_DIR'] = str(tmp_path_factory.mktemp('v6cache'))
    try:
        ref = [r for r in tasks.training_refs(1, 0)[0] if r['family'] == 'F-EST' and r['difficulty'] == 5][0]
        yield tasks.generate(ref)[0]
    finally:
        os.environ['R2_CACHE_DIR'] = old


def test_public_embedded_verbatim_and_digest_matches(est_task):
    for condition in P.VARIANT_OF:
        msgs = P.render_prompt(est_task['public'], condition)
        pub, text = P.public_from_prompt(msgs)
        assert pub == est_task['public']
        from tasks.generators_v6.common import public_digest
        assert public_digest(pub) == est_task['hidden']['public_sha256']
        assert text == json.dumps(est_task['public'], ensure_ascii=False, sort_keys=True, allow_nan=False)


def test_user_message_identical_across_conditions_and_no_hidden(est_task):
    users = {P.render_prompt(est_task['public'], c)[1]['content'] for c in P.VARIANT_OF}
    assert len(users) == 1
    text = json.dumps([P.render_prompt(est_task['public'], c) for c in P.VARIANT_OF], ensure_ascii=False)
    tokens = [float(t) for t in re.findall(r'-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', text)]
    for value in est_task['hidden']['plant'].values():
        if isinstance(value, float):
            assert repr(value) not in text
            assert not any(t != 0 and abs(t / value - 1) < 1e-9 for t in tokens)
    with pytest.raises(ValueError):
        P.render_prompt(est_task, 'C-hi')                      # 完整任务（含 hidden）被拒
    with pytest.raises(ValueError):
        P.render_prompt(est_task['public'], 'C-proxy')


def test_condition_texts_truthful():
    hi = P.system_text('hi'); lo = P.system_text('lo'); mf = P.system_text('mf')
    for s in (hi, lo, mf):
        assert P.ACCEPTANCE in s and '最终评测' in s and 'L3' in s and '待阶梯 v2' not in s
    assert f"由 {fidelity.describe('L3')['name']} 计算" in hi and 'L1' not in hi.split('L3 控制器细节')[0]
    assert '验收按 L3，奖励按 L3' in hi
    l1h = fidelity.describe('L1h')['name']
    assert f'由 {l1h} 计算，不是 L3' in lo and '验收按 L3，奖励按 L1h' in lo        # V41 措辞（V48：低保真级 L1h）
    assert l1h in mf and '验收按 L3，奖励主要按 L1h' in mf and '一部分改用 L3' in mf and 'topk' not in mf and '随机' not in mf
    assert P.render_prompt({'family': 'F-DES', 'x': 1}, 'C-mf-rand') == P.render_prompt({'family': 'F-DES', 'x': 1}, 'C-mf-topk')
    assert P.template_version('lo') == 'r2-single-turn-v6-lo'
    lo_l1 = P.system_text('lo', 'L1')                         # 对照：显式 L1
    assert '奖励按 L1。' in lo_l1 and 'Vdc/√3（L3 为' in lo_l1


def test_lo_level_parameter(monkeypatch):
    assert fidelity.lo_level() == 'L1h' and fidelity.LO_DEFAULT == 'L1h'
    monkeypatch.setenv('R2_LO_LEVEL', 'L1')
    assert fidelity.lo_level() == 'L1'
    for bad in ('L2h', 'L3', 'L4', 'L2'):
        monkeypatch.setenv('R2_LO_LEVEL', bad)
        with pytest.raises(ValueError):
            fidelity.lo_level()
    assert fidelity.reward_lo_levels() == ('L1', 'L1h')
    from rl.v6 import ledger
    assert set(ledger.LEVELS) == {'L1', 'L1h', 'L3', 'L2', 'L2h', 'main'} and set(ledger.LO_LEVELS) == {'L1', 'L1h'}
    # V58：加一个级别只改说明表（模拟）——奖励逻辑不变即可选用
    monkeypatch.setitem(fidelity.LEVELS, 'L1hq', dict(fidelity.LEVELS['L1h'], short='L1hq', name='L1hq（测试）'))
    assert fidelity.lo_level('L1hq') == 'L1hq' and 'L1hq' in fidelity.reward_lo_levels() and 'L1hq' in fidelity.ledger_levels()
    assert fidelity.levels_for('C-hi', 'L1h') == ('L3', False) and fidelity.levels_for('C-mf-topk', 'L1h') == ('L1h', True)


def test_l1h_description_matches_sources_and_conventions():
    """L1h 说明的每个事实对源码与题面 conventions 核对；系统消息不得与 conventions 矛盾（V48/V50）。"""
    v2 = (ROOT / 'env/fidelity_v2/__init__.py').read_text()
    c = (ROOT / 'env/fidelity_v2/l1h_sim.c').read_text()
    cfg = json.loads((ROOT / 'vendor/pmsm_svpwm_native/configuration.json').read_text())
    p = cfg['controller_parameters']
    from tasks.generators_v6.common import LADDER_TEXT, CONVENTIONS
    text = fidelity.describe('L1h')['description']
    facts = fidelity.describe('L1h')['facts']
    assert '#include "pmsm_control.h"' in c and facts['same_controller_header'] == 'pmsm_control.h' and '同一份控制器' in text
    assert p[14] == 0.94 == facts['voltage_limit_factor'] and '0.94·Vdc/√3' in text and '0.94·Vdc/√3' in LADDER_TEXT
    assert p[16] == 10 == facts['speed_divider'] and '10 分频' in text and '10 分频' in LADDER_TEXT
    assert p[17] == 0.25 == facts['iir_alpha'] and 'IIR(α=0.25)' in text and 'IIR(α=0.25)' in LADDER_TEXT
    assert 'PERIOD_S = 1e-4' in v2 and facts['period_s'] == 1e-4 and '100 µs' in text
    # L1h：死区只在 L2h 默认开，量化标志默认关
    assert "dead = o.get('deadtime', level == 'L2h')" in v2 and "o.get('quantize_current')" in v2
    assert facts['deadtime'] is False and facts['quantization'] is False and '不含 PWM 开关纹波、1 µs 死区' in text and '量化' in text
    assert "'L1h': 0.94" in v2
    assert 'L1h＝与 L3 同一份控制器与时序' in LADDER_TEXT and '不含开关纹波、死区与量化' in LADDER_TEXT and LADDER_TEXT in CONVENTIONS
    assert '周期中点采样' in text and '周期中点采样' in LADDER_TEXT and '1 拍角度前推' in text
    # 不出现阶梯 v1 的 L1 描述（与 conventions 中"L1 仅作对照"不矛盾）
    for v in ('lo', 'mf'):
        s = P.system_text(v)
        assert '真实机械转速' not in s and 'Vdc/√3（L3 为' not in s and '只在初始机械角 0' in s
    # 判分层：L1h 只接受 θ0=0（V49）
    from verifiers.generated_v6.common import check_call, Rejected
    with pytest.raises(Rejected):
        check_call({'public': {'version': 'r2m1-v6', 'family': 'F-TUN'}}, 'F-TUN', 'L1h', 0.1)


def test_l1_description_matches_sources():
    """L1(v1) 说明的每个事实对源码核对（阶梯 v2 定稿后 L1h 需同样的测试）。"""
    fid = (ROOT / 'env/fidelity/__init__.py').read_text()
    dq = (ROOT / 'env/pmsm_env/dq_model.py').read_text()
    text = fidelity.describe('L1')['description']
    assert "control_step_s=1e-4" in fid and "substeps=1 if level=='L1'" in fid and "'avg_sqrt3' if level=='L1'" in fid and '100 µs' in text
    assert "limit=vdc/math.sqrt(3)*(1 if mode=='avg_sqrt3'" in dq and 'Vdc/√3' in text
    # 速度 PI 每个控制步执行、误差用真实机械转速 w（无编码器差分/IIR）
    assert "error=ref*2*math.pi/60-w" in dq and "iq_raw=g['kp_speed_a_per_rad_s']*error+z[2]" in dq and '真实机械转速' in text
    # 前馈解耦用 bench 标称（nominal），与 L3 控制器内置标称同一组
    assert "we*nominal.lq_h*q" in dq and "nominal.psi_f_wb" in dq and '前馈解耦' in text
    facts = fidelity.describe('L1')['facts']
    assert facts['substeps'] == 1 and facts['voltage_limit_mode'] == 'avg_sqrt3' and facts['control_step_s'] == 1e-4


@pytest.mark.parametrize('size,reason', [(100, 'ok'), (4096, 'ok'), (4097, 'submission_too_long')])
def test_submission_length_cap(size, reason):
    body = '{"vdc_v":200' + ' ' * (size - len('{"vdc_v":200}')) + '}'
    assert len(body.encode()) == size
    raw, obj, why = parse.strict_submission(f'推理\n{FENCE}json\n{body}\n{FENCE}')
    assert why == reason and (obj is None) == (reason != 'ok')


def test_parse_v3_reasons_preserved():
    assert parse.strict_submission('no block')[2] == 'no_json_block'
    assert parse.strict_submission(f'{FENCE}json\n{{"a":1}}\n{FENCE}', 'length')[2] == 'truncated_by_length'
    raw, obj, why = parse.strict_submission(f'{FENCE}json\n{{"a":1,"a":2}}\n{FENCE}')
    assert raw is not None and obj is None and not parse.format_ok(raw, obj, why)
    # 多字节字符按 UTF-8 字节计
    body = '{"k":"' + '电' * 1400 + '"}'
    assert parse.strict_submission(f'{FENCE}json\n{body}\n{FENCE}')[2] == 'submission_too_long'
