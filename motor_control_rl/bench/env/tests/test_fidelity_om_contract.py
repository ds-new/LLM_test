"""L4（fidelity_om）输入/输出契约与 env/fidelity.evaluate 对齐（只读调用 L0/L1/L3 校验路径作对照，不运行 L3 仿真）。
om_envint：由 om_work/l4/tests/test_contract.py 迁入（导入改为包内 fidelity_om.testing / paths；断言不变）。"""
import json
import pytest
import fidelity
import fidelity_om as L4
from fidelity_om import physics
from fidelity_om.testing import B02, reference_metrics, b02 as _b02
from fidelity_om.paths import SCRIPTS


@pytest.fixture(scope='module')
def fixture_metrics():
    return reference_metrics()

class Never:   # 任何真正运行都算错误
    platform = 'never'; supported_methods = ('rk4-segments', 'cvode'); default_method = 'rk4-segments'
    def build_tag(self): return 'pmsmdrive-test'
    def run(self, items): raise AssertionError('不应运行后端')

def ev(*a, **k):
    k.setdefault('backend', Never()); return L4.evaluate(*a, **k)

def test_top_level_fields_superset_of_L3(tmp_path):
    ref = fidelity.evaluate(None, {'duration_s': .01}, {}, 'L1')
    r = ev(None, {'duration_s': .01}, {}, 'L3', cache=L4.ResultCache(tmp_path))
    assert set(ref) <= set(r) and set(r) - set(ref) == {'l4_call', 'l4'}
    assert r['status'] == 'rejected_input' and r['level'] == 'L4' and r['l3_call'] is False and r['l4_call'] is False

def test_metric_keys_identical_to_L3(tmp_path, fixture_metrics):
    ref = fidelity.evaluate(None, {'duration_s': .05}, {}, 'L1')
    m = L4._metrics(fixture_metrics, .8)
    assert list(m) == list(ref['metrics'])          # 键与顺序都相同
    assert m['window'] == {'start_s_exclusive': .7, 'end_s_inclusive': .8, 'method': 'arithmetic'}

@pytest.mark.parametrize('plant,scenario,submission,kw', [
    ({'rs_ohm': -1}, {}, {}, {}),                                   # validated_plant
    ({'pole_pairs': 3}, {}, {}, {}),
    (None, {'bogus': 1}, {}, {}),                                   # SCENARIO_SCHEMA 额外字段
    (None, {'deadtime_s': 2e-6}, {}, {}),                           # SWITCH_SCHEMA 死区域
    (None, {'duration_s': .00015}, {}, {}),                         # 100 µs 整数倍
    (None, {'gains': {}}, {}, {}),                                  # gains 只放 submission
    (None, {}, {'gains': {'kp_d_v_per_a': -1}}, {}),
    (None, {}, {'id_reference_a': 250.0}, {}),                      # om_integrate r3：id* 已支持，合法域 ±200（native.py:21）
    (None, {}, {}, {'return_series': ['bogus']}),
    (None, {}, {}, {'options': {'solver': {'method': 'cvode', 'tolerance': 1e-3}}}),
    (None, {}, {}, {'options': {'solver': {'tolerance': 1e-10}}}),  # om_integrate r3：默认 FMU 引擎没有容差，不静默忽略
    (None, {}, {}, {'options': {'solver': {'method': 'dassl'}}}),   # queue/Never 不支持 dassl
    (None, {}, {}, {'options': {'physics': {'bogus': True}}}),
    (None, {}, {}, {'options': {'physics': {'iron_loss': {'bogus': 1}}}}),  # om_physics r3：未知参数不得静默忽略
    (None, {}, {}, {'options': {'physics': {'iron_loss': {'k_manuf': -1.0}}}}),  # 越界（om_params r5：r3 的 kb 拆成 k_fe_hyst/k_fe_eddy/k_manuf）
    (None, {}, {}, {'options': {'physics': {'iron_loss': {'kb': 1.5}}}}),       # om_params r5：已移除的键
    (None, {}, {}, {'options': {'physics': {'param_set': 'nope'}}}),
    (None, {}, {}, {'options': {'other': 1}}),
    # om_fix（OM_REVIEW_R23 R2-F1/F3）：逐项合法、组合非法 → 按生效值拒绝（与 spec2override 同一判据），不发起仿真
    (None, {}, {}, {'options': {'physics': {'thermal': {'tref_c': 200, 'tw0_c': -50, 'alpha_cu': 0.01}}}}),      # Rs_eff < 0
    (None, {}, {}, {'options': {'physics': {'thermal': {'magnet': True, 'tm0_c': 250, 'alpha_br': -0.005}}}}),  # psi_eff < 0
    (None, {}, {}, {'options': {'physics': {'saturation': {'curve_kinf': 0, 'curve_c1': 0, 'curve_c2': 0}}}}),  # φraw(1)=0
    (None, {}, {}, {'options': {'physics': {'saturation': {'k_lm': 1.0}}}}),                                     # Lσ = 0
    (None, {}, {}, {'options': {'physics': {'param_set': 'fem_nonlinear', 'saturation': True, 'thermal': {'magnet': True, 'tm0_c': 170, 'alpha_br': -0.004}}}}),
    (None, {}, {}, {'options': {'physics': {'param_set': 'fem_linear'}}}),       # om_params r5（T8）：fem_linear 已撤销
    (None, {'vdc_v': 10}, {}, {'options': {'physics': {'inverter_drop': {'vce0_v': 3, 'rce_ohm': 0.2}}}}),     # 压降 > 0.5 Vdc
    (None, {}, {}, {'options': {'physics': {'inverter_drop': {'i_smooth_a': 0.001}}}}),                         # R2-F12
])
def test_rejected_input_same_semantics(tmp_path, plant, scenario, submission, kw):
    r = ev(plant, scenario, submission, 'L4', cache=L4.ResultCache(tmp_path), **kw)
    assert r['status'] == 'rejected_input' and r['metrics'] is None and r['l4_call'] is False
    if 'return_series' in kw: assert r['series'] is None

def test_rejected_matches_L3_for_shared_validation():
    for args in [({'rs_ohm': -1}, {}, {}), (None, {'bogus': 1}, {}), (None, {}, {'gains': {'kp_d_v_per_a': -1}})]:
        assert fidelity.evaluate(*args, 'L1')['status'] == ev(*args, 'L4')['status'] == 'rejected_input'

def test_strict_reraises():
    with pytest.raises(ValueError): ev(None, {'bogus': 1}, {}, 'L4', strict=True)

def _material(physics_opt):
    fid, lp, vp = L4._env()
    c = fidelity.normalize(B02['scenario'], B02['submission'])
    solver, phys = L4.normalize_options({'physics': physics_opt} if physics_opt is not None else None, Never())
    return L4.build_item(vp(B02['plant']), c, solver, phys, False)

def test_physics_all_off_is_bitwise_base():
    base_spec, base_mat = _material(None)
    for off in ({}, {k: False for k in physics.SWITCHES}, {k: None for k in physics.SWITCHES}):
        spec, mat = _material(off)
        assert json.dumps(spec, sort_keys=True) == json.dumps(base_spec, sort_keys=True)
        assert L4.key_of(mat) == L4.key_of(base_mat)
    assert physics.to_override(physics.normalize(None)) == {}
    assert physics.to_spec(physics.normalize({'param_set': 'nominal'})) == {}
    assert set(physics.SWITCHES) == {'iron_loss', 'saturation', 'inverter_drop', 'thermal', 'cogging'}   # om_cogging r6

def test_physics_on_goes_into_spec_and_key():
    """om_physics r3：开启的开关以完整参数（默认补全）写进规格 physics 段，缓存键随之改变；spec2override 映射到模型开关。"""
    import importlib.util
    base_spec, base_mat = _material(None)
    spec, mat = _material({'iron_loss': True, 'thermal': {'tw0_c': 100.0}})
    assert set(spec['physics']) == {'iron_loss', 'thermal'} and spec['physics']['thermal']['tw0_c'] == 100.0
    assert spec['physics']['iron_loss']['k_manuf'] == physics.SWITCHES['iron_loss']['k_manuf']['default'] == 1.0
    assert L4.key_of(mat) != L4.key_of(base_mat)
    sp = importlib.util.spec_from_file_location('s2o', SCRIPTS / 'spec2override.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    kv, _ = m.convert(spec)
    assert kv['useIronLoss'] == 1 and kv['useThermal'] == 1 and kv['thTw0'] == 100.0 and 'useSat' not in kv and 'useInvDrop' not in kv
    m.check_override(kv)
    s_fem, _ = _material({'param_set': 'fem_nonlinear', 'saturation': True})   # om_params r5（T8）：替代 fem_linear
    kv2, _ = m.convert(s_fem)
    assert abs(kv2['psi'] / base_spec['plant']['psi_f_wb'] - 0.2853378944415098 / 0.29251796922532547) < 1e-15
    su = physics.summary(physics.normalize({'saturation': True}))
    assert su['on'] == ['saturation'] and len(su['params_sha256']) == 64

def test_spec_matches_L3_parameter_path():
    """规格里送给模型的值 = L3 编译进 native_sim 的值（native.py:59-67）：plant 全精度、缺省增益取 configuration.json、iq 限幅。"""
    from pmsm_env.params import load_params
    spec, _ = _material(None)
    assert spec['plant']['rs_ohm'] == B02['plant']['rs_ohm'] and spec['plant']['pole_pairs'] == 4
    assert spec['gains'] == B02['submission']['gains'] and spec['scenario']['iq_reference_limit_a'] == 18
    fid, lp, vp = L4._env()
    c = fidelity.normalize({}, {})
    s2, _ = L4.build_item(load_params()[0], c, dict(method='cvode', tolerance=1e-10), physics.normalize(None), False)
    assert s2['gains']['kp_d_v_per_a'] == load_params()[1].kp_d_v_per_a and s2['scenario']['iq_reference_limit_a'] == 20.
    assert s2['plant']['psi_f_wb'] == 0.29251796922532547                  # H1：标称 ψf
    assert s2['scenario'] == {k: fid.native.DEFAULTS[k] for k in s2['scenario'] if k in fid.native.DEFAULTS} | {'iq_reference_limit_a': 20.}

def test_spec_passes_black_box_validator():
    import importlib.util
    sp = importlib.util.spec_from_file_location('s2o', SCRIPTS / 'spec2override.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    spec, _ = _material(None)
    kv, dur = m.convert(spec)
    assert dur == .8 and kv['Rs'] == B02['plant']['rs_ohm'] and kv['kp_speed'] == B02['submission']['gains']['kp_speed_a_per_rad_s']
    # om_integrate r3：默认 FMU 引擎 → maxStep（= scenario.max_step_s），无 tolerance、无 idRef
    assert 'tolerance' not in kv and kv['maxStep'] == 2e-6 and 'idRef' not in kv and kv['iqLimit'] == 18.0 and kv['stopTime'] == 0.800001
    fid, lp, vp = L4._env()
    c = fidelity.normalize(B02['scenario'], B02['submission'])
    so, _ = L4.build_item(vp(B02['plant']), c, dict(method='cvode', tolerance=1e-10), physics.normalize(None), False)
    kv2, _ = m.convert(so)
    assert kv2['tolerance'] == 1e-10 and 'maxStep' not in kv2

def test_id_reference_supported_and_exact():
    """om_integrate r3：id*≠0 进入规格 scenario.id_reference_a；spec2override 写 idRef = 字面量 "<repr>f" 的 float32 值（L3 native.py:63）。"""
    import importlib.util, struct
    sp = importlib.util.spec_from_file_location('s2o', SCRIPTS / 'spec2override.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    fid, lp, vp = L4._env()
    for idr, want in ((4.0, 4.0), (-3.7, -3.700000047683716)):
        c = fidelity.normalize(B02['scenario'], {**B02['submission'], 'id_reference_a': idr})
        solver, phys = L4.normalize_options(None, Never())
        spec, mat = L4.build_item(vp(B02['plant']), c, solver, phys, False)
        assert spec['scenario']['id_reference_a'] == idr
        kv, _ = m.convert(spec)
        assert kv['idRef'] == want and struct.unpack('f', struct.pack('f', kv['idRef']))[0] == kv['idRef']
    c0 = fidelity.normalize(B02['scenario'], {**B02['submission'], 'id_reference_a': 0.0})
    s0, _ = L4.build_item(vp(B02['plant']), c0, *L4.normalize_options(None, Never()), False)
    assert 'id_reference_a' not in s0['scenario']

def test_unknown_spec_section_rejected_by_model_side():
    """om_l4 配合事项 3：spec2override 遇到未知段/键报错（不再静默丢弃）。"""
    import importlib.util
    sp = importlib.util.spec_from_file_location('s2o', SCRIPTS / 'spec2override.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    for bad in ({'physics': {'bogus': True}}, {'physics': {'thermal': {'x': 1}}}, {'solver': {'method': 'cvode'}}, {'scenario': {'bogus': 1}}, {'gains': {'kx': 1}}, {'plant': {'x': 1}}):
        with pytest.raises((KeyError, ValueError)): m.convert(bad)

@pytest.mark.parametrize('plant,scenario', [
    (None, {'vdc_v': 700}),                      # OM_REVIEW_R1 F2-1：L3 schema 上限 600 V
    (None, {'duration_s': 0.05005}),             # F2-2：不是 100 µs 整数倍
    ({'ld_h': -0.002}, {}),                      # F2-3：负电感（validated_plant）
    ({'ld_h': 0.0}, {}), (None, {'target_speed_rpm': 1e5}), (None, {'ramp_s': 0}), (None, {'iq_reference_limit_a': 0}),
    (None, {'max_step_s': 1e-5}), (None, {'load_torque_nm': float('nan')}),
])
def test_review_illegal_inputs_rejected_like_L3(tmp_path, plant, scenario):
    """L3 拒绝的输入，L4 在入口同样拒绝（同一套 normalize/validated_plant），不会交给模型侧。L3 侧在校验阶段即拒绝，不产生仿真调用。"""
    r3 = fidelity.evaluate(plant, scenario, {}, 'L3')
    r4 = ev(plant, scenario, {}, 'L4', cache=L4.ResultCache(tmp_path))
    assert r3['status'] == r4['status'] == 'rejected_input' and r3['l3_call'] is False and r4['l4_call'] is False


def test_fix_r23_reason_names_effective_value(tmp_path):
    """om_fix：拒绝原因写明越界的生效值。"""
    r = ev(None, {}, {}, 'L4', cache=L4.ResultCache(tmp_path), options={'physics': {'thermal': {'tref_c': 200, 'tw0_c': -50, 'alpha_cu': 0.01}}})
    assert r['status'] == 'rejected_input' and 'Rs_eff' in r['reason'] and '-0.185' in r['reason']

def test_fix_r23_low_Ld_with_saturation_accepted():
    """om_fix（R2-F3）：Ld < k_lm·Lq 的合法题面 + 饱和不再被判为非法（Lm = k_lm·min(Ld,Lq)，漏感为正）。"""
    spec = {'plant': {'ld_h': 0.0008}, 'physics': {'saturation': physics.normalize({'saturation': True})['saturation']}}
    assert physics.PP.check_effective_spec(spec) == []

def test_fix_r23_validity_failure_is_physical(tmp_path):
    """om_fix：eval_case 报"模型有效域"（运行中温度越界）→ implausible → physical_failure，不归为 infra_failure。"""
    from fidelity_om.backends import classify
    o = classify(dict(name='x', duration_s=.8), dict(status='physical_failure', reason='模型有效域：运行中温度最高 187 °C > 180 °C', run={'exit': 0}))
    assert o['status_class'] == 'implausible' and L4.STATUS_OF[o['status_class']] == 'physical_failure'
