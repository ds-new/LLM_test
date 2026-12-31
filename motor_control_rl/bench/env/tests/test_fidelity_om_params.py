"""om_params r5（H5 替换阶段，总控裁决 T6–T11）：饱和与铁耗参数换成 Elmer 非线性有限元数据后的契约。
覆盖：(1) 全关时规格 / override / 缓存键与替换前（构建 pmsmdrive-b4cb95d78705、参数表 om_fix-r23-1）逐字节相同；
(2) 磁链图复现（L4 自己的公式 + spec2override 写出的参数，对称化 49 点）与一个真实仿真稳态工作点；(3) 小信号增量电感；
(6) fem_linear 拒绝、fem_nonlinear 需要饱和、越界覆盖拒绝、手写 override 必须写全参数；另有铁耗对有限元的误差上界。
有限元参考数据：env/tests/fidelity_om_fem_r4_ref.json（由 om/params_r5/make_test_ref.py 从 om/fem/data 生成；前提 M270-35A 假设钢种、二维、磁钢 20 °C）。
数值与复现命令见 om/docs/PARAMS_R5.md。"""
import csv, hashlib, json, math, os, shutil, subprocess, sys
from pathlib import Path
import pytest
import fidelity
import fidelity_om as L4
from fidelity_om import physics, paths
from fidelity_om.testing import B02, scripts_module

PP = physics.PP
REF = json.loads((Path(__file__).resolve().parent / 'fidelity_om_fem_r4_ref.json').read_text())
S2O = scripts_module('spec2override')
FIT = dict(ld_h=0.0031393614570905063, lq_h=0.002872606192693742, psi=0.2853378944415098, Lm=0.0027251335070337377,
           Lsd=0.00041422795005676837, Lsq=0.00014747268566000403, ifA=119.68435036706994, ifM=115.03102500015757)   # FEM_R4 §7 拟合（fit_same_form）
# 替换前（om_fix-r23-1 参数表、构建 b4cb95d78705）对 B02 全关算出的规格 JSON（sort_keys）sha256、override 文本 sha256、缓存键（build_tag/platform 固定）
GOLD_B02_OFF = dict(spec='af3169e0410b9e37618e8e66cd3ecab2e8a950ecd7186078624389b334bd86b6',
                    override='727c5fd59822232406d0c1159c9b7698ed8be1e71eb2c051abd21896541a8f42',
                    key='1fafd62d598db05628f635a1e8fa3518bf81cb844c565163d08ba04322650f8c')


class Never:
    platform = 'never'; supported_methods = ('rk4-segments',); default_method = 'rk4-segments'
    def build_tag(self): return 'pmsmdrive-test'
    def run(self, items): raise AssertionError('不应运行后端')


def _spec(physics_opt, plant=None):
    fid, lp, vp = L4._env()
    c = fidelity.normalize(B02['scenario'], B02['submission'])
    solver, phys = L4.normalize_options({'physics': physics_opt} if physics_opt is not None else None, Never())
    return L4.build_item(vp(plant or B02['plant']), c, solver, phys, False)


class Model:
    """package.mo Drive 的饱和/铁耗参数绑定与 Internal.satVal/satDer/ironTorque（与 om/params_r5/l4_formula.py 同式），参数取 override。"""
    def __init__(self, kv):
        g = lambda n: float(kv[n]) if n in kv else (PP.PLANT_DEFAULTS[n] if n in PP.PLANT_DEFAULTS else float(PP.MODELICA_DEFAULTS[n]))
        self.Ld, self.Lq, self.psi = g('Ld'), g('Lq'), g('psi')
        self.raw, self.draw = PP.sat_curve(*(g(n) for n in ('satK', 'satC1', 'satU1', 'satW1', 'satC2', 'satU2', 'satW2'))); self.nrm = self.raw(1.0)
        self.Lm = g('satKLm') * min(self.Ld, self.Lq); self.Lsd, self.Lsq = self.Ld - self.Lm, self.Lq - self.Lm
        self.ifA = g('satRatio') * PP.PSI_REF / self.Lm
        self.ifM = self.ifA * PP.sat_inverse(self.raw, self.nrm, self.psi / PP.PSI_REF)
        self.fe = {n: g(n) for n in ('feKh', 'feKe', 'feBeta', 'feKb', 'feMt', 'feMy', 'feBt0', 'feBy0')}
    def core(self, i, j):
        x = math.sqrt((i + self.ifM) ** 2 + j ** 2 + 1e-6); u = x / self.ifA
        f = PP.PSI_REF * self.raw(u) / self.nrm; return x, f, PP.PSI_REF * self.draw(u) / self.nrm / self.ifA, f / x
    def psi_dq(self, i, j):
        x, f, fp, gs = self.core(i, j); return self.Lsd * i + gs * (i + self.ifM), self.Lsq * j + gs * j
    def linc(self, i, j):
        x, f, fp, gs = self.core(i, j); cd, cq = (i + self.ifM) / x, j / x
        return self.Lsd + gs + (fp - gs) * cd * cd, self.Lsq + gs + (fp - gs) * cq * cq
    def iron_w(self, i, j, rpm):
        x, f, fp, gs = self.core(i, j); s = f * math.sqrt((i + self.ifM) ** 2 + j ** 2) / x / PP.PSI_REF; e = self.fe; f1 = 4 * rpm / 60
        return sum(e['feKb'] * m * (e['feKh'] * f1 * (b * s) ** e['feBeta'] + e['feKe'] * f1 * f1 * (b * s) ** 2)
                   for b, m in ((e['feBt0'], e['feMt']), (e['feBy0'], e['feMy'])))


def kv_of(phys):
    return S2O.convert({'physics': phys})[0]


# ---------------- (1) 全关不变 ----------------
def test_all_off_spec_override_key_identical_to_before_r5():
    for off in (None, {}, {k: False for k in physics.SWITCHES}, {'param_set': 'nominal'}):
        spec, mat = _spec(off)
        assert 'physics' not in spec
        assert hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == GOLD_B02_OFF['spec']
        kv, _ = S2O.convert(json.loads(json.dumps(spec)))
        assert hashlib.sha256(''.join(f'{k}={v!r}\n' for k, v in kv.items()).encode()).hexdigest() == GOLD_B02_OFF['override']
        assert L4.key_of({**mat, 'build_tag': 'pmsmdrive-b4cb95d78705', 'platform': 'x86_64'}) == GOLD_B02_OFF['key']
    assert physics.to_override(physics.normalize(None)) == {}


def test_params_version_and_basis_flags():
    assert physics.PARAMS_VERSION == 'om_skew-r7-2' not in ('om_fix-r23-1', 'om_params-r5-1', 'om_params-r5-2', 'om_cogging-r6-1', 'om_cogging-r6-2', 'om_skew-r7-1')   # om_skew r7：cogging 斜槽、fem_nonlinear_skew；其余开关同 r5-2
    for sw, tab in physics.SWITCHES.items():
        for k, v in tab.items():
            assert v['basis'] in ('fe', 'data', 'data_on_assumption', 'assumed', 'numerical'), (sw, k)
            if v['basis'] in ('fe', 'data'): assert v['assumed'] is False, (sw, k)
            if v['basis'] in ('assumed', 'data_on_assumption'): assert v['assumed'] is True, (sw, k)
            if v['basis'] == 'fe': assert any(t in v['source'] for t in ('M270-35A', '前提同', '同上', '同一拟合')), (sw, k)   # 有限元前提写明或引用
    assert physics.SWITCHES['iron_loss']['k_manuf']['default'] == 1.0 and physics.SWITCHES['iron_loss']['k_manuf']['basis'] == 'assumed'
    for k in ('vce0_v', 'vf0_v', 'rce_ohm', 'rf_ohm'): assert physics.SWITCHES['inverter_drop'][k]['assumed']   # r5-2（F9）：rce/rf 由假设阈值推出
    for k in ('kh', 'ke', 'beta'): assert physics.SWITCHES['iron_loss'][k]['basis'] == 'data_on_assumption'      # 假设钢种的手册值
    for k in ('r_wc_k_per_w', 'r_ca_k_per_w', 'c_c_j_per_k', 'alpha_br'): assert physics.SWITCHES['thermal'][k]['assumed']
    assert PP.LM_CREDIBLE_H[0] <= FIT['Lm'] <= PP.LM_CREDIBLE_H[1]
    assert sum(k.startswith('superseded') for k in PP.LM_READINGS) == 4


# ---------------- (T7) 题面 Ld/Lq → 非饱和极限 ----------------
def test_title_inductances_map_to_unsaturated_limit():
    kv = kv_of({'saturation': True})
    assert kv['Ld'] == pytest.approx(FIT['ld_h'], rel=1e-15) and kv['Lq'] == pytest.approx(FIT['lq_h'], rel=1e-15) and 'psi' not in kv   # ψf 按 H4 不动
    spec, _ = _spec({'saturation': True})                                             # B02 题面（漂移）：比例作用在题面值上
    kv2, _ = S2O.convert(spec)
    assert kv2['Ld'] == B02['plant']['ld_h'] * PP.SWITCHES['saturation']['ld_unsat_scale'][1]
    assert kv2['Lq'] == B02['plant']['lq_h'] * PP.SWITCHES['saturation']['lq_unsat_scale'][1]
    spec3, _ = _spec({'iron_loss': True})                                             # 饱和关闭：题面 Ld/Lq 原样
    kv3, _ = S2O.convert(spec3)
    assert kv3['Ld'] == B02['plant']['ld_h'] and kv3['Lq'] == B02['plant']['lq_h']
    kv4 = kv_of({'saturation': {'ld_unsat_scale': 1.0, 'lq_unsat_scale': 1.0}})      # 可被用户覆盖
    assert kv4['Ld'] == PP.PLANT_DEFAULTS['Ld'] and kv4['Lq'] == PP.PLANT_DEFAULTS['Lq']
    for kvx in (kv, kv2): S2O.check_override(kvx, ldlq_unsat_confirmed=True)                                  # 通过生效值组合校验
    assert PP.check_effective_spec(spec) == []


def test_internal_decomposition_identical_to_fe_fit():
    """只开饱和（标称题面）与 fem_nonlinear：Lm、Lσd、Lσq、ifA 与有限元拟合逐项一致（d、q 两轴都自洽）；ifM 只差 ψf 的工作点（H4）。"""
    for phys in ({'saturation': True}, {'saturation': True, 'param_set': 'fem_nonlinear'}):
        M = Model(kv_of(phys))
        for a, b in ((M.Lm, FIT['Lm']), (M.Lsd, FIT['Lsd']), (M.Lsq, FIT['Lsq']), (M.ifA, FIT['ifA'])): assert a == pytest.approx(b, rel=1e-12)
    M = Model(kv_of({'saturation': True, 'param_set': 'fem_nonlinear'}))
    # x 的正则化 ε=1e-3 A（package.mo satVal）使 ψd(0,0) 与 f(ifM) 相差约 1e-11 Wb，所以容差取 1e-10 Wb
    assert M.ifM == pytest.approx(FIT['ifM'], rel=1e-8) and M.psi_dq(0, 0)[0] == pytest.approx(FIT['psi'], abs=1e-10)
    assert Model(kv_of({'saturation': True})).psi_dq(0, 0)[0] == pytest.approx(PP.PSI_REF, abs=1e-10)        # H4：题面 ψf = 冷态空载磁链


# ---------------- (2) 磁链图复现 ----------------
def _resid(M, scale=1.0):
    rd = rq = rt = 0.0
    for r in REF['flux_map_sym49']:
        pd, pq = M.psi_dq(r['id_a'], r['iq_a'])
        rd = max(rd, abs(pd - scale * r['psi_d_wb'])); rq = max(rq, abs(pq - scale * r['psi_q_wb']))
        rt = max(rt, abs(6 * (pd * r['iq_a'] - pq * r['id_a']) - scale * r['T_dq_nm']))
    return rd, rq, rt


def test_flux_map_reproduced_fem_nonlinear():
    """fem_nonlinear + 饱和：对称化 49 点最大残差 ψd 0.53 / ψq 0.30 mWb、T_dq 0.097 N·m（FEM_R4 §7 的拟合残差；有限元离散度 1.45 mWb）。"""
    rd, rq, rt = _resid(Model(kv_of({'saturation': True, 'param_set': 'fem_nonlinear'})))
    assert rd < 0.55e-3 and rq < 0.32e-3 and rt < 0.1


def test_flux_map_saturation_only_nominal_title_reported():
    """只开饱和（题面 ψf 0.2925 = 冷态空载磁链，H4）：与按 ψf 比例缩放的有限元表比，残差 ψd 6.96 / ψq 4.09 mWb、T 0.61 N·m（PARAMS_R5 §3.2：
    题面磁钢比有限元强 2.5%，固定曲线上的工作点更深，不是拟合误差）。这里只防回归，不作为"一致"的判据。"""
    rd, rq, rt = _resid(Model(kv_of({'saturation': True})), PP.PSI_REF / REF['psi_f_noload_wb'])
    assert rd < 7.5e-3 and rq < 4.5e-3 and rt < 0.7


# ---------------- (3) 小信号电感 ----------------
def test_small_signal_inductance_vs_fe():
    """fem_nonlinear：0 A 增量 Ld/Lq 2.033/2.628 mH（FE 2.014/2.618），额定 (0,19 A) 2.004/2.592 mH（FE 2.037/2.618），相对差 ≤ 1.7%。"""
    M = Model(kv_of({'saturation': True, 'param_set': 'fem_nonlinear'}))
    for (i, j), fe in (((0.0, 0.0), REF['inductance']['at_0A']), ((0.0, 19.0), REF['inductance']['rated_id0_iq19'])):
        ldd, lqq = M.linc(i, j)
        assert abs(ldd / fe['Ld_inc_h'] - 1) < 0.02 and abs(lqq / fe['Lq_inc_h'] - 1) < 0.02
    assert M.linc(0, 0)[0] < M.linc(0, 0)[1]          # 非线性下凸极反转（Lq > Ld），与 FE 一致


# ---------------- (T9) 铁耗 ----------------
def test_iron_loss_vs_fe_same_coefficients():
    """fem_nonlinear + 饱和 + 铁耗（k_manuf=1）：16 个工况/转速相对有限元定子铁耗（同一 Steinmetz 系数）误差在 −1.5%…+3.0%。"""
    M = Model(kv_of({'saturation': True, 'param_set': 'fem_nonlinear', 'iron_loss': True}))
    errs = [M.iron_w(r['id_a'], r['iq_a'], r['rpm']) / r['w'] - 1 for r in REF['iron_loss_stator_same_coef_w']]
    assert len(errs) == 16 and max(map(abs, errs)) < 0.035
    kv = kv_of({'iron_loss': {'k_manuf': 1.3}})
    assert kv['feKb'] == 1.3 and kv['feKh'] == PP.SWITCHES['iron_loss']['kh'][1] * PP.SWITCHES['iron_loss']['k_fe_hyst'][1]


# ---------------- (6) 拒绝 ----------------
@pytest.mark.parametrize('phys,needle', [
    ({'param_set': 'fem_linear'}, 'FEM_R4.md §5'),
    ({'param_set': 'fem_linear', 'saturation': True}, 'FEM_R4.md §5'),
    ({'param_set': 'fem_nonlinear'}, '要求同时开启 saturation'),
    ({'param_set': 'fem_nonlinear', 'iron_loss': True}, '要求同时开启 saturation'),
    ({'iron_loss': {'kb': 1.5}}, 'k_manuf'),
    ({'iron_loss': {'k_manuf': 0.9}}, '超出'),
    ({'iron_loss': {'k_fe_eddy': 5.0}}, '超出'),
    ({'saturation': {'ld_unsat_scale': 3.0}}, '超出'),
    ({'saturation': {'k_lm': 1.0}}, 'Lsigma'),
    ({'saturation': True, 'param_set': 'fem_nonlinear', 'thermal': {'magnet': True, 'tm0_c': 170, 'alpha_br': -0.004}}, '生效值'),
])
def test_r5_rejections(tmp_path, phys, needle):
    r = L4.evaluate(None, {}, {}, 'L4', backend=Never(), cache=L4.ResultCache(tmp_path), options={'physics': phys})
    assert r['status'] == 'rejected_input' and r['l4_call'] is False and needle in r['reason'], r['reason']
    with pytest.raises((ValueError, KeyError)): S2O.convert({'physics': phys})


def test_override_path_requires_full_parameter_set():
    """手写 override 开启 useSat/useIronLoss 而不写全参数 → 拒绝（模型内置默认值是 r3 假设值）。写全时接受。"""
    for f in ('useSat', 'useIronLoss'):
        with pytest.raises(ValueError, match='必须写全参数'): S2O.check_override({f: 1, 'stopTime': 0.800001}, ldlq_unsat_confirmed=True)
    S2O.check_override({**kv_of({'saturation': True, 'iron_loss': True}), 'stopTime': 0.800001}, ldlq_unsat_confirmed=True)
    S2O.check_override({**kv_of({'iron_loss': True}), 'stopTime': 0.800001})        # 只开铁耗不需要 Ld/Lq 确认


def _b02_template_with_sat(tmp_path, mapped, directive):
    """OM_REVIEW_R5 F1 的例子：随包模板 B02_d3_classical.override（题面 Ld/Lq）+ useSat=1 + 全部 r5 饱和参数。"""
    txt = (paths.ENGINE_SRC / 'B02_d3_classical.override').read_text().splitlines()
    kv = dict(l.split('=', 1) for l in txt if '=' in l); stop = kv.pop('stopTime')
    sat = PP.SWITCHES['saturation']
    if mapped:
        kv['Ld'] = repr(float(kv['Ld']) * sat['ld_unsat_scale'][1]); kv['Lq'] = repr(float(kv['Lq']) * sat['lq_unsat_scale'][1])
    kv.update({k: repr(v) for k, v in PP.to_override(PP.normalize({'saturation': True})[0]).items()})
    p = tmp_path / f'b02sat_{int(mapped)}{int(directive)}.override'
    p.write_text((PP.LDLQ_DIRECTIVE + '\n' if directive else '') + ''.join(f'{k}={v}\n' for k, v in kv.items()) + f'stopTime={stop}\n')
    return p


def test_override_path_sat_requires_mapped_ldlq(tmp_path):
    """OM_REVIEW_R5 F1：模板 + useSat + 全部饱和参数，但没有"Ld/Lq 已换算"确认行 → 拒绝（否则 d 轴静默回到 T7 之前：
    Ld_inc(0,0) 2.10 mH，规格路径 2.41 mH）。缺 Ld/Lq 也拒绝。换算并确认后接受，且与规格路径同一组 Ld/Lq。"""
    for mapped in (False, True):
        dirs = set(); kv = S2O.read_override(_b02_template_with_sat(tmp_path, mapped, False), dirs)
        with pytest.raises(ValueError, match='ldlq=unsat_limit'): S2O.check_override(kv, ldlq_unsat_confirmed=PP.LDLQ_DIRECTIVE in dirs)
    dirs = set(); kv = S2O.read_override(_b02_template_with_sat(tmp_path, True, True), dirs)
    assert PP.LDLQ_DIRECTIVE in dirs
    S2O.check_override(kv, ldlq_unsat_confirmed=True)
    no_ld = {k: v for k, v in kv.items() if k not in ('Ld', 'Lq')}
    with pytest.raises(ValueError, match='缺 Ld, Lq'): S2O.check_override(no_ld, ldlq_unsat_confirmed=True)
    spec, _ = _spec({'saturation': True}); kv_spec, _ = S2O.convert(spec)
    assert kv['Ld'] == kv_spec['Ld'] and kv['Lq'] == kv_spec['Lq']
    # 复核者的数字：未换算 2.097 mH 对 换算 2.412 mH（d 轴小信号电感，0 A）
    unm = S2O.read_override(_b02_template_with_sat(tmp_path, False, True))
    assert Model(unm).linc(0, 0)[0] == pytest.approx(2.097e-3, abs=2e-6) and Model(kv).linc(0, 0)[0] == pytest.approx(2.412e-3, abs=2e-6)


def test_modelica_defaults_match_fmu_start_values():
    """OM_REVIEW_R5 F5：physics_params.MODELICA_DEFAULTS（override 路径的生效值校验用）必须等于 FMU modelDescription.xml 的 start 值。"""
    import xml.etree.ElementTree as ET, zipfile
    with zipfile.ZipFile(paths.FMU) as z: root = ET.fromstring(z.read('modelDescription.xml'))
    start = {}
    for sv in root.iter('ScalarVariable'):
        for ch in sv:
            if 'start' in ch.attrib and ch.tag in ('Real', 'Integer'): start[sv.get('name')] = float(ch.get('start'))
    names = set(PP.MODELICA_DEFAULTS) | set(PP.PLANT_DEFAULTS) - {'iqLimit'}
    missing = [n for n in names if n not in start]
    assert not missing, missing
    for n, v in PP.MODELICA_DEFAULTS.items(): assert start[n] == float(v), (n, start[n], v)
    for n in ('Rs', 'Ld', 'Lq', 'psi', 'J', 'Bf', 'Vdc'): assert start[n] == PP.PLANT_DEFAULTS[n], n


# ---------------- (2) 真实仿真稳态 ----------------
ENGINE_OK = sys.platform.startswith('linux') and shutil.which('cc') and shutil.which('cmake') and os.environ.get('L4_SKIP_ENGINE') != '1'


@pytest.mark.skipif(not ENGINE_OK, reason='L4 引擎需要 Linux + cc + cmake')
def test_steady_state_simulation_matches_fe(tmp_path):
    """fem_nonlinear + 饱和，id*=0、500 rpm、负载 34 N·m 的真实仿真（eval_case.sh → FMU 引擎）：末 0.2 s 的 ψd、ψq、电磁转矩均值与有限元表
    （iq 方向在 10/20/40 A 间二次插值，id≈0 行）相差 < 0.3 mWb / 0.1 N·m；引擎逐行 ψ 与 L4 公式在同一电流下相差 < 1e-12 Wb。"""
    eng = paths.ensure_engine()
    spec = dict(scenario=dict(vdc_v=400, target_speed_rpm=500.0, ramp_s=0.1, load_torque_nm=34.0, load_time_s=0.3, duration_s=1.0,
                              iq_reference_limit_a=40, id_reference_a=0.0), physics={'saturation': True, 'param_set': 'fem_nonlinear'})
    (tmp_path / 's.json').write_text(json.dumps(spec))
    p = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(tmp_path / 's.json'), str(tmp_path / 'o')],
                       env={**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)}, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    rows = [r for r in csv.DictReader(open(tmp_path / 'o/physics_om.csv')) if float(r['time_s']) > 0.8 - 1e-9]
    M = Model(kv_of(spec['physics']))
    for r in rows[::50]:
        pd, pq = M.psi_dq(float(r['id_a']), float(r['iq_a']))
        assert abs(pd - float(r['psi_d_wb'])) < 1e-12 and abs(pq - float(r['psi_q_wb'])) < 1e-12
    mean = lambda k: sum(float(r[k]) for r in rows) / len(rows)
    i_d, i_q = mean('id_a'), mean('iq_a')
    assert abs(i_d) < 0.1 and 19 < i_q < 21
    row0 = {r['iq_a']: r for r in REF['flux_map_sym49'] if r['id_a'] == 0}
    def lagr(k):   # 过 iq = 10, 20, 40 的二次插值
        xs = (10.0, 20.0, 40.0); ys = [row0[x][k] for x in xs]
        return sum(y * math.prod((i_q - xj) / (xi - xj) for xj in xs if xj != xi) for xi, y in zip(xs, ys))
    assert abs(mean('psi_d_wb') - lagr('psi_d_wb')) < 0.3e-3 and abs(mean('psi_q_wb') - lagr('psi_q_wb')) < 0.3e-3
    assert abs(mean('airgap_torque_nm') - lagr('T_dq_nm')) < 0.1


@pytest.mark.skipif(not ENGINE_OK, reason='L4 引擎需要 Linux + cc + cmake')
def test_confirmed_override_runs_and_equals_spec_path(tmp_path):
    """r5-2（F1）：换算后带确认行的手写 override（B02 模板 + 饱和）经 eval_case.sh 跑通（驱动忽略 #@ 行），control_om.csv 与规格路径
    （B02 + {'saturation': True}）逐字节相同；不带确认行的同一文件 exit 3。"""
    eng = paths.ensure_engine(); env = {**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)}
    spec, _ = _spec({'saturation': True}); (tmp_path / 's.json').write_text(json.dumps(spec))
    rs = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(tmp_path / 's.json'), str(tmp_path / 'os')], env=env, capture_output=True, text=True)
    ro = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(_b02_template_with_sat(tmp_path, True, True)), str(tmp_path / 'oo')], env=env,
                        capture_output=True, text=True)
    rx = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(_b02_template_with_sat(tmp_path, False, False)), str(tmp_path / 'ox')], env=env,
                        capture_output=True, text=True)
    assert rs.returncode == 0 and ro.returncode == 0 and rx.returncode == 3, (rs.stdout[-500:], ro.stdout[-500:], rx.stdout[-500:])
    assert (tmp_path / 'os/control_om.csv').read_bytes() == (tmp_path / 'oo/control_om.csv').read_bytes()
    assert (tmp_path / 'os/physics_om.csv').read_bytes() == (tmp_path / 'oo/physics_om.csv').read_bytes()
