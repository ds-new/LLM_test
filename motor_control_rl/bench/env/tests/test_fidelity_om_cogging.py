"""om_cogging r6（人类裁决 H7、总控裁决 T12）：齿槽转矩开关 cogging 的契约。
覆盖：(1) 全关逐字节——五个开关 = 0（含 useCog=0）的 23 工况 × 本平台参考、规格层 cogging:false/None 的规格/override/缓存键金值、只开其它开关
（cogging:false）时与第五轮期望值逐位相同；(2) 波形——有限元数据推出的默认系数、锁定转子的真实仿真与有限元 fine/standard/c_noload 逐点对比；
(3) 角度基准——相位错开半个齿距、反号、错开 0.5° 都会被同一判据判为不合格；(4) 能量——含齿槽势能的残差、势能项与解析式、去掉势能项后的残差；
(8) 拒绝——越界、磁钢比超出有限元覆盖、峰值上限、未知键、手写 override 缺参数。
有限元参考 env/tests/fidelity_om_cogging_fe_ref.json（om/cogging/make_test_ref.py 从原始 jsonl 生成；M270-35A 假设钢种、二维、磁钢 20 °C）。
数值与复现命令见 om/docs/COGGING_R6.md。引擎测试需要 Linux + cc + cmake（paths.ensure_engine()）。
om_skew r7（H9/T16）：cogging 默认 skew_pitch = 1（斜一个齿距后只剩残余 residual × 6.24 N·m）。本文件的波形、角度基准、能量、热磁钢测试检验的是
**无斜槽**的有限元齿槽转矩本身，所以都显式写 skew_pitch = 0（σ_k 精确为 1，系数与 r6 逐位相同）；手写 override 带 `#@ cog_skew=applied` 确认行。
斜槽因子、残余、新参数集与拦截见 test_fidelity_om_skew.py。"""
import concurrent.futures as cf, csv, hashlib, json, math, os, platform, shutil, subprocess, sys
from pathlib import Path
import pytest
import fidelity
import fidelity_om as L4
from fidelity_om import physics, paths
from fidelity_om.testing import B02, scripts_module

PP = physics.PP
S2O = scripts_module('spec2override')
HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / 'fidelity_om_cogging_fe_ref.json').read_text())
ALLOFF = json.loads((HERE / 'fidelity_om_alloff23_ref.json').read_text())
EXP = json.loads((paths.ENGINE_SRC / 'selfcheck_expected.json').read_text())
NEW_TAG = 'pmsmdrive-b71c0cce8638'
PLAT = {'arm64': 'aarch64'}.get(platform.machine(), platform.machine())
ENGINE_OK = bool(sys.platform.startswith('linux') and shutil.which('cc') and shutil.which('cmake') and os.environ.get('L4_SKIP_ENGINE') != '1')
needs_engine = pytest.mark.skipif(not ENGINE_OK, reason='L4 引擎需要 Linux + cc + cmake（或设置了 L4_SKIP_ENGINE=1）')
DEF = {k: v['default'] for k, v in physics.SWITCHES['cogging'].items()}
UNSKEWED = {'skew_pitch': 0.0}                     # om_skew r7：s = 0 → σ_k = 1（r6 的无斜槽系数）
COGD = PP.COG_SKEW_DIRECTIVE + '\n'                # om_skew r7：手写 override 开 useCog 的确认行
FINE_A = REF['fine16']['angle_deg']
FINE_T = [(a + c) / 2 for a, c in zip(REF['fine16']['T_arkkio_nm'], REF['fine16']['T_contour_nm'])]
STD_T = [(a + c) / 2 for a, c in zip(REF['standard16']['T_arkkio_nm'], REF['standard16']['T_contour_nm'])]
TOL_STATIC = 0.40   # N·m：模型（3 谐波）对 fine 的最大差 0.355；fine 与 standard 两种网格自身差 0.54（数据不确定度），容差取在两者之间
TOL_PHASE = 0.05    # 机械度：仿真与有限元基波相位差（有限元自身 fine/standard 的相位读数 +0.023/−0.005°）
GOLD_B02_OFF = dict(spec='af3169e0410b9e37618e8e66cd3ecab2e8a950ecd7186078624389b334bd86b6',      # 与 test_fidelity_om_params.py 同一金值
                    override='727c5fd59822232406d0c1159c9b7698ed8be1e71eb2c051abd21896541a8f42',  # （构建 b4cb95d78705、参数表 om_fix-r23-1 时算出）
                    key='1fafd62d598db05628f635a1e8fa3518bf81cb844c565163d08ba04322650f8c')


def sin_coef(T, k):
    n = len(T); return sum(t * math.sin(2 * math.pi * k * i / n) for i, t in enumerate(T)) * 2 / n


def series(coef, a_deg):
    return sum(c * math.sin(48 * k * math.radians(a_deg)) for k, c in enumerate(coef, 1))


def static_verdict(sim, fe):
    """静态判据（波形与角度基准共用）：逐点最大差 ≤ TOL_STATIC 且基波相位差 ≤ TOL_PHASE。返回 (合格, 最大差, 相位差°)。"""
    mx = max(abs(s - f) for s, f in zip(sim, fe))
    def ph(T):
        n = len(T); return math.atan2(sum(t * math.cos(2 * math.pi * i / n) for i, t in enumerate(T)), sum(t * math.sin(2 * math.pi * i / n) for i, t in enumerate(T)))
    d = (ph(sim) - ph(fe) + math.pi) % (2 * math.pi) - math.pi
    dph = -math.degrees(d) / 48
    return mx <= TOL_STATIC and abs(dph) <= TOL_PHASE, mx, dph


def variant(name):
    c = {k: v for k, v in DEF.items() if k.startswith('b')}
    if name == 'half_pitch': c = {k: (-v if k[1] in '13' else v) for k, v in c.items()}   # θ → θ + 齿距/2：b_k → (−1)^k b_k
    if name == 'reversed': c = {k: -v for k, v in c.items()}
    return dict(c, **UNSKEWED)


class Never:
    platform = 'never'; supported_methods = ('rk4-segments',); default_method = 'rk4-segments'
    def build_tag(self): return 'pmsmdrive-test'
    def run(self, items): raise AssertionError('不应运行后端')


def _spec(physics_opt, plant=None):
    fid, lp, vp = L4._env()
    c = fidelity.normalize(B02['scenario'], B02['submission'])
    solver, phys = L4.normalize_options({'physics': physics_opt} if physics_opt is not None else None, Never())
    return L4.build_item(vp(plant or B02['plant']), c, solver, phys, False)


# ---------------- 参数表与默认值（不需要引擎） ----------------
def test_params_table_version_and_basis():
    assert physics.PARAMS_VERSION == 'om_skew-r7-2'   # r7-2（复核后，数值同 r7-1）；r7-1：om_skew（skew_pitch/residual、fem_nonlinear_skew、useCog 确认行）；r6-2 的 b*/k_scale 数值不变
    assert PP.SWITCH_FLAG['cogging'] == 'useCog' and set(physics.SWITCHES) == {'inverter_drop', 'iron_loss', 'saturation', 'thermal', 'cogging'}
    tab = physics.SWITCHES['cogging']
    assert [k for k in tab] == ['b1_nm', 'b1_x1', 'b1_x2', 'b1_x3', 'b2_nm', 'b2_x1', 'b2_x2', 'b2_x3', 'b3_nm', 'b3_x1', 'b3_x2', 'b3_x3',
                                'skew_pitch', 'residual', 'k_scale']
    for k, v in tab.items():
        want = 'assumed' if k in ('k_scale', 'residual') else ('fe' if k.endswith('_nm') else 'data_on_assumption')   # OM_REVIEW_R6 L2；r7：skew_pitch 多切片近似
        assert v['basis'] == want and v['assumed'] == (want != 'fe') and v['unit'] in ('N·m', '-'), k
        assert (v['override'] is None) == (k in ('skew_pitch', 'residual')) and v['range'][0] <= v['default'] <= v['range'][1], k
    assert tab['k_scale']['default'] == 1.0 and tab['k_scale']['range'] == (0.0, 1.5)
    assert '斜槽' in tab['k_scale']['source'] and '上界' in tab['k_scale']['source']   # OM_REVIEW_R6 M5
    assert 'skew_pitch = 0' in tab['k_scale']['source'] and '0.31' in tab['k_scale']['source']   # OM_REVIEW_R7 R7-3：上界一说只对无斜槽（s = 0）成立，r7 默认 ≈ 0.31 N·m
    assert '[0, 0.2]' in tab['residual']['source']                                                 # r7：敏感性扫描改为 residual ρ ∈ [0, 0.2]
    assert set(PP.REQUIRED_WITH_SWITCH['useCog']) == {v['override'] for v in tab.values() if v['override']} | {'cogPsiRef'}
    assert PP.OVERRIDE_RANGES['useCog'] == (0, 1, 'physics switch (0/1)') and 'useCog' in PP.INTEGER_OVERRIDES
    # 其它开关的参数表、编译默认值、override 必填项与合法域与 om_params-r5-2 逐项相同（只新增 cogging）：sha256 由 r5 快照的 physics_params.py 算出
    h = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert h({k: v for k, v in PP.SWITCHES.items() if k != 'cogging'}) == 'b4aa1da6ce4e7269f333f8b65397596b76e546898bc0b0ebd671e928a9d71e85'
    assert h({k: v for k, v in PP.MODELICA_DEFAULTS.items() if not k.startswith('cog')}) == '926a5a78e9a950f51d24c7bc211b1472dff43268cdebacd13d4e4e3a1fbe64df'
    assert h({k: list(v) for k, v in PP.REQUIRED_WITH_SWITCH.items() if k != 'useCog'}) == 'cc0270a30aaf7de20cff4d9135fdb7d8cf46d341cbe4349ff5a478590a1391de'
    assert h({k: list(v) for k, v in PP.OVERRIDE_RANGES.items() if not k.startswith('cog') and k != 'useCog'}) == 'b481005d7aeefd18ed0cce0f2d6cb57dc8fe3c4f44bc236b3eba80f83d8ce413'


def test_defaults_are_the_fe_data():
    """默认系数 = fine 16 点（Arkkio 与三圆均值）的正弦 DFT（k=1..3）；保留 k=1..3、舍弃 k≥4 的依据可由原始数据复现；
    磁钢比多项式在 6 个 Br 水平上复现各自的 DFT 系数（≤ 0.02 N·m）。"""
    for k in (1, 2, 3): assert DEF[f'b{k}_nm'] == pytest.approx(sin_coef(FINE_T, k), abs=1e-12)
    est = [REF[f'{lv}16'][t] for lv in ('fine', 'standard') for t in ('T_arkkio_nm', 'T_contour_nm')]
    noise = max([abs(sum(T) / 16) for T in est] + [abs(sum(t * math.cos(2 * math.pi * k * i / 16) for i, t in enumerate(T)) * 2 / 16) for T in est for k in range(1, 8)])
    for k in range(1, 8):
        b = [sin_coef(T, k) for T in est]
        keep = (all(x > 0 for x in b) or all(x < 0 for x in b)) and min(abs(x) for x in b) > noise
        assert keep == (k <= 3), (k, b, noise)
    for r, lv in REF['br_levels'].items():
        x = float(r) - 1
        for k in (1, 2, 3):
            poly = DEF[f'b{k}_nm'] + x * (DEF[f'b{k}_x1'] + x * (DEF[f'b{k}_x2'] + x * DEF[f'b{k}_x3']))
            assert abs(poly - sin_coef(lv['T_mean_nm'], k)) < 0.02, (r, k)


def test_series_vs_fe_points_and_data_uncertainty():
    coef = [DEF[f'b{k}_nm'] for k in (1, 2, 3)]
    m = [series(coef, a) for a in FINE_A]
    e_fine = max(abs(x - y) for x, y in zip(m, FINE_T)); e_std = max(abs(x - y) for x, y in zip(m, STD_T))
    spread = max(abs(x - y) for x, y in zip(FINE_T, STD_T))
    e_nl = max(abs(series(coef, a) - t) for a, t in zip(REF['noload48']['angle_deg'], REF['noload48']['T_mean_nm']))
    assert e_fine < 0.36 and e_std < 0.36 and e_nl < 0.36 and spread > 0.5 and e_fine < spread   # 模型误差小于两种网格自身的差
    grid = [series(coef, i * 7.5 / 3600) for i in range(3600)]
    assert max(grid) - min(grid) == pytest.approx(6.244, abs=2e-3)
    assert static_verdict(m, FINE_T)[0] and static_verdict(m, STD_T)[0]


def test_phase_misalignment_is_detected_formula_level():
    for name, shift in (('half_pitch', 0.0), ('reversed', 0.0), ('nominal', 0.5)):
        c = variant(name); coef = [c[f'b{k}_nm'] for k in (1, 2, 3)]
        ok, mx, dph = static_verdict([series(coef, a + shift) for a in FINE_A], FINE_T)
        assert not ok, (name, mx, dph)


def test_all_off_spec_override_key_unchanged_with_cogging_spellings():
    for off in (None, {}, {'cogging': False}, {'cogging': None}, {k: False for k in physics.SWITCHES}, {'param_set': 'nominal', 'cogging': False}):
        spec, mat = _spec(off)
        assert 'physics' not in spec and 'cogging' not in mat['physics']
        assert hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == GOLD_B02_OFF['spec']
        kv, _ = S2O.convert(json.loads(json.dumps(spec)))
        assert hashlib.sha256(''.join(f'{k}={v!r}\n' for k, v in kv.items()).encode()).hexdigest() == GOLD_B02_OFF['override']
        assert L4.key_of({**mat, 'build_tag': 'pmsmdrive-b4cb95d78705', 'platform': 'x86_64'}) == GOLD_B02_OFF['key']


def test_magnet_ratio_reference_and_override_terms():
    kv, _ = S2O.convert({'physics': {'cogging': UNSKEWED}})
    assert kv['useCog'] == 1 and kv['cogPsiRef'] == PP.PSI_REF and 'psi' not in kv
    r, A = PP.cogging_amplitudes(kv, PP.PSI_REF)
    assert r == 1.0 and A == [DEF['b1_nm'], DEF['b2_nm'], DEF['b3_nm']]                         # 标称题面 + 无斜槽：r 精确为 1，系数原样
    kvd, _ = S2O.convert({'physics': {'cogging': True}})                                       # om_skew r7 默认：s = 1、ρ = 0.05 → 系数 × 0.05
    assert PP.cogging_amplitudes(kvd, PP.PSI_REF)[1] == [pytest.approx(0.05 * a, rel=1e-14) for a in A]
    kv2, _ = S2O.convert({'physics': {'cogging': True, 'saturation': True, 'param_set': 'fem_nonlinear'}})
    assert kv2['cogPsiRef'] == PP.PSI_REF * PP.PARAM_SETS['fem_nonlinear'] and kv2['psi'] / kv2['cogPsiRef'] == 1.0   # 同一台 Br 1.2 T 机组
    spec, mat = _spec({'cogging': True})
    kv3, _ = S2O.convert(spec)
    assert kv3['psi'] / kv3['cogPsiRef'] == pytest.approx(0.95, abs=1e-4)                          # B02 题面 ψf = 0.95 × 标称
    assert mat['physics']['cogging'] == {k: float(v) for k, v in DEF.items()} and mat['physics']['_params_version'] == PP.PARAMS_VERSION
    hot = PP.effective(dict(kv, useThermal=1, thMagnet=1, thTm0=90.0, thAlphaBr=-0.0012))['psi_eff']
    assert PP.cogging_amplitudes(dict(kv, useThermal=1), hot)[0] == pytest.approx(1 - 0.0012 * 70, rel=1e-12)
    assert physics.summary(physics.normalize({'cogging': True}))['on'] == ['cogging']


@pytest.mark.parametrize('phys,plant,match', [
    ({'cogging': {'b1_nm': 11.0}}, None, '超出'),
    ({'cogging': {'k_scale': 1.6}}, None, '超出'),                                    # r6-2：上限 1.5
    ({'cogging': {'k_scale': -0.1}}, None, '超出'),
    ({'cogging': {'b1_nm': -10.0, 'b3_nm': 1.0, 'k_scale': 1.5, **UNSKEWED, **{f'b{k}_x{j}': 0.0 for k in (1, 2, 3) for j in (1, 2, 3)}}}, None, '峰值'),   # 峰值 16.5 N·m > 16（无斜槽）
    ({'cogging': {'phase_deg': 1.0}}, None, '未知参数'),
    ({'cogging': 'yes'}, None, '必须为'),
    ({'cogging': {'k_scale': float('nan')}}, None, '有限数'),
    ({'cogging': True}, {'psi_f_wb': 0.2}, '磁钢比'),                                   # r = 0.68 < 0.78
    ({'cogging': True}, {'psi_f_wb': 0.33}, '磁钢比'),                                  # r = 1.128 > 1.10
    ({'cogging': True, 'thermal': {'magnet': True, 'tm0_c': 120.0, 'alpha_br': -0.0025}}, None, '磁钢比'),  # r = 0.95·(1 − 0.25) = 0.71
    ({'cogging': True, 'param_set': 'fem_nonlinear'}, None, 'saturation'),           # fem_nonlinear 仍要求饱和
])
def test_rejections_through_evaluate(phys, plant, match):
    p = dict(B02['plant'], **(plant or {}))
    r = L4.evaluate(p, B02['scenario'], B02['submission'], options={'physics': phys}, backend=Never())
    assert r['status'] == 'rejected_input' and match in r['reason'], r['reason']


def test_magnet_ratio_and_peak_bounds_exactly():
    """OM_REVIEW_R6 M1（P3b/P11 变异未被发现）：磁钢比 r 的上下界与峰值上限，各取刚好在界内与刚好在界外的值。"""
    def errs(phys, psi=None):
        spec = {'physics': phys}
        if psi is not None: spec['plant'] = {'psi_f_wb': psi}
        return PP.check_effective_spec(spec)
    for f, ok in ((0.7801, True), (0.7799, False), (1.0999, True), (1.1001, False)):
        e = errs({'cogging': True}, PP.PSI_REF * f)
        assert (e == []) == ok and (ok or '磁钢比' in e[0]), (f, e)
    inside = {'b1_nm': -10.0, 'b2_nm': 0.0, 'b3_nm': 0.6, 'k_scale': 1.5, **UNSKEWED}      # 峰值 1.5 × 10.6 = 15.9（无斜槽；om_skew r7 默认 s = 1 时系数 × 0.05）
    outside = dict(inside, b3_nm=0.7)                                           # 峰值 1.5 × 10.7 = 16.05
    zero = {f'b{k}_x{j}': 0.0 for k in (1, 2, 3) for j in (1, 2, 3)}
    for c, ok in ((inside, True), (outside, False)):
        e = errs({'cogging': {**c, **zero}})
        assert (e == []) == ok and (ok or '峰值' in e[0]), (c, e)
    pk = PP.cogging_peak([-10.0 * 1.5, 0.0, 0.6 * 1.5]); assert 15.85 < pk < 16.0


def test_hand_written_override_requires_full_cogging_set():
    base, _ = S2O.convert({'physics': {'cogging': True}})
    S2O.check_override(dict(base), cog_skew_confirmed=True)
    for drop in ('cogPsiRef', 'cogB2', 'cogD13', 'cogK'):
        with pytest.raises(ValueError, match='useCog=1 时必须写全参数.*' + drop): S2O.check_override({k: v for k, v in base.items() if k != drop}, cog_skew_confirmed=True)
    with pytest.raises(ValueError, match='useCog=1 时必须写全参数'): S2O.check_override({'useCog': 1.0, 'stopTime': 1.200001}, cog_skew_confirmed=True)
    with pytest.raises(ValueError, match='cogPsiRef'): S2O.check_override(dict(base, cogPsiRef=0.5), cog_skew_confirmed=True)
    with pytest.raises(ValueError, match='整数'): S2O.check_override(dict(base, useCog=0.5), cog_skew_confirmed=True)


# ---------------- 引擎（真实仿真） ----------------
def _eval(eng, ov_text, d):
    d.mkdir(parents=True, exist_ok=True); ov = d / 'in.override'; ov.write_text(ov_text)
    p = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(ov), str(d / 'o')], env={**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)},
                       capture_output=True, text=True, timeout=600)
    return p.returncode, json.loads((d / 'o/metrics.json').read_text()), d / 'o'


def _static_override(name, a_deg):
    kv, _ = S2O.convert(dict(plant=dict(inertia_kgm2=1e6), scenario=dict(vdc_v=10.0, target_speed_rpm=0.0, load_torque_nm=0.0, duration_s=2e-4),
                             physics=dict(cogging=variant(name))))
    st = kv.pop('stopTime'); kv['theta0'] = math.radians(a_deg); kv['stopTime'] = st
    return COGD + ''.join(f'{k}={v!r}\n' for k, v in kv.items()), [kv['cogB1'], kv['cogB2'], kv['cogB3']]


def _static_sweep(eng, tmp, name, shift=0.0):
    def one(a):
        txt, coef = _static_override(name, a + shift)
        rc, mj, o = _eval(eng, txt, tmp / name / f'{a:.5f}')
        assert rc == 0 and mj['status'] == 'ok' and mj['build_tag'] == NEW_TAG, mj.get('reason')
        c = list(csv.DictReader(open(o / 'control_om.csv'))); g = list(csv.DictReader(open(o / 'cogging_om.csv')))
        return dict(T=float(c[-1]['torque_nm']), cog=float(g[-1]['cogging_torque_nm']), formula=series(coef, a + shift),
                    i=max(abs(float(c[-1]['id_a'])), abs(float(c[-1]['iq_a']))), dth=float(c[-1]['angle_rad']) - math.radians(a + shift))
    with cf.ThreadPoolExecutor(max(1, min(4, os.cpu_count() or 1))) as ex: return list(ex.map(one, FINE_A))


@needs_engine
def test_static_locked_rotor_simulation_matches_fe_and_detects_misalignment(tmp_path):
    """锁定转子（J 1e6）、近零电流（Vdc 10 V、目标 0 rpm）在 fine 16 个角度的真实仿真：control_om.csv 末行 torque_nm（模型右端项）与有限元 fine 最大差
    ≤ 0.40 N·m、基波相位差 ≤ 0.05°；与 standard 也在容差内；电流引起的转矩 < 1e-3 N·m；转子角漂移 < 1e-9 rad；齿槽列与解析式 < 1e-9 N·m。
    同一判据下：相位错开半个齿距、反号、错开 0.5° 都不合格（角度基准的测试是"会变红"的）。"""
    eng = paths.ensure_engine()
    R = _static_sweep(eng, tmp_path, 'nominal')
    sim = [r['T'] for r in R]
    ok, mx, dph = static_verdict(sim, FINE_T)
    assert ok and mx < 0.36 and abs(dph) < TOL_PHASE, (mx, dph)
    assert static_verdict(sim, STD_T)[0]
    assert max(abs(r['T'] - r['cog']) for r in R) < 1e-3 and max(r['i'] for r in R) < 1e-3
    assert max(abs(r['cog'] - r['formula']) for r in R) < 1e-9 and max(abs(r['dth']) for r in R) < 1e-9
    for name, shift in (('half_pitch', 0.0), ('reversed', 0.0), ('nominal', 0.5)):
        bad = [r['T'] for r in _static_sweep(eng, tmp_path / f'{name}_{shift}', name, shift)]
        ok2, mx2, dph2 = static_verdict(bad, FINE_T)
        assert not ok2 and mx2 > 1.0, (name, shift, mx2, dph2)


@needs_engine
def test_energy_with_cogging_potential(tmp_path):
    """B02 + cogging（规格路径与带 θ0 的 override 路径）：电气-机械能量残差（储能含齿槽势能）|·| < 1e-8 J；势能列末行 = 解析式 Wcog(θ_end) − Wcog(θ0)；
    去掉势能项后残差 ≥ 1e-2 J（势能项是必需的，不是可有可无的修正）；physics 标志含 useCog=1。evaluate 路径同样 status=ok、l4.call.physics.on=['cogging']。"""
    eng = paths.ensure_engine()
    spec = dict(EXP['cases']['B02_d3_classical']['spec'], physics={'cogging': UNSKEWED})
    for th in (0.0, 0.07):
        kv, _ = S2O.convert(json.loads(json.dumps(spec))); st = kv.pop('stopTime')
        if th: kv['theta0'] = th
        kv['stopTime'] = st
        rc, mj, o = _eval(eng, COGD + ''.join(f'{k}={v!r}\n' for k, v in kv.items()), tmp_path / f'th{th}')
        assert rc == 0 and mj['status'] == 'ok' and mj['build_tag'] == NEW_TAG
        en = mj['energy']
        assert en['physics'].get('useCog') == 1 and abs(en['energy_residual_j']) < 1e-8, en
        assert abs(en['cogging_energy_j']) > 1e-2 and abs(en['energy_residual_j'] + en['cogging_energy_j']) > 1e-2
        g = list(csv.DictReader(open(o / 'cogging_om.csv')))
        r = float(g[-1]['magnet_ratio']); x = r - 1; th_end = float(g[-1]['angle_rad'])
        A = [kv[f'cogK'] * (kv[f'cogB{k}'] + x * (kv[f'cogD{k}1'] + x * (kv[f'cogD{k}2'] + x * kv[f'cogD{k}3']))) for k in (1, 2, 3)]
        W = sum(A[k - 1] / (48 * k) * (math.cos(48 * k * th_end) - math.cos(48 * k * th)) for k in (1, 2, 3))
        assert abs(W - en['cogging_energy_j']) < 1e-9 and abs(r - 0.95) < 1e-4
        assert len(g) == len(list(csv.DictReader(open(o / 'physics_om.csv'))))
    r = L4.evaluate(**B02, options={'physics': {'cogging': UNSKEWED}}, backend=L4.LocalBackend(scripts_dir=paths.SCRIPTS, engine_dir=eng),
                    cache=L4.ResultCache(tmp_path / 'c'))
    assert r['status'] == 'ok' and r['l4']['call']['physics']['on'] == ['cogging'] and abs(r['metadata']['energy']['energy_residual_j']) < 1e-8


@needs_engine
@pytest.mark.skipif(PLAT not in ('x86_64', 'aarch64'), reason='只有 x86_64 与 aarch64 的全关参考')
def test_all_off_23_cases_with_usecog0_bitwise(tmp_path):
    """第三种"关"的写法：五个开关都写 0（含 useCog=0）。23 工况 control_om.csv 与 b4cb95d78705 的本平台参考逐字节相同，9 项指标相同，不写 physics/cogging csv。"""
    eng = paths.ensure_engine()
    off = 'useInvDrop=0\nuseIronLoss=0\nuseSat=0\nuseThermal=0\nuseCog=0\n'
    def one(case):
        lines = ALLOFF['cases'][case]['override'].splitlines(True); stop = next(l for l in lines if l.startswith('stopTime'))
        rc, mj, o = _eval(eng, ''.join(l for l in lines if not l.startswith('stopTime')) + off + stop, tmp_path / case)
        ref = ALLOFF['cases'][case][PLAT]
        return case, (rc == 0 and mj['status'] == 'ok' and hashlib.sha256((o / 'control_om.csv').read_bytes()).hexdigest() == ref['control_sha256']
                      and mj['metrics'] == ref['metrics'] and not (o / 'physics_om.csv').exists() and not (o / 'cogging_om.csv').exists() and mj['build_tag'] == NEW_TAG)
    with cf.ThreadPoolExecutor(max(1, min(4, os.cpu_count() or 1))) as ex: res = list(ex.map(one, sorted(ALLOFF['cases'])))
    assert len(res) == 23 and all(ok for _, ok in res), [c for c, ok in res if not ok]


@needs_engine
def test_other_switches_without_cogging_equal_round5_expected(tmp_path):
    """只开其它开关（显式 cogging:false）：第五轮 6 个物理参考工况（selfcheck_expected.json physics_ref，构建 b4cb95d78705 在 x86_64 上生成）
    的 9 项指标与能量项，新构建在 x86_64 上逐位相同（其它平台相对差 < 1e-6，与发布自检同一口径）；不写 cogging_om.csv；标志里没有 useCog。"""
    eng = paths.ensure_engine(); pr = EXP['physics_ref']
    assert pr['build_tag'] == 'pmsmdrive-b4cb95d78705' and pr['params_version'] == 'om_params-r5-2'
    for name, e in pr['cases'].items():
        spec = json.loads(json.dumps(e['spec'])); spec['physics'] = dict(spec['physics'], cogging=False)
        (tmp_path / f'{name}.json').write_text(json.dumps(spec))
        p = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(tmp_path / f'{name}.json'), str(tmp_path / name)],
                           env={**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)}, capture_output=True, text=True, timeout=600)
        mj = json.loads((tmp_path / name / 'metrics.json').read_text()); en = mj['energy']
        assert p.returncode == 0 and mj['status'] == 'ok' and en['physics'] == e['physics_flags'] and not (tmp_path / name / 'cogging_om.csv').exists(), name
        if PLAT == 'x86_64':
            assert mj['metrics'] == e['metrics'] and all(en[k] == v for k, v in e['energy'].items()), name
        else:
            assert all(abs(mj['metrics'][k] - v) <= 1e-6 * max(abs(v), 1e-9) for k, v in e['metrics'].items() if v is not None), name


@needs_engine
def test_cogging_on_with_zero_amplitude_is_bitwise_base(tmp_path):
    """结构检查（om_msl 在 MSL_R6 报告的 omc 陷阱：日志行里引用连续量可能把控制器 algorithm 拉进 ODE 右端的非线性系统、日志行重复且不报错）：
    开 cogging 但 k_scale = 0（Tcog ≡ 0）时，B02 的 control_om.csv 必须与物理全关逐字节相同；control/physics/cogging 三个 csv 行数都是 duration/Ts + 1，
    时间戳无重复。"""
    eng = paths.ensure_engine(); env = {**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)}
    out = {}
    for n, ph in (('off', None), ('k0', {'cogging': {'k_scale': 0.0}})):
        spec = dict(EXP['cases']['B02_d3_classical']['spec'], **({'physics': ph} if ph else {}))
        (tmp_path / f'{n}.json').write_text(json.dumps(spec))
        p = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(tmp_path / f'{n}.json'), str(tmp_path / n)], env=env, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-800:]
        out[n] = tmp_path / n
    assert (out['off'] / 'control_om.csv').read_bytes() == (out['k0'] / 'control_om.csv').read_bytes()
    for f in ('control_om.csv', 'physics_om.csv', 'cogging_om.csv'):
        t = [l.split(',')[0] for l in (out['k0'] / f).read_text().splitlines()[1:]]
        assert len(t) == 8000 and len(set(t)) == 8000, f
    assert not (out['off'] / 'cogging_om.csv').exists()


@needs_engine
def test_hot_magnet_scales_cogging_through_the_engine(tmp_path):
    """OM_REVIEW_R6 M1（变异 C6：模型里 cogX 用 psi 代替 psiE 时全部测试仍通过）：thermal.magnet、磁钢 80 °C（αBr −0.0012/K → r = 0.928）+ cogging，
    锁定转子的真实仿真：cogging_om.csv 的 magnet_ratio 列 = 1 − 0.0012·60，torque_nm 与 r = 0.928 的解析值一致（< 1e-3 N·m），与 r = 1 的值明显不同；
    两个角度的转矩比约 0.72（峰峰值 4.49 对 6.24 N·m，约 −28%）。"""
    eng = paths.ensure_engine(); r = 1 - 0.0012 * (80.0 - 20.0)
    def coef(kv, rr):
        x = rr - 1; return [kv['cogK'] * (kv[f'cogB{k}'] + x * (kv[f'cogD{k}1'] + x * (kv[f'cogD{k}2'] + x * kv[f'cogD{k}3']))) for k in (1, 2, 3)]
    got = {}
    for a in (1.875, 5.625):
        kv, _ = S2O.convert(dict(plant=dict(inertia_kgm2=1e6), scenario=dict(vdc_v=10.0, target_speed_rpm=0.0, load_torque_nm=0.0, duration_s=2e-4),
                                 physics=dict(cogging=UNSKEWED, thermal=dict(magnet=True, tm0_c=80.0))))
        st = kv.pop('stopTime'); kv['theta0'] = math.radians(a); kv['stopTime'] = st
        rc, mj, o = _eval(eng, COGD + ''.join(f'{k}={v!r}\n' for k, v in kv.items()), tmp_path / f'{a}')
        assert rc == 0 and mj['status'] == 'ok' and mj['energy']['physics'].get('useCog') == 1 and mj['energy']['physics'].get('useThermal') == 1
        g = list(csv.DictReader(open(o / 'cogging_om.csv'))); c = list(csv.DictReader(open(o / 'control_om.csv')))
        assert float(g[-1]['magnet_ratio']) == pytest.approx(r, rel=1e-12) and mj['energy']['magnet_ratio'] == pytest.approx(r, rel=1e-12)
        T = float(c[-1]['torque_nm']); got[a] = T
        assert abs(T - series(coef(kv, r), a)) < 1e-3 and abs(T - series(coef(kv, 1.0), a)) > 0.5, (a, T)
    kv1, _ = S2O.convert({'physics': {'cogging': UNSKEWED}})
    grid = lambda A: (lambda g: max(g) - min(g))([series(A, i * 7.5 / 3600) for i in range(3600)])
    assert grid(coef(kv1, r)) / grid(coef(kv1, 1.0)) == pytest.approx(0.72, abs=0.01)


@needs_engine
@pytest.mark.parametrize('where', ['first', 'middle', 'last', 'comment_first'])
def test_comment_and_directive_lines_never_skip_checks(tmp_path, where):
    """OM_REVIEW_R6 M1/M4（变异 P9 未被发现；第五轮 eval_case.sh 遇到含 '=' 的 '#@' 行即中止解析）：手写 override 同时开 useSat + useCog + useThermal，
    确认行 `#@ ldlq=unsat_limit`（及普通注释行）放在第一行/中间/末尾：(a) 正常热工况 status=ok，能量段标志全部正确、齿槽势能计入（残差 < 1e-8 J）、热平衡字段存在；
    (b) 运行中绕组温度超过 180 °C 的工况必须 physical_failure（第五轮代码在确认行位于第一行时返回 ok，复核者构造到 207.7 °C）。与规格路径结果一致。"""
    eng = paths.ensure_engine(); env = {**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)}
    base = EXP['cases']['B02_d3_classical']['spec']
    for case, th, want in (('normal', True, 'ok'), ('hot', dict(tw0_c=179.5, tc0_c=179.5, c_w_j_per_k=1.0, r_wc_k_per_w=10.0), 'physical_failure')):
        spec = dict(base, physics=dict(saturation=True, cogging=UNSKEWED, thermal=th))
        kv, _ = S2O.convert(json.loads(json.dumps(spec)))
        lines = [f'{k}={v!r}\n' for k, v in kv.items()]
        d = PP.LDLQ_DIRECTIVE + '\n' + COGD   # om_skew r7：两条确认行一起放
        if where == 'first': lines = [d] + lines
        elif where == 'middle': lines = lines[:5] + ['# a comment = with equals sign\n', d] + lines[5:]
        elif where == 'last': lines = lines + [d]                          # stopTime 在确认行之前
        else: lines = ['# leading comment, x=1\n', d] + lines
        rc, mj, o = _eval(eng, ''.join(lines), tmp_path / f'{case}_{where}')
        (tmp_path / f'{case}.json').write_text(json.dumps(spec))
        ps = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(tmp_path / f'{case}.json'), str(tmp_path / f'{case}_spec')], env=env, capture_output=True, text=True)
        ms = json.loads((tmp_path / f'{case}_spec/metrics.json').read_text())
        assert mj['status'] == ms['status'] == want, (case, where, mj.get('reason'), ms.get('reason'))
        if want == 'ok':
            en = mj['energy']
            assert en['physics'] == {'useInvDrop': 0, 'useIronLoss': 0, 'useSat': 1, 'useThermal': 1, 'useCog': 1}, en['physics']
            assert abs(en['energy_residual_j']) < 1e-8 and abs(en['cogging_energy_j']) > 1e-2 and 'thermal_residual_j' in en and abs(en['thermal_residual_j']) < 1e-6
            assert en == ms['energy'] and mj['metrics'] == ms['metrics']
        else:
            assert rc == 4 and '模型有效域' in mj['reason'] and '180' in mj['reason']
