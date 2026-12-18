"""om_skew r7（人类裁决 H9：定子斜一个齿距；总控裁决 T16）：斜槽计入 L4 的有限元参数与 cogging 开关。
覆盖：(1) 全关与不涉及的组合不变（另见 alloff23 / cogging / params 的既有测试）；skew_pitch = 0 时 override 文本与 om_cogging-r6-2 逐字节相同；
(2) 多切片实现的自检（σ_k 与对 sin(48kθ) 做轴向数值平均一致，含符号）、斜槽参数集 fem_nonlinear_skew 的内部分解、磁链图对"斜槽平均后的有限元表"的残差、
增量电感、真实仿真稳态；(3) 齿槽：默认 s = 1 的锁定转子扫角真实仿真 = 残余 ρ × 无斜槽波形；s = 0.5 与对 16 位置有限元数据直接滑动平均一致
（且带符号的 sinc 比 |sinc| 更接近）；(6) 拒绝与各路径（evaluate、spec2override、eval_case.sh 的手写 override、LocalBackend 的 {override} 命令）一致。
r7-2（OM_REVIEW_R7）：(R7-1) 客户端与执行侧参数表版本不一致时，队列（run.sh 信封 → eval_case.sh）、LocalBackend、classify 都明确拒绝；
(R7-7) 只带 ldlq 确认行时开 cogging 的手写 override 被拒绝；s = 1 默认 override 的金值；LocalBackend.run 直接给非法规格逐项 model_rejected。
参考数据 env/tests/fidelity_om_skew_ref.json（om/skew/make_test_ref.py 从 om/skew/skew_analysis.json 与 c_cog 原始数据生成）。
数值与推导见 om/docs/SKEW_R7.md。引擎测试需要 Linux + cc + cmake（paths.ensure_engine()）。"""
import concurrent.futures as cf, csv, hashlib, json, math, os, shutil, subprocess, sys
from pathlib import Path
import pytest
import fidelity
import fidelity_om as L4
from fidelity_om import physics, paths
from fidelity_om.testing import B02, scripts_module

PP = physics.PP
S2O = scripts_module('spec2override')
HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / 'fidelity_om_skew_ref.json').read_text())
EXP = json.loads((paths.ENGINE_SRC / 'selfcheck_expected.json').read_text())
NEW_TAG = 'pmsmdrive-b71c0cce8638'
ENGINE_OK = bool(sys.platform.startswith('linux') and shutil.which('cc') and shutil.which('cmake') and os.environ.get('L4_SKIP_ENGINE') != '1')
needs_engine = pytest.mark.skipif(not ENGINE_OK, reason='L4 引擎需要 Linux + cc + cmake（或设置了 L4_SKIP_ENGINE=1）')
B = [physics.SWITCHES['cogging'][f'b{k}_nm']['default'] for k in (1, 2, 3)]
COGD = PP.COG_SKEW_DIRECTIVE + '\n'
# om_cogging-r6-2 代码对 {'physics': {'cogging': True}} 与 B02 + cogging、B02 + 五项全开 + fem_nonlinear 写出的 override 文本 sha256（base_r5 之后的 r6-2 备份算出）
GOLD_R6_COG = dict(nominal='cdd0166cf072b4a4cc7fb0308b8231d67faeedd18035426702abee0e0299ab2d',
                   b02='72242a6c1f37131fc5aae89f1be3c4d39fd0d1c532976f0f5ea1b222de26e729',
                   b02_all5_fem='8382535252e12f484b2611f17e7638cb1da935434eb18b9109bcba43775de2c4')
GOLD_R7_DEFAULT = '45448e7ce1eac99dc114f346929ed9a174a4d3bf942418875c12648cbbfd05e8'   # {'cogging': True}（s = 1、ρ = 0.05）的 override 文本 sha256（r7-1 起）
SKEW_SET_KEYS = ('k_lm', 'ratio', 'curve_kinf', 'curve_c1', 'curve_u1', 'curve_w1', 'curve_c2', 'curve_u2', 'curve_w2', 'ld_unsat_scale', 'lq_unsat_scale')


class Never:
    platform = 'never'; supported_methods = ('rk4-segments',); default_method = 'rk4-segments'
    def build_tag(self): return 'pmsmdrive-test'
    def run(self, items): raise AssertionError('不应运行后端')


def kv_of(phys, **spec):
    return S2O.convert(dict(spec, physics=phys))[0]


def ovtext(kv):
    return ''.join(f'{k}={v!r}\n' for k, v in kv.items())


class Model:
    """package.mo Drive 的饱和参数绑定与 Internal.satVal/satDer（与 test_fidelity_om_params.Model、om/params_r5/l4_formula.py 同式），参数取 override。"""
    def __init__(self, kv):
        g = lambda n: float(kv[n]) if n in kv else (PP.PLANT_DEFAULTS[n] if n in PP.PLANT_DEFAULTS else float(PP.MODELICA_DEFAULTS[n]))
        self.Ld, self.Lq, self.psi = g('Ld'), g('Lq'), g('psi')
        self.raw, self.draw = PP.sat_curve(*(g(n) for n in ('satK', 'satC1', 'satU1', 'satW1', 'satC2', 'satU2', 'satW2'))); self.nrm = self.raw(1.0)
        self.Lm = g('satKLm') * min(self.Ld, self.Lq); self.Lsd, self.Lsq = self.Ld - self.Lm, self.Lq - self.Lm
        self.ifA = g('satRatio') * PP.PSI_REF / self.Lm
        self.ifM = self.ifA * PP.sat_inverse(self.raw, self.nrm, self.psi / PP.PSI_REF)
    def core(self, i, j):
        x = math.sqrt((i + self.ifM) ** 2 + j ** 2 + 1e-6); u = x / self.ifA
        f = PP.PSI_REF * self.raw(u) / self.nrm; return x, f, PP.PSI_REF * self.draw(u) / self.nrm / self.ifA, f / x
    def psi_dq(self, i, j):
        x, f, fp, gs = self.core(i, j); return self.Lsd * i + gs * (i + self.ifM), self.Lsq * j + gs * j
    def linc(self, i, j):
        x, f, fp, gs = self.core(i, j); cd, cq = (i + self.ifM) / x, j / x
        return self.Lsd + gs + (fp - gs) * cd * cd, self.Lsq + gs + (fp - gs) * cq * cq


def series(coef, a_deg):
    return sum(c * math.sin(48 * k * math.radians(a_deg)) for k, c in enumerate(coef, 1))


# ---------------- 参数表、σ_k 与 override（不需要引擎） ----------------
def test_skew_parameters_and_param_set_table():
    tab = physics.SWITCHES['cogging']
    assert tab['skew_pitch']['default'] == 1.0 and tab['skew_pitch']['range'] == (0.0, 1.5) and tab['skew_pitch']['override'] is None
    assert tab['residual']['default'] == 0.05 and tab['residual']['range'] == (0.0, 0.5) and tab['residual']['basis'] == 'assumed' and tab['residual']['assumed']
    assert tab['skew_pitch']['basis'] == 'data_on_assumption' and 'H9' in tab['skew_pitch']['source'] and '假设' in tab['residual']['source']
    assert set(physics.PARAM_SETS) == {'nominal', 'fem_nonlinear', 'fem_nonlinear_skew'}
    ps = physics.PARAM_SETS['fem_nonlinear_skew']
    assert ps['needs_saturation'] and ps['basis'] == 'data_on_assumption' and physics.PARAM_SETS['fem_nonlinear']['needs_saturation']
    # 参数集数值 = 斜槽分析的拟合结果（逐位）
    assert PP.PARAM_SETS['fem_nonlinear_skew'] * PP.PSI_REF == pytest.approx(REF['param_set']['psi_f_noload_wb'], rel=1e-15)
    sd = PP.PARAM_SET_DEFAULTS['fem_nonlinear_skew']['saturation']
    want = dict(k_lm=REF['param_set']['k_lm'], ratio=REF['param_set']['ratio'], ld_unsat_scale=REF['param_set']['ld_unsat_scale'],
                lq_unsat_scale=REF['param_set']['lq_unsat_scale'], **REF['param_set']['curve'])
    assert set(sd) == set(SKEW_SET_KEYS) and all(sd[k] == want[k] for k in SKEW_SET_KEYS), {k: (sd[k], want[k]) for k in SKEW_SET_KEYS if sd[k] != want[k]}
    ir = PP.PARAM_SET_DEFAULTS['fem_nonlinear_skew']['iron_loss']
    for k in ('bt0_t', 'by0_t'): assert ir[k] == pytest.approx(physics.SWITCHES['iron_loss'][k]['default'] * REF['bt_by_scale'], rel=1e-15)
    # 斜槽后的空载基波磁链：有限元多切片 0.98862（= sin15°/15°，c_noload 48 位置）；拟合后的参数集比 fem_nonlinear 低 1.2%（拟合在 (0,0) 处残差 0.07 mWb）
    assert REF['noload']['psi_d_fundamental_ratio'] == pytest.approx(math.sin(math.pi / 12) / (math.pi / 12), abs=1e-5)
    r = PP.PARAM_SETS['fem_nonlinear_skew'] / PP.PARAM_SETS['fem_nonlinear']
    assert 0.985 < r < 0.992 and abs(r - REF['noload']['psi_d_fundamental_ratio']) < 1e-3


def test_sigma_equals_numerical_slice_average_with_sign():
    """σ_k（physics_params.cog_sigma，ρ = 0）= 对 sin(48kθ) 在 [−sτ/2, sτ/2] 上做轴向数值平均（中点规则 4096 片）的增益，含符号；s = 1 时精确为 0。"""
    for k in (1, 2, 3):
        for s in (0.0, 0.2, 0.25, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5):
            n = 4096; w = s * 7.5
            num = sum(math.sin(48 * k * math.radians(0.37 / k - w / 2 + (j + 0.5) * w / n)) for j in range(n)) / n if s else math.sin(48 * k * math.radians(0.37 / k))
            assert PP.cog_sigma(k, s, 0.0) == pytest.approx(num / math.sin(48 * k * math.radians(0.37 / k)), abs=2e-6), (k, s)
        assert PP.cog_sigma(k, 1.0, 0.0) == 0.0 and PP.cog_sigma(k, 0.0, 0.37) == 1.0
    assert PP.cog_sigma(2, 0.75, 0.0) < 0     # 0.5 < s < 1 时 k = 2 反相
    for rho in (0.0, 0.05, 0.2, 0.5):
        assert PP.cog_sigma(1, 1.0, rho) == pytest.approx(rho, abs=1e-15)
        assert PP.cog_sigma(1, 0.5, rho) == pytest.approx((1 - rho) * 2 / math.pi + rho, rel=1e-14)


def test_override_coefficients_carry_sigma_and_s0_is_r6_bitwise():
    base = kv_of({'cogging': {'skew_pitch': 0.0}})
    assert hashlib.sha256(ovtext(base).encode()).hexdigest() == GOLD_R6_COG['nominal']                 # s = 0：与 r6 逐字节相同
    b02 = dict(EXP['cases']['B02_d3_classical']['spec'])
    assert hashlib.sha256(ovtext(S2O.convert(dict(b02, physics={'cogging': {'skew_pitch': 0.0}}))[0]).encode()).hexdigest() == GOLD_R6_COG['b02']
    all5 = {'cogging': {'skew_pitch': 0.0}, 'saturation': True, 'iron_loss': True, 'inverter_drop': True, 'thermal': True, 'param_set': 'fem_nonlinear'}
    assert hashlib.sha256(ovtext(S2O.convert(dict(b02, physics=all5))[0]).encode()).hexdigest() == GOLD_R6_COG['b02_all5_fem']
    for s in (1.0, 0.5, 0.75, 0.25, 1.3):
        for rho in (0.0, 0.05, 0.2):
            kv = kv_of({'cogging': {'skew_pitch': s, 'residual': rho}})
            for k, names in zip((1, 2, 3), PP.COG_NAMES):
                sig = PP.cog_sigma(k, s, rho)
                assert all(kv[n] == base[n] * sig for n in names), (s, rho, k)
            assert {n: v for n, v in kv.items() if not n.startswith('cogB') and not n.startswith('cogD')} == \
                   {n: v for n, v in base.items() if not n.startswith('cogB') and not n.startswith('cogD')}
    d = kv_of({'cogging': True})
    assert hashlib.sha256(ovtext(d).encode()).hexdigest() == GOLD_R7_DEFAULT                      # s = 1 默认的金值（OM_REVIEW_R7 Q8）
    assert [d[f'cogB{k}'] for k in (1, 2, 3)] == [b * PP.cog_sigma(k, 1.0, 0.05) for k, b in zip((1, 2, 3), B)]
    grid = lambda A: (lambda g: max(g) - min(g))([series(A, i * 7.5 / 3600) for i in range(3600)])
    assert grid([d[f'cogB{k}'] for k in (1, 2, 3)]) == pytest.approx(0.05 * 6.2441, abs=2e-4)          # 默认残余峰峰值 ≈ 0.312 N·m


def test_cogging_default_change_reaches_spec_and_cache_key():
    def mat(p):
        fid, lp, vp = L4._env(); c = fidelity.normalize(B02['scenario'], B02['submission'])
        solver, phys = L4.normalize_options({'physics': p}, Never()); return L4.build_item(vp(B02['plant']), c, solver, phys, False)
    s1, m1 = mat({'cogging': True}); s0, m0 = mat({'cogging': {'skew_pitch': 0}}); s1b, m1b = mat({'cogging': {'skew_pitch': 1.0, 'residual': 0.05}})
    assert s1['physics']['cogging']['skew_pitch'] == 1.0 and s1['physics']['cogging']['residual'] == 0.05 and s0['physics']['cogging']['skew_pitch'] == 0.0
    k = lambda m: L4.key_of({**m, 'build_tag': NEW_TAG, 'platform': 'x86_64'})
    assert k(m1) == k(m1b) and k(m1) != k(m0) and m1['physics']['_params_version'] == 'om_skew-r7-2'
    sm = physics.summary(physics.normalize({'cogging': {'skew_pitch': 0}}))
    assert 'skew_pitch' in sm['note'] and 'H9' in sm['note']
    assert 'fem_nonlinear_skew' in physics.summary(physics.normalize({'saturation': True, 'param_set': 'fem_nonlinear'}))['note']
    sk = physics.summary(physics.normalize({'cogging': True, 'saturation': True, 'param_set': 'fem_nonlinear_skew'}))
    assert 'note' not in sk and sk['cogging_skew'] == {'skew_pitch': 1.0, 'residual': 0.05}             # r7-2：生效的 s、ρ 写进元数据
    assert 'cogging_skew' not in physics.summary(physics.normalize({'saturation': True}))


def test_skew_set_defaults_user_override_and_cogging_reference():
    n = physics.normalize({'saturation': True, 'iron_loss': True, 'param_set': 'fem_nonlinear_skew'})
    assert all(n['saturation'][k] == PP.PARAM_SET_DEFAULTS['fem_nonlinear_skew']['saturation'][k] for k in SKEW_SET_KEYS)
    assert n['iron_loss']['bt0_t'] == PP.PARAM_SET_DEFAULTS['fem_nonlinear_skew']['iron_loss']['bt0_t']
    n2 = physics.normalize({'saturation': {'k_lm': 0.9}, 'param_set': 'fem_nonlinear_skew'})    # 用户显式值优先
    assert n2['saturation']['k_lm'] == 0.9 and n2['saturation']['ratio'] == PP.PARAM_SET_DEFAULTS['fem_nonlinear_skew']['saturation']['ratio']
    n3 = physics.normalize({'saturation': True, 'param_set': 'fem_nonlinear'})                 # 其它参数集的默认值不变
    assert all(n3['saturation'][k] == physics.SWITCHES['saturation'][k]['default'] for k in SKEW_SET_KEYS)
    kv = kv_of({'saturation': True, 'cogging': True, 'param_set': 'fem_nonlinear_skew'})
    assert kv['psi'] == PP.PSI_REF * PP.PARAM_SETS['fem_nonlinear_skew'] and kv['psi'] / kv['cogPsiRef'] == 1.0   # 同一台 Br 1.2 T 机组：r = 1
    S2O.check_override(kv, ldlq_unsat_confirmed=True, cog_skew_confirmed=True)


# ---------------- 斜槽参数集对"斜槽平均后的有限元表" ----------------
def test_skew_set_internal_decomposition_equals_fit():
    M = Model(kv_of({'saturation': True, 'param_set': 'fem_nonlinear_skew'}))
    th = REF['fit_theta']
    for a, b in ((M.Lsd, th['Lsd']), (M.Lsq, th['Lsq']), (M.ifA, th['ifA'])): assert a == pytest.approx(b, rel=1e-12)
    assert M.ifM == pytest.approx(th['ifM'], rel=1e-8)


def _resid(M, grid_only=True):
    T = REF['skewed_table']; rd = rq = rt = 0.0
    for (i, j), pd0, pq0, t0, g in zip(T['points'], T['psid'], T['psiq'], T['Tdq'], T['grid49']):
        if grid_only and not g: continue
        pd, pq = M.psi_dq(i, j)
        rd, rq, rt = max(rd, abs(pd - pd0)), max(rq, abs(pq - pq0)), max(rt, abs(6 * (pd * j - pq * i) - t0))
    return rd, rq, rt


def test_skew_set_flux_map_vs_skewed_table():
    """斜槽参数集：对斜槽平均后的有限元表（49 点）最大残差 ψd 0.38 / ψq 0.26 mWb、T_dq 0.077 N·m；无斜槽的 fem_nonlinear 对同一张表 ψd 3.8 mWb、T 0.96 N·m
    （测试能区分两套参数）。"""
    rd, rq, rt = _resid(Model(kv_of({'saturation': True, 'param_set': 'fem_nonlinear_skew'})))
    assert rd < 0.40e-3 and rq < 0.27e-3 and rt < 0.08, (rd, rq, rt)
    rd0, rq0, rt0 = _resid(Model(kv_of({'saturation': True, 'param_set': 'fem_nonlinear'})))
    assert rd0 > 3e-3 and rt0 > 0.8


def test_skew_set_small_signal_inductance():
    M = Model(kv_of({'saturation': True, 'param_set': 'fem_nonlinear_skew'}))
    for (i, j), key in (((0.0, 0.0), '0A'), ((0.0, 19.0), '0,19A')):
        fe = REF['incremental_inductance_fe_skewed'][key]; ldd, lqq = M.linc(i, j)
        assert abs(ldd * 1e3 / fe['Ld_mH'] - 1) < 0.01 and abs(lqq * 1e3 / fe['Lq_mH'] - 1) < 0.01, (key, ldd, lqq, fe)


# ---------------- 齿槽：斜槽因子对有限元数据的直接滑动平均 ----------------
def test_cogging_skew_vs_direct_moving_average_of_fe():
    """s = 0.25/0.5/0.75：模型（3 谐波 × σ_k，ρ = 0）对 16 位置有限元数据的直接滑动平均（去掉对称性禁止的均值 −0.138 N·m）最大差 ≤ 0.09 N·m；
    |sinc| 变体在 s = 0.5、0.75 时差 > 0.12 N·m（符号是必要的）。s = 1 时直接滑动平均只剩均值（峰峰值 < 1e-12）。"""
    A = REF['cog_fine16']['angle_deg']
    for s in (0.25, 0.5, 0.75, 1.0):
        d = REF['cog_fine16']['direct_moving_average'][str(s)]; m = sum(d) / len(d); d0 = [x - m for x in d]
        mod = [series([B[k - 1] * PP.cog_sigma(k, s, 0.0) for k in (1, 2, 3)], a) for a in A]
        mab = [series([B[k - 1] * abs(PP.cog_sigma(k, s, 0.0)) for k in (1, 2, 3)], a) for a in A]
        e = max(abs(x - y) for x, y in zip(mod, d0)); ea = max(abs(x - y) for x, y in zip(mab, d0))
        assert e <= 0.09, (s, e)
        if s in (0.5, 0.75): assert ea > 0.12 and ea > 2 * e, (s, ea, e)
        if s == 1.0: assert max(d) - min(d) < 1e-12 and max(abs(x) for x in mod) == 0.0


# ---------------- 拒绝与各路径（不需要引擎） ----------------
@pytest.mark.parametrize('phys,match', [
    ({'cogging': {'skew_pitch': -0.1}}, '超出'), ({'cogging': {'skew_pitch': 1.6}}, '超出'), ({'cogging': {'residual': 0.6}}, '超出'),
    ({'cogging': {'residual': -0.01}}, '超出'), ({'cogging': {'skew_pitch': float('nan')}}, '有限数'), ({'cogging': {'skew_pitch': True}}, '有限数'),
    ({'param_set': 'fem_nonlinear_skew'}, 'saturation'), ({'param_set': 'fem_nonlinear_skew', 'cogging': True}, 'saturation'),
    ({'param_set': 'FEM_nonlinear_skew', 'saturation': True}, 'param_set'),
])
def test_rejections_evaluate_and_spec2override(phys, match):
    r = L4.evaluate(B02['plant'], B02['scenario'], B02['submission'], options={'physics': phys}, backend=Never())
    assert r['status'] == 'rejected_input' and match in r['reason'], r['reason']
    with pytest.raises(ValueError, match=match): S2O.convert({'physics': phys})


def test_hand_written_override_requires_cog_skew_directive(tmp_path):
    """手写 override 开 useCog=1 而没有 `#@ cog_skew=applied`：check_override、spec2override --check 与 eval_case.sh 都 rejected_input（exit 3，原因写明 σ_k 与
    确认行），不需要引擎（入口校验先于仿真）；带确认行时通过。只开 useSat 的手写 override 不受影响（原有确认行规则）。"""
    kv = kv_of({'cogging': True})
    with pytest.raises(ValueError, match='cog_skew=applied'): S2O.check_override(dict(kv))
    S2O.check_override(dict(kv), cog_skew_confirmed=True)
    S2O.check_override(kv_of({'iron_loss': True}))                       # 不开 cogging：不需要
    for lab, text, rc_want in (('no', ovtext(kv), 3), ('yes', COGD + ovtext(kv), 0), ('comment_only', '# cog_skew=applied\n' + ovtext(kv), 3)):
        p = tmp_path / f'{lab}.override'; p.write_text(text)
        c = subprocess.run([sys.executable, str(paths.SCRIPTS / 'spec2override.py'), '--check', str(p)], capture_output=True, text=True)
        assert c.returncode == rc_want, (lab, c.stderr)
        if rc_want == 3: assert 'cog_skew=applied' in c.stderr and 'σ_k' in c.stderr
        if lab != 'yes':
            e = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(p), str(tmp_path / f'o_{lab}')], capture_output=True, text=True,
                               env={**os.environ, 'OM_FMU_ENGINE_DIR': str(tmp_path / 'no_engine_needed')})
            mj = json.loads((tmp_path / f'o_{lab}' / 'metrics.json').read_text())
            assert e.returncode == 3 and mj['status'] == 'rejected_input' and 'cog_skew=applied' in mj['reason']


def test_local_backend_override_command_gets_directives():
    """LocalBackend 的 {override} 命令：由规格生成的 override 带上对应确认行（convert 已换算/已乘 σ_k），比较时忽略 '#' 行。"""
    from fidelity_om import backends as BK
    t = BK.expected_override({'physics': {'cogging': True, 'saturation': True}}, paths.SCRIPTS)
    assert t.startswith(PP.LDLQ_DIRECTIVE + '\n' + PP.COG_SKEW_DIRECTIVE + '\n')
    t0 = BK.expected_override({}, paths.SCRIPTS)
    assert '#' not in t0 and BK._ov_dict(t) == BK._ov_dict('\n'.join(l for l in t.splitlines() if not l.startswith('#')))
    assert BK.expected_override({'physics': {'iron_loss': True}}, paths.SCRIPTS).count('#') == 0


# ---------------- 引擎（真实仿真） ----------------
def _eval(eng, ov_text, d):
    d.mkdir(parents=True, exist_ok=True); ov = d / 'in.override'; ov.write_text(ov_text)
    p = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(ov), str(d / 'o')], env={**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)},
                       capture_output=True, text=True, timeout=600)
    return p.returncode, json.loads((d / 'o/metrics.json').read_text()), d / 'o'


def _static(eng, tmp, cog, angles):
    def one(a):
        kv, _ = S2O.convert(dict(plant=dict(inertia_kgm2=1e6), scenario=dict(vdc_v=10.0, target_speed_rpm=0.0, load_torque_nm=0.0, duration_s=2e-4),
                                 physics=dict(cogging=cog)))
        st = kv.pop('stopTime'); kv['theta0'] = math.radians(a); kv['stopTime'] = st
        rc, mj, o = _eval(eng, COGD + ovtext(kv), tmp / f'{a:.5f}')
        assert rc == 0 and mj['status'] == 'ok' and mj['build_tag'] == NEW_TAG, mj.get('reason')
        c = list(csv.DictReader(open(o / 'control_om.csv')))
        return float(c[-1]['torque_nm']), [kv[f'cogB{k}'] for k in (1, 2, 3)]
    with cf.ThreadPoolExecutor(max(1, min(4, os.cpu_count() or 1))) as ex: return list(ex.map(one, angles))


@needs_engine
def test_static_locked_rotor_default_skew_and_half_skew(tmp_path):
    """锁定转子真实仿真，fine 16 个角度：(a) cogging 默认（s = 1、ρ = 0.05）的转矩 = ρ × 无斜槽 3 谐波波形（< 1e-3 N·m），峰峰值约 0.31 N·m；
    (b) s = 0.5、ρ = 0：与 16 位置有限元数据的直接滑动平均（去均值）最大差 ≤ 0.09 N·m。"""
    eng = paths.ensure_engine(); A = REF['cog_fine16']['angle_deg']
    R1 = _static(eng, tmp_path / 's1', True, A)
    for (T, coef), a in zip(R1, A):
        assert abs(T - 0.05 * series(B, a)) < 1e-3 and abs(T - series(coef, a)) < 1e-3, (a, T)
    pk = max(T for T, _ in R1) - min(T for T, _ in R1)
    assert 0.25 < pk < 0.32, pk
    R5 = _static(eng, tmp_path / 's05', {'skew_pitch': 0.5, 'residual': 0.0}, A)
    d = REF['cog_fine16']['direct_moving_average']['0.5']; m = sum(d) / 16
    assert max(abs(T - (x - m)) for (T, _), x in zip(R5, d)) <= 0.09


@needs_engine
def test_skew_set_steady_state_and_energy(tmp_path):
    """fem_nonlinear_skew + 饱和 + cogging（默认斜槽），id* = 0、500 rpm、34 N·m 的真实仿真：引擎逐行 ψ 与 L4 公式 < 1e-12 Wb；末 0.2 s 的 ψd、ψq、
    气隙转矩（减去齿槽转矩列）均值与斜槽后的有限元表（id = 0 行，iq 10/20/40 A 二次插值）相差 < 0.5 mWb / 0.1 N·m；能量残差（含齿槽势能）< 1e-8 J。"""
    eng = paths.ensure_engine()
    phys = {'saturation': True, 'cogging': True, 'param_set': 'fem_nonlinear_skew'}
    spec = dict(scenario=dict(vdc_v=400, target_speed_rpm=500.0, ramp_s=0.1, load_torque_nm=34.0, load_time_s=0.3, duration_s=1.0,
                              iq_reference_limit_a=40, id_reference_a=0.0), physics=phys)
    (tmp_path / 's.json').write_text(json.dumps(spec))
    p = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(tmp_path / 's.json'), str(tmp_path / 'o')],
                       env={**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)}, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-2000:]
    mj = json.loads((tmp_path / 'o/metrics.json').read_text())
    assert abs(mj['energy']['energy_residual_j']) < 1e-8 and mj['energy']['physics'] == {'useInvDrop': 0, 'useIronLoss': 0, 'useSat': 1, 'useThermal': 0, 'useCog': 1}
    rows = [r for r in csv.DictReader(open(tmp_path / 'o/physics_om.csv')) if float(r['time_s']) > 0.8 - 1e-9]
    M = Model(kv_of(phys, scenario=spec['scenario']))
    for r in rows[::50]:
        pd, pq = M.psi_dq(float(r['id_a']), float(r['iq_a']))
        assert abs(pd - float(r['psi_d_wb'])) < 1e-12 and abs(pq - float(r['psi_q_wb'])) < 1e-12
    mean = lambda k: sum(float(r[k]) for r in rows) / len(rows)
    i_d, i_q = mean('id_a'), mean('iq_a')
    assert abs(i_d) < 0.1 and 19 < i_q < 21
    T = REF['skewed_table']; row0 = {pt[1]: (pd, pq, t) for pt, pd, pq, t in zip(T['points'], T['psid'], T['psiq'], T['Tdq']) if pt[0] == 0}
    def lagr(n):
        xs = (10.0, 20.0, 40.0); ys = [row0[x][n] for x in xs]
        return sum(y * math.prod((i_q - xj) / (xi - xj) for xj in xs if xj != xi) for xi, y in zip(xs, ys))
    assert abs(mean('psi_d_wb') - lagr(0)) < 0.5e-3 and abs(mean('psi_q_wb') - lagr(1)) < 0.5e-3
    assert abs(mean('airgap_torque_nm') - lagr(2)) < 0.1      # physics_om.csv 的气隙转矩不含齿槽转矩（齿槽转矩在 cogging_om.csv）


@needs_engine
def test_confirmed_cog_override_equals_spec_path(tmp_path):
    """带 `#@ cog_skew=applied` 的手写 override（= convert 输出 + 确认行）与规格路径（B02 + cogging 默认斜槽）的 control/physics/cogging csv 逐字节相同。"""
    eng = paths.ensure_engine(); env = {**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)}
    spec = dict(EXP['cases']['B02_d3_classical']['spec'], physics={'cogging': True}); (tmp_path / 's.json').write_text(json.dumps(spec))
    rs = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(tmp_path / 's.json'), str(tmp_path / 'os')], env=env, capture_output=True, text=True)
    rc, mj, o = _eval(eng, COGD + ovtext(S2O.convert(json.loads(json.dumps(spec)))[0]), tmp_path / 'ov')
    assert rs.returncode == 0 and rc == 0
    assert json.loads((tmp_path / 'os/metrics.json').read_text())['params_version'] == mj['params_version'] == PP.PARAMS_VERSION   # r7-2：成功路径也报告执行侧版本
    for f in ('control_om.csv', 'physics_om.csv', 'cogging_om.csv'):
        assert (tmp_path / 'os' / f).read_bytes() == (o / f).read_bytes(), f


# ---------------- r7-2（OM_REVIEW_R7）：确认行缺口、参数表版本校验、LocalBackend 逐项拒绝 ----------------
def test_ldlq_directive_alone_does_not_confirm_cogging(tmp_path):
    """R7-7：手写 override 同时开 useSat 与 useCog，只带 `#@ ldlq=unsat_limit`（没有 `#@ cog_skew=applied`）→ 拒绝；两行都带 → 通过。"""
    kv = kv_of({'saturation': True, 'cogging': True})
    with pytest.raises(ValueError, match='cog_skew=applied'): S2O.check_override(dict(kv), ldlq_unsat_confirmed=True)
    for lab, head, rc in (('ldlq_only', PP.LDLQ_DIRECTIVE + '\n', 3), ('cog_only', COGD, 3), ('both', PP.LDLQ_DIRECTIVE + '\n' + COGD, 0)):
        p = tmp_path / f'{lab}.override'; p.write_text(head + ovtext(kv))
        c = subprocess.run([sys.executable, str(paths.SCRIPTS / 'spec2override.py'), '--check', str(p)], capture_output=True, text=True)
        assert c.returncode == rc, (lab, c.stderr)
        if lab == 'ldlq_only': assert 'cog_skew=applied' in c.stderr and 'ldlq=unsat_limit' not in c.stderr.split('useCog=1')[0][-5:]


def test_eval_case_rejects_params_version_mismatch(tmp_path):
    """R7-1 执行侧：L4_EXPECT_PARAMS_VERSION ≠ 本执行侧 PARAMS_VERSION → rejected_input（exit 3，params_version_mismatch），metrics.json 报告执行侧版本；
    一致或未设置 → 通过版本检查（这里没有引擎，所以随后是 infra_failure，但不是版本拒绝）。不需要引擎。"""
    sp = tmp_path / 's.json'; sp.write_text(json.dumps({'physics': {'cogging': True}}))
    for lab, expect, rc_want in (('mismatch', 'om_cogging-r6-2', 3), ('undeclared', '__undeclared__', 3), ('match', PP.PARAMS_VERSION, 2), ('unset', None, 2)):
        env = {**os.environ, 'OM_FMU_ENGINE_DIR': str(tmp_path / 'no_engine')}; env.pop('L4_EXPECT_PARAMS_VERSION', None)
        if expect is not None: env['L4_EXPECT_PARAMS_VERSION'] = expect
        c = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(sp), str(tmp_path / lab)], env=env, capture_output=True, text=True)
        mj = json.loads((tmp_path / lab / 'metrics.json').read_text())
        assert c.returncode == rc_want and mj['params_version'] == PP.PARAMS_VERSION, (lab, c.returncode, mj)
        if rc_want == 3: assert mj['status'] == 'rejected_input' and mj['reason'].startswith('params_version_mismatch') and expect in mj['reason']
        else: assert mj['status'] == 'infra_failure' and 'params_version' not in mj['reason']
        assert not (tmp_path / lab / 'case.override').exists() or rc_want != 3        # 版本不一致时不做转换


def test_queue_client_server_version_check(tmp_path):
    """R7-1 队列：本包客户端（版本一致）→ ok；伪造旧版本客户端 → version_mismatch（执行侧拒绝，evaluate → infra_failure，不入缓存）；
    r7-2 之前的客户端（make_eval_job 不带 --params-version，run.sh 导出 __undeclared__）→ 执行侧拒绝，结果不被当作 ok。"""
    from fidelity_om.testing import make_om_root, FakeWorker, reference_metrics
    from fidelity_om.backends import QueueBackend, classify
    root = make_om_root(tmp_path); w = FakeWorker(root, reference_metrics())
    def qb(**kw):
        return QueueBackend(root, poll_s=0.01, max_wait_s=30, sleep=w.step, **kw)
    item = dict(name='b02x', spec=S2O and json.loads(json.dumps(EXP['cases']['B02_d3_classical']['spec'])), duration_s=0.8, want_series=False,
                solver=dict(method='rk4-segments', max_step_s=2e-6))
    item['spec']['physics'] = {'cogging': True}
    o = qb().run([item])[0]
    assert o['status_class'] == 'ok', o
    assert f'export L4_EXPECT_PARAMS_VERSION={PP.PARAMS_VERSION}' in next(root.glob('jobs/*/run.sh')).read_text()
    o2 = qb(params_version='om_cogging-r6-2').run([dict(item, name='b02y')])[0]
    assert o2['status_class'] == 'version_mismatch' and o2['metrics'] is None and 'om_cogging-r6-2' in o2['detail'], o2
    r = L4.evaluate(**{k: B02[k] for k in ('plant', 'scenario', 'submission')}, options={'physics': {'cogging': True}},
                    backend=qb(params_version='om_cogging-r6-2'), cache=L4.ResultCache(tmp_path / 'c'))
    assert r['status'] == 'infra_failure' and r['l4']['failure_class'] == 'version_mismatch' and not list((tmp_path / 'c').rglob('*.json'))
    # r7-2 之前的客户端：不传 --params-version
    js = tmp_path / 'legacy'; js.mkdir(); (js / 'x.json').write_text(json.dumps(item['spec']))
    c = subprocess.run([sys.executable, str(root / 'jobs/make_eval_job.py'), 'legacy-1', str(js / 'x.json')], capture_output=True, text=True)
    assert c.returncode == 0 and 'export L4_EXPECT_PARAMS_VERSION=__undeclared__' in (root / 'jobs/legacy-1/run.sh').read_text()
    rs = (root / 'jobs/legacy-1/run.sh').read_text().split('\n', 1); (root / 'jobs/legacy-1/run.sh').write_text(rs[0] + '\nexport OM_ENGINE=fmu\n' + rs[1])
    (root / 'jobs/legacy-1/READY').touch(); w.step()
    mj = json.loads((root / 'results/legacy-1/x/metrics.json').read_text())
    assert mj['status'] == 'rejected_input' and 'params_version_mismatch' in mj['reason']
    # classify：执行侧不报告版本（旧执行侧）或版本不同 → version_mismatch；一致 → 继续正常检查
    base = dict(status='ok', build_tag='t', run={}, metrics={})
    assert classify(item, dict(base), expected_params_version='v')['status_class'] == 'version_mismatch'
    assert classify(item, dict(base, params_version='w'), expected_params_version='v')['status_class'] == 'version_mismatch'
    assert classify(item, dict(base, params_version='v'), expected_params_version='v')['status_class'] != 'version_mismatch'


def test_local_backend_scripts_version_mismatch_and_bad_spec(tmp_path):
    """R7-1 本地：LocalBackend 的 scripts_dir（执行侧脚本）版本与客户端不同 → eval_case.sh 拒绝 → version_mismatch（不需要引擎）。
    R7-8(b)：绕过 evaluate 直接给非法规格 → 该项 model_rejected，同批合法项照常（这里合法项因无引擎为 infra 类，但不抛出）。"""
    from fidelity_om.backends import LocalBackend
    sd = tmp_path / 'model/scripts'; shutil.copytree(paths.SCRIPTS, sd)
    p = sd / 'physics_params.py'; t = p.read_text(); p.write_text(t.replace(f"PARAMS_VERSION = '{PP.PARAMS_VERSION}'", "PARAMS_VERSION = 'om_cogging-r6-2'", 1))
    it = dict(name='a', spec={'physics': {'cogging': True}}, duration_s=0.8, want_series=False, solver=dict(method='rk4-segments', max_step_s=2e-6))
    o = LocalBackend(scripts_dir=sd, engine_dir=tmp_path / 'no_engine', workdir=tmp_path / 'w').run([it])[0]
    assert o['status_class'] == 'version_mismatch' and "'om_cogging-r6-2'" in o['detail'], o
    assert 'params_version_mismatch' in o['detail']           # 执行侧 eval_case.sh 自己就拒绝了（LocalBackend 把客户端版本放进子进程环境），不只靠 classify
    bad = dict(it, name='b', spec={'physics': {'cogging': {'skew_pitch': 2.0}}})
    outs = LocalBackend(scripts_dir=paths.SCRIPTS, engine_dir=tmp_path / 'no_engine', workdir=tmp_path / 'w2').run([bad, dict(it, name='c')])
    assert outs[0]['status_class'] == 'model_rejected' and 'skew_pitch' in outs[0]['detail'] and outs[1]['status_class'] != 'model_rejected'
