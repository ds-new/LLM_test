"""F-TUN v6（规格第 4 版）：默认 mode='window'——宽分布 + 每题按可达性能设阈值（可行增益窗口随题移动）；
mode='legacy'——第 1–3.2 版的 v5 物理分布与固定阈值（只供 H1 回归与对照）。"""
import math
from . import common as C
from . import _guard
from .runtime import evaluate

LIMITS = dict(overshoot_percent=[4.0, 3.88, 3.84, 3.78, 3.70], settling_time_s=[.20, .55, .54, .53, .52],
              voltage_saturation_fraction=[.15, .12, .10, .08, .06])
MISMATCH = [.01, .03, .06, .10, .15]
DEFAULT_GAINS = dict(zip(C.BOUNDS, [3.5365, 3.5102, 155.1704, 1256.637, .595705, 14.9717, 50.2655]))
# 保护带见证候选（固定顺序；'classical' 必须第一个）。速度环 (Kp, Ki) 乘数作用于公开经典解。
WITNESS = [('classical', 1.0, 1.0), ('spd1.4_0.6', 1.4, 0.6), ('spd1.2_0.5', 1.2, 0.5), ('spd1.4_0.4', 1.4, 0.4),
           ('spd1.2_0.8', 1.2, 0.8), ('spd1.2_1.2', 1.2, 1.2), ('spd1.0_0.5', 1.0, 0.5)]
LEGACY_GRADED = ('overshoot_percent', 'settling_time_s', 'steady_state_error_rpm', 'peak_sampled_current_vector_a',
                 'voltage_saturation_fraction')
REFERENCE_MODE = 'witness'   # 'classical'（总控 V3 原文）或 'witness'（推荐，理由见报告 §3.3）

PROMPT = ('为给定电机整定速度/电流 PI。仅提交 {"gains":{七字段的非空子集}}；遗漏字段使用 default_gains。'
          '禁止改变 d轴参考（固定0 A）和工况。所有性能阈值及物理包络必须同时满足。标称参数存在独立有界失配，需留鲁棒裕量。')


def classical_gains(nominal):
    m = nominal; wc = 900; wn = 150; kt = 6 * m['psi_f_wb']
    return dict(kp_d_v_per_a=m['ld_h'] * wc, kp_q_v_per_a=m['lq_h'] * wc, ki_current_v_per_a_s=m['rs_ohm'] * wc,
                current_tracking_per_s=wc, kp_speed_a_per_rad_s=2 * 2 * wn * m['inertia_kgm2'] / kt,
                ki_speed_a_per_rad=wn ** 2 * m['inertia_kgm2'] / kt, speed_tracking_per_s=wn)


def witness_candidates(nominal, mode=None):
    mode = REFERENCE_MODE if mode is None else mode
    base = classical_gains(nominal); out = []
    for name, kp, ki in (WITNESS[:1] if mode == 'classical' else WITNESS):
        g = dict(base); g['kp_speed_a_per_rad_s'] *= kp; g['ki_speed_a_per_rad'] *= ki
        g = {k: min(max(v, C.BOUNDS[k][0]), C.BOUNDS[k][1]) for k, v in g.items()}
        out.append((name, g))
    return out


def _draw(seed, d, attempt):
    r = C.rng('F-TUN', seed, d, 'public', attempt); h = C.rng('F-TUN', seed, d, 'hidden', attempt)
    nominal = {k: round(v * r.uniform(*((.95, 1.05) if k == 'psi_f_wb' else C.parameter_domain(seed))), 8) if k in C.FIELDS else v
               for k, v in C.NOMINAL.items()}
    mismatch = MISMATCH[d - 1]
    plant = {k: v * h.uniform(1 - mismatch, 1 + mismatch) for k, v in nominal.items() if k in C.FIELDS}
    target = r.uniform(650, 850) * (-1 if d == 5 else 1)
    s = dict(vdc_v=400 if d < 4 else 250, target_speed_rpm=target, ramp_s=.15,
             load_torque_nm=(0 if d == 1 else r.uniform(4, 8)) * (-1 if d == 5 else 1), load_time_s=.4, duration_s=.8,
             iq_reference_limit_a=18, deadtime_s=1e-6, max_step_s=2e-6)
    return nominal, plant, s, mismatch


def _angles(k=None):
    return C.angle_set(k) if k is not None else C.family_angles('F-TUN')


def public_fields(d, nominal, s, mismatch, k=None):
    limits = dict(overshoot_percent=LIMITS['overshoot_percent'][d - 1], settling_time_s=LIMITS['settling_time_s'][d - 1],
                  steady_state_error_fraction=.01, peak_sampled_current_vector_a=25,
                  voltage_saturation_fraction=LIMITS['voltage_saturation_fraction'][d - 1])
    p = C.base('F-TUN', d)
    p.update(prompt=PROMPT, nominal=nominal, scenario=s, limits=limits, gain_bounds=C.BOUNDS, default_gains=DEFAULT_GAINS,
             parameter_mismatch_fraction=mismatch,
             margin=dict(guard=dict(C.TUN_GUARD), scale_c=C.MARGIN_C, graded=list(LEGACY_GRADED),
                         formula='u_i=(阈值_i−实测_i)/guard_i（稳态误差取绝对值）；M=tanh(min_i u_i/scale_c)；非 ok/缺指标/非法输入 M=−1'),
             robust_acceptance=dict(level='L3', initial_mechanical_angles_rad=_angles(k), aggregation='mean_margin',
                                    rule='每个初始角各仿真一次；主口径：各角单角度裕量 u 的算术平均 ≥ 0 为稳健通过（任一角物理失效/基础设施失败/缺指标即不通过）；另报各角全部通过的次要口径'),
             success_criteria='全记录超调与1%带调节时间不超过 limits；末0.1s算术均值转速误差≤目标绝对值1%；全记录采样电流矢量峰值≤25 A，'
                              '电压指令饱和比例≤limits；status必须ok。零目标排除。最终验收在 robust_acceptance 列出的每个初始转子角下都须满足。')
    return p


def generate(seed: int, difficulty: int, *, mode=None, k=None, guard_units=None, use_cache=True):
    """mode=None/'window'：第 4 版默认分布；'legacy'/'legacy-classical'：旧分布（不缓存）。"""
    if mode in (None, 'window'):
        return generate_window(seed, difficulty, k=k, guard_units=guard_units, use_cache=use_cache and mode is None)
    if mode not in ('legacy', 'legacy-classical'):
        raise ValueError('mode 只能是 window / legacy / legacy-classical')
    return generate_legacy(seed, difficulty, mode='classical' if mode == 'legacy-classical' else 'witness', k=k,
                           guard_units=guard_units, use_cache=False)


def generate_legacy(seed: int, difficulty: int, *, mode=None, k=None, guard_units=None, use_cache=False):
    d = difficulty
    ref = C.reference('F-TUN', seed, d)
    custom = mode is not None or k is not None or guard_units is not None
    if use_cache and not custom:
        hit = _guard.cached(ref)
        if hit is not None:
            return hit
    guard_units = C.GUARD_UNITS if guard_units is None else guard_units
    tried = []; calls = 0
    for attempt in range(C.MAX_ATTEMPTS):
        nominal, plant, s, mismatch = _draw(seed, d, attempt)
        chk = evaluate(plant, s, {}, 'L0')
        if chk['status'] != 'ok' or not chk['metadata']['steady_state_feasible']:
            tried.append(dict(attempt=attempt, reason='L0_infeasible')); continue
        p = public_fields(d, nominal, s, mismatch, k)
        if not p['limits']['settling_time_s'] < s['duration_s']:
            raise AssertionError('settling_time_s 上限必须 < duration_s（V14 前提）')
        p['tuning_mode'] = 'legacy'
        hidden = dict(plant=plant, scenarios=[s], scoring=dict(kind='tuning_v6', limits=p['limits'], levels=list(C.HIDDEN_LEVELS)))
        task = C.pack(p, hidden, ref)
        found = None
        if guard_units == 'off':   # 仅供实验：跳过保护带（不缓存）
            hidden['generation'] = dict(attempts=attempt + 1, l3_calls=0, reference_mode='off')
            hidden['physics_notes'] = '实验用：未做保护带检查。'
            return C.canonical(task)
        for name, gains in witness_candidates(nominal, mode):
            ok, rec, c = _guard.reference_ok(task, {'gains': gains}, k, guard_units)
            calls += c
            if ok:
                found = dict(name=name, gains=gains, per_angle=rec); break
            tried.append(dict(attempt=attempt, candidate=name, reason='guard', last=rec[-1]))
        if found:
            hidden['reference'] = found
            hidden['generation'] = dict(attempts=attempt + 1, l3_calls=calls, reference_mode=mode or REFERENCE_MODE,
                                        guard_units=guard_units, k=len(_angles(k)))
            hidden['physics_notes'] = '保护带：参考解在 K 个初始角 L3 下全部通过且最紧裕量≥保护带；不证明其他提交稳健。'
            if use_cache and not custom:
                _guard.store(ref, task, dict(family='F-TUN', d=d, attempts=attempt + 1, l3_calls=calls))
            return C.canonical(task)
    raise RuntimeError(f'F-TUN 保护带重抽 {C.MAX_ATTEMPTS} 次仍无参考解（L3 调用 {calls}）')


# =====================================================================================================
# 第 4 版默认：mode='window'（规格 §8.2）
# =====================================================================================================
W_SLACK = [3.0, 2.0, 1.5, 1.2, 1.0]          # 阈值 = 见证在 K 个角上的最差值 + slack × guard（按档收紧）
W_MISMATCH = [.03, .05, .08, .12, .15]       # 隐藏失配 ±m（按档增大）
WN_GRID = (50, 75, 110, 160, 230, 330)       # 见证搜索：公开标称上的经典结构 (wn, ζ) 网格，电流环 wc = 900
ZETA_GRID = (0.6, 1.0, 1.6, 2.5)
W_WC = 900.0
LAM_O = (.002, .05)                          # 见证选择的权衡系数（隐藏）：s/pp
LAM_I = (.003, .1)                           # s/A
J_RANGE = (.5, 20.0); J_RANGE_OOD = (20.0, 28.0)      # 相对 bench J0 = 0.0104（电机 + 负载惯量；OOD 外推到 20–28 倍）
ACCEL_FRACTION = (.2, .8)                    # 草案 3：斜坡所需加速电流 / iq 限幅（草案 2 为 0.25–1.1，>~0.9 时见证必触限幅）
LOAD_FRACTION = .5                           # 负载转矩 ≤ LOAD_FRACTION·Kt·iq 限幅（草案 2 为 0.55）
RAMP_MAX = .35                               # 斜坡所需加速转矩 / (Kt·iq 限幅)；>1 时斜坡段电流饱和
# 草案 3：window 模式的增益上界放宽（速度环、速度/电流抗饱和增益），使见证设计严格位于框内（≤ INTERIOR·上界）。
# 草案 2 用 v5 的 BOUNDS（Kp≤40、Ki≤2000）时，高惯量题的见证被截到框角，所有高惯量题共享同一可行角 → 常数提交大面积通过。
W_BOUNDS = C.TUN_WINDOW_BOUNDS
INTERIOR = .5
PEAK_HEADROOM = .95                          # 见证每个角的采样电流峰值 ≤ 0.95·iq 限幅 − slack·guard → 公开峰值上限 ≤ 0.95·限幅（触限幅的激进设计必然超限）
WINDOW_GRADED = ('overshoot_percent', 'settling_time_s', 'peak_sampled_current_vector_a')
CHECK_LIMITS = dict(steady_state_error_fraction=.01, voltage_saturation_fraction=.15)
HARD_PEAK_A = 25.0
W_PROMPT = ('为给定电机整定速度/电流 PI。仅提交 {"gains":{七字段的非空子集}}；遗漏字段使用 default_gains。禁止改变 d轴参考（固定0 A）和工况。'
            '本题的超调、调节时间与采样电流峰值上限按该电机与工况的可达性能逐题设定，三者同时收紧：既要足够快地跟踪与抗扰，又不能过冲或过流。'
            '标称参数存在独立有界失配，需留鲁棒裕量。')


REFINE_STEPS = dict(wn=1.2, zeta=1.25, wc=1.5, st=1.5)        # 局部细化的乘法步长
REFINE_BOUNDS = dict(wn=(30.0, 400.0), zeta=(0.4, 4.0), wc=(300.0, 4500.0), st=(0.25, 4.0))
REFINE_PASSES = 2


def window_design(nominal, wn, zeta, wc=W_WC, st=1.0):
    """公开标称上的经典结构：电流环极点抵消（带宽 wc），速度环二阶配置 (wn, ζ)，speed_tracking = st·wn，Kt = 6ψf；裁剪到 gain_bounds。"""
    m = nominal; kt = 6 * m['psi_f_wb']; J = m['inertia_kgm2']
    g = dict(kp_d_v_per_a=m['ld_h'] * wc, kp_q_v_per_a=m['lq_h'] * wc, ki_current_v_per_a_s=m['rs_ohm'] * wc, current_tracking_per_s=wc,
             kp_speed_a_per_rad_s=2 * zeta * wn * J / kt, ki_speed_a_per_rad=wn ** 2 * J / kt, speed_tracking_per_s=float(st * wn))
    return {k: min(max(v, W_BOUNDS[k][0]), W_BOUNDS[k][1]) for k, v in g.items()}


def _interior(g):
    return all(v <= INTERIOR * W_BOUNDS[k][1] for k, v in g.items())


def _draw_window(seed, d, attempt):
    r = C.rng('F-TUN', seed, d, 'public', attempt); h = C.rng('F-TUN', seed, d, 'hidden', attempt)
    ood = seed >= 3_000_000_000
    lo, hi = (1.30, 1.40) if ood else (.9, 1.1)
    jlo, jhi = J_RANGE_OOD if ood else J_RANGE
    nominal = dict(rs_ohm=C.NOMINAL['rs_ohm'] * r.uniform(lo, hi), ld_h=C.NOMINAL['ld_h'] * r.uniform(lo, hi), lq_h=C.NOMINAL['lq_h'] * r.uniform(lo, hi),
                   psi_f_wb=C.NOMINAL['psi_f_wb'] * r.uniform(.85, 1.15),
                   inertia_kgm2=C.NOMINAL['inertia_kgm2'] * math.exp(r.uniform(math.log(jlo), math.log(jhi))))
    nominal = {k: round(v, 8) for k, v in nominal.items()}
    nominal.update(pole_pairs=C.NOMINAL['pole_pairs'], friction_nm_per_rad_s=C.NOMINAL['friction_nm_per_rad_s'])
    vdc = r.choice([250, 300, 400])
    ilim = r.uniform(10, 18); kt = 6 * nominal['psi_f_wb']
    acc = r.uniform(*ACCEL_FRACTION)
    nmax_v = 0.85 * (0.94 * vdc / math.sqrt(3)) / (4 * nominal['psi_f_wb']) * 30 / math.pi       # 反电势留 15% 余量
    nmax_a = RAMP_MAX * acc * kt * ilim / nominal['inertia_kgm2'] * 30 / math.pi                  # 斜坡不长于 RAMP_MAX
    nup = min(1500.0, nmax_v, nmax_a)
    target = r.uniform(min(300.0, .6 * nup), nup) * r.choice([1, 1, -1])
    load = r.uniform(0, LOAD_FRACTION * kt * ilim) * (1 if target > 0 else -1)
    ramp = min(RAMP_MAX, max(.03, nominal['inertia_kgm2'] * abs(target) * math.pi / 30 / (acc * kt * ilim)))
    s = dict(vdc_v=vdc, target_speed_rpm=target, ramp_s=round(ramp, 6), load_torque_nm=load, load_time_s=r.uniform(.35, .5),
             duration_s=.8, iq_reference_limit_a=ilim, deadtime_s=1e-6, max_step_s=2e-6)
    m = W_MISMATCH[d - 1]
    plant = {k: v * h.uniform(1 - m, 1 + m) for k, v in nominal.items() if k in C.FIELDS}
    lam = dict(o=math.exp(h.uniform(math.log(LAM_O[0]), math.log(LAM_O[1]))), i=math.exp(h.uniform(math.log(LAM_I[0]), math.log(LAM_I[1]))))
    return nominal, plant, s, m, lam


def _wfeas(m, s, slack):
    g = C.TUN_GUARD
    return (m is not None and m.get('settling_time_s') is not None and m.get('overshoot_percent') is not None
            and abs(m['steady_state_error_rpm']) <= CHECK_LIMITS['steady_state_error_fraction'] * abs(s['target_speed_rpm']) - slack * g['steady_state_error_rpm']
            and m['peak_sampled_current_vector_a'] <= min(HARD_PEAK_A, PEAK_HEADROOM * s['iq_reference_limit_a']) - slack * g['peak_sampled_current_vector_a']
            and m['voltage_saturation_fraction'] <= CHECK_LIMITS['voltage_saturation_fraction'] - slack * g['voltage_saturation_fraction'])


def json_key(x):
    return tuple(round(x[k], 9) for k in ('wn', 'zeta', 'wc', 'st'))


def _ceil(x, q):
    return math.ceil(x / q - 1e-9) * q


def public_fields_window(d, nominal, s, mismatch, limits, k=None):
    p = C.base('F-TUN', d)
    p.update(prompt=W_PROMPT, nominal=nominal, scenario=s, limits=limits, gain_bounds=W_BOUNDS, default_gains=DEFAULT_GAINS,
             parameter_mismatch_fraction=mismatch, tuning_mode='window',
             margin=dict(guard=dict(C.TUN_GUARD), scale_c=C.MARGIN_C, graded=list(WINDOW_GRADED),
                         formula='u_i=(阈值_i−实测_i)/guard_i（稳态误差取绝对值）；u=min(min_{graded} u_i, min_{其余且 u_i<0} u_i)；'
                                 'M=tanh(u/scale_c)；非 ok/缺指标/非法输入 M=−1'),
             robust_acceptance=dict(level='L3', initial_mechanical_angles_rad=_angles(k), aggregation='mean_margin',
                                    rule='每个初始角各仿真一次；主口径：各角单角度裕量 u 的算术平均 ≥ 0 为稳健通过（任一角物理失效/基础设施失败/缺指标即不通过）；另报各角全部通过的次要口径'),
             success_criteria='全记录超调、1%带调节时间、采样电流矢量峰值不超过 limits（逐题设定）；末0.1s算术均值转速误差≤目标绝对值1%；'
                              '电压指令饱和比例≤limits；status必须ok。最终验收在 robust_acceptance 列出的每个初始转子角下判定。')
    return p


def generate_window(seed: int, difficulty: int, *, k=None, guard_units=None, use_cache=True):
    d = difficulty
    ref = C.reference('F-TUN', seed, d)
    custom = k is not None or guard_units is not None
    if use_cache and not custom:
        hit = _guard.cached(ref)
        if hit is not None:
            return hit
    angles = _angles(k); slack = W_SLACK[d - 1]; calls = 0; log = []
    for attempt in range(C.MAX_ATTEMPTS):
        nominal, plant, s, mismatch, lam = _draw_window(seed, d, attempt)
        chk = evaluate(plant, s, {}, 'L0')
        if chk['status'] != 'ok' or not chk['metadata']['steady_state_feasible']:
            log.append('L0'); continue
        cands = []
        def run0(x):
            nonlocal calls
            g = window_design(nominal, x['wn'], x['zeta'], x['wc'], x['st'])
            if not _interior(g):                               # 草案 3：见证必须严格位于增益框内（不发起仿真）
                return None
            r = evaluate(plant, s, {'gains': {**DEFAULT_GAINS, **g}}, 'L3'); calls += int(bool(r.get('l3_call')))
            m = r['metrics'] if r['status'] == 'ok' else None
            if not _wfeas(m, s, slack):
                return None
            return (m['settling_time_s'] + lam['o'] * m['overshoot_percent'] + lam['i'] * m['peak_sampled_current_vector_a'], dict(x), g, m)
        for wn in WN_GRID:                                     # 第 1 步：粗网格（24 次）
            for z in ZETA_GRID:
                c = run0(dict(wn=float(wn), zeta=z, wc=W_WC, st=1.0))
                if c:
                    cands.append(c)
        cands.sort(key=lambda x: x[0])
        if cands:                                              # 第 1b 步：从最优点做坐标细化（每轮 8 个邻点，至多 2 轮）
            best = cands[0]; seen = {json_key(best[1])}
            for _ in range(REFINE_PASSES):
                improved = False
                for dim, f in REFINE_STEPS.items():
                    for mult in (f, 1 / f):
                        x = dict(best[1]); lo_, hi_ = REFINE_BOUNDS[dim]; x[dim] = min(max(x[dim] * mult, lo_), hi_)
                        if json_key(x) in seen:
                            continue
                        seen.add(json_key(x)); c = run0(x)
                        if c and c[0] < best[0]:
                            best, improved = c, True
                if not improved:
                    break
            cands = [best] + [c for c in cands if c is not best]
        for score, x, g, m0 in cands[:3]:
            ms = [m0]
            for th in angles[1:]:
                r = evaluate(plant, s, {'gains': {**DEFAULT_GAINS, **g}}, 'L3', theta0=th); calls += int(bool(r.get('l3_call')))
                ms.append(r['metrics'] if r['status'] == 'ok' else None)
            if not all(_wfeas(m, s, slack) for m in ms):
                log.append('angle'); continue
            G = C.TUN_GUARD
            limits = dict(overshoot_percent=round(_ceil(max(m['overshoot_percent'] for m in ms) + slack * G['overshoot_percent'], 1e-4), 4),
                          settling_time_s=round(_ceil(max(m['settling_time_s'] for m in ms) + slack * G['settling_time_s'], 1e-4), 4),
                          peak_sampled_current_vector_a=round(min(HARD_PEAK_A, _ceil(max(m['peak_sampled_current_vector_a'] for m in ms)
                                                                                   + slack * G['peak_sampled_current_vector_a'], 1e-3)), 3),
                          **CHECK_LIMITS)
            # V28：V14"调节未到达恒为负"的前提——调节上限严格小于记录时长
            # v6.1（V92）：不满足时放弃该候选（原为抛 AssertionError，使整批出题中止；AutoDL 正式出题时
            # F-TUN d=3 seed=107228615 触发）。放弃后按既有顺序试下一个候选/下一次重抽；已能出题的题目不受影响。
            if not limits['settling_time_s'] < s['duration_s']:     # 显式检查（python -O 下也生效）
                log.append('settle'); continue
            p = public_fields_window(d, nominal, s, mismatch, limits, k)
            hidden = dict(plant=plant, scenarios=[s], scoring=dict(kind='tuning_v6', limits=limits, levels=list(C.HIDDEN_LEVELS)))
            task = C.pack(p, hidden, ref)
            gu = C.GUARD_UNITS if guard_units is None else guard_units
            if gu == 'off':                       # 仅供实验/测试：跳过保护带复核（不缓存）
                ok, rec, c = True, [], 0
            else:
                ok, rec, c = _guard.reference_ok(task, {'gains': g}, k, gu)
            calls += c
            if not ok:
                log.append('guard'); continue
            hidden['reference'] = dict(name='window', gains=g, per_angle=rec, design=x)
            hidden['generation'] = dict(attempts=attempt + 1, l3_calls=calls, reference_mode='window', slack=slack, lam=lam,
                                        guard_units=gu, k=len(angles), n_feasible_designs=len(cands), log=log)
            hidden['physics_notes'] = ('阈值 = 见证（公开标称上的经典结构、隐藏权衡系数下网格最优）在 K 个初始角 L3 下的最差值 + slack×guard；'
                                       '见证每角 u ≥ slack。不证明其他提交稳健。')
            if use_cache and not custom:
                _guard.store(ref, task, dict(family='F-TUN', d=d, attempts=attempt + 1, l3_calls=calls))
            return C.canonical(task)
        log.append('no_witness')
    raise RuntimeError(f'F-TUN(window) 重抽 {C.MAX_ATTEMPTS} 次仍无见证（L3 调用 {calls}）')
