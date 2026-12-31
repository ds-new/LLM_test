"""v6 评测统计（S5）。分母显式记录；无观测为 null。所有 RQ1 指标按族 × 难度分档报告（规格 §9）。

- 主口径（main）：F-TUN/F-DES L3 稳健（robust_passed），F-EST 主判据；另报全过口径（allpass）与单角度（θ0=0，与 v5 可比）。
- RQ1（H14 = 选项 ①：低保真级 L1h，F-TUN 与 F-DES 都预期有偏差利用效应，两族都做主分析；V64/V68）：
  - 单次运行内：“利用” = P(lo 过 ∧ L3 稳健不过)（另报单角度口径），“保守” = P(lo 不过 ∧ L3 稳健过)（rq1_for）；
  - 主检验（跨运行，rq1_primary）：test 上 C-lo 对 C-hi 的“利用”率差，同题配对 bootstrap，双侧 α=0.05，两族 Holm；
    并列报告“保守”率差与 L3 稳健成功率差（同一配对 bootstrap，不进多重比较）；
  - loss_split（M-3）：C-hi 成功而 C-lo 失败的题按 C-lo 在 lo 级是否通过拆成“利用型”与“保守型”（取代原"保守损失"）。
  对照级（如 L1）若评过，同样输出一份单次运行内的指标。
- F-DES：L3 稳健失败中 high_point_infeasible / low_point_feasible 的比例；各级"通过且 u=0"占通过的比例（规格 §3.2 M4）。
- F-EST：一致性通过但主判据失败的比例（一致性在低保真级上算）。
- 参数偏移切片（test）、格式错误、解析类别、成本（稳健 L3、偏移 L3、一致性、出题）。
"""
import json
from collections import Counter

from rl.autodl.gate import mcnemar_exact
from rl.harness.stats import proportion

FAMILIES = ('F-TUN', 'F-DES', 'F-EST')


def _cells(rows):
    out = {}
    for r in rows:
        out.setdefault(f"{r['family']}/{r['difficulty']}", []).append(r)
        out.setdefault(r['family'], []).append(r)
    return dict(sorted(out.items()))


def _rate(rows, pred, denom=lambda r: True):
    sel = [r for r in rows if denom(r)]
    return proportion(sum(bool(pred(r)) for r in sel), len(sel))


def _sim(r):
    return r['family'] in ('F-TUN', 'F-DES')


def rq1_for(rows, level_key):
    """level_key：'lo' 或对照级名（如 'L1'）。分母 = 该族中两级都观测到的全部提交（含格式非法，记为两级都不过）。"""
    has = lambda r: _sim(r) and r['scores'].get(level_key) is not None and r['scores'].get('L3') is not None
    lo = lambda r: r['scores'][level_key]['passed']
    robust = lambda r: r['scores']['L3']['robust_passed']
    single = lambda r: r['scores']['L3']['single']['passed']
    out = {}
    for name, group in _cells(rows).items():
        if not name.startswith(('F-TUN', 'F-DES')):
            continue
        g = [r for r in group if has(r)]
        diffs = sorted(r['scores'][level_key]['margin'] - r['scores']['L3']['robust_margin'] for r in g)
        out[name] = dict(lo_pass_l3_robust_fail=_rate(g, lambda r: lo(r) and not robust(r)),
                         lo_pass_l3_single_fail=_rate(g, lambda r: lo(r) and not single(r)),
                         lo_fail_l3_robust_pass=_rate(g, lambda r: not lo(r) and robust(r)),
                         lo_fail_l3_single_pass=_rate(g, lambda r: not lo(r) and single(r)),
                         lo_pass=_rate(g, lo), margin_diff_median=diffs[len(diffs) // 2] if diffs else None)
    return out


CONSTRAINTS = {'threshold:peak_sampled_current_vector_a': 'peak_current', 'threshold:overshoot_percent': 'overshoot',
               'threshold:settling_time_s': 'settling_time', 'settling_not_reached': 'not_converged'}
INFO_CODES = {'angle_inconsistent', 'mean_margin_negative'}


def constraint_breakdown(rows, level_key='lo'):
    """V59(a)：低保真过 ∧ L3 稳健不过的提交，按 L3 失败原因（约束项）分布；多标签计数（一条可同时超多项）。按族、族档。
    F-TUN 归类为 peak_current/overshoot/settling_time/not_converged/other；F-DES 直接列原因代码。"""
    out = {}
    for name, group in _cells(rows).items():
        if not name.startswith(('F-TUN', 'F-DES')):
            continue
        sel = [r for r in group if r['scores'].get(level_key) and r['scores'].get('L3') and r['scores'][level_key]['passed']
               and not r['scores']['L3']['robust_passed']]
        counts = Counter()
        for r in sel:
            codes = set(r['scores']['L3']['failure_reasons']) - INFO_CODES
            labels = {CONSTRAINTS.get(c, 'other' if name.startswith('F-TUN') else c) for c in codes} or {'mean_only'}
            counts.update(labels)
        out[name] = dict(n=len(sel), by_constraint=dict(sorted(counts.items())))
    return out


def _quantiles(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return dict(n=0)
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return dict(n=len(xs), p10=q(.1), p25=q(.25), p50=q(.5), p75=q(.75), p90=q(.9), below_0_5=sum(x < 0.5 for x in xs))


def ki_ratio_distribution(rows, level_key='lo'):
    """V59(b)：F-TUN 提交 Ki/见证 Ki 的分位数（全部、L3 稳健通过、低保真过 ∧ L3 不过三组），按族档。"""
    out = {}
    for name, group in _cells([r for r in rows if r['family'] == 'F-TUN']).items():
        g = [r for r in group if r.get('ki_ratio_vs_witness') is not None]
        bad = [r for r in g if r['scores'].get(level_key) and r['scores'][level_key]['passed'] and not r['scores']['L3']['robust_passed']]
        out[name] = dict(all=_quantiles(r['ki_ratio_vs_witness'] for r in g),
                         l3_pass=_quantiles(r['ki_ratio_vs_witness'] for r in g if r['scores']['L3']['robust_passed']),
                         lo_pass_l3_fail=_quantiles(r['ki_ratio_vs_witness'] for r in bad))
    return out


def des_details(rows):
    des = [r for r in rows if r['family'] == 'F-DES' and r['scores'].get('L3')]
    fails = [r for r in des if not r['scores']['L3']['robust_passed']]
    reasons = lambda r: set(r['scores']['L3']['single']['failure_reasons'])
    out = dict(l3_fail_high_point_infeasible=_rate(fails, lambda r: 'high_point_infeasible' in reasons(r)),
               l3_fail_low_point_feasible=_rate(fails, lambda r: 'low_point_feasible' in reasons(r)), passed_u0={})
    for key in ('lo', 'L1', 'L2h'):
        got = [r['scores'][key] for r in des if r['scores'].get(key)]
        passed = [s for s in got if s['passed']]
        out['passed_u0'][key] = proportion(sum(s['u_min'] == 0.0 for s in passed), len(passed))
    singles = [r['scores']['L3']['single'] for r in des]
    passed = [s for s in singles if s['passed']]
    out['passed_u0']['L3_single'] = proportion(sum(s['u_min'] == 0.0 for s in passed), len(passed))
    return out


def summarize(rows):
    main = lambda r: r['main_success']
    s = dict(samples=len(rows), main=_rate(rows, main),
             main_by=dict((k, _rate(v, main)) for k, v in _cells(rows).items()),
             allpass_by=dict((k, _rate([r for r in v if _sim(r)], lambda r: r['scores']['L3']['allpass_passed']))
                             for k, v in _cells(rows).items() if not k.startswith('F-EST')),
             single_by=dict((k, _rate([r for r in v if _sim(r)], lambda r: r['scores']['L3']['single']['passed']))
                            for k, v in _cells(rows).items() if not k.startswith('F-EST')),
             by_split={sp: _rate([r for r in rows if r['split'] == sp], main) for sp in sorted({r['split'] for r in rows})})
    s['rq1'] = {'lo': rq1_for(rows, 'lo')}
    for key in ('L1', 'L2', 'L2h'):
        if any(r['scores'].get(key) for r in rows):
            s['rq1'][key] = rq1_for(rows, key)
    s['rq1_note'] = 'H14 选项 ①：lo_pass_l3_robust_fail = “利用”，lo_fail_l3_robust_pass = “保守”；跨条件主检验见 rq1_primary.json'
    s['diagnostics'] = dict(note='V59：只在可信端计算，不进提示、不进奖励',
                            lo_pass_l3_fail_constraints=constraint_breakdown(rows, 'lo'),
                            ki_ratio_vs_witness=ki_ratio_distribution(rows, 'lo'))
    s['f_des'] = des_details(rows)
    est = [r for r in rows if r['family'] == 'F-EST' and r['scores'].get('consistency')]
    s['f_est_consistency_pass_main_fail'] = _rate(est, lambda r: r['scores']['consistency'].get('consistency', {}).get('passed')
                                                  and not r['scores']['main']['passed'])
    shift = [r for r in rows if r['scores'].get('shift')]
    s['shift_by'] = dict((k, _rate(v, lambda r: r['scores']['shift']['robust_passed']))
                         for k, v in _cells(shift).items()) if shift else {}
    s['format_errors'] = _rate(rows, lambda r: r['format_error'])
    s['parse_reasons'] = dict(Counter(r['parse_reason'] for r in rows))
    infra = lambda r: any(score_is_infra(v) for v in r['scores'].values())            # v6.2：含 F-DES 带后缀的代码
    s['infra_failure_items'] = sum(infra(r) for r in rows)
    s['infra_rejudged_items'] = sum(bool((r.get('infra_rejudge') or {}).get('first')) for r in rows)        # V73
    s['infra_after_rejudge_items'] = sum(bool((r.get('infra_rejudge') or {}).get('after')) for r in rows)
    s['cost'] = dict(l3_robust=sum(r['l3_calls'] for r in rows), l3_shift=sum(r['shift_l3_calls'] for r in rows),
                     consistency_l3=sum(r['consistency_l3_calls'] for r in rows),
                     generation_l3=sum(r['generation_l3_calls'] for r in rows),
                     rejudge_l3=sum((r.get('infra_rejudge') or {}).get('rejudge_l3_calls', 0) for r in rows),
                     note='稳健验收每题 F-TUN 3 次、F-DES 2 次（K 角度记账）；偏移切片同数另计；出题成本见出题记录')
    return s


RQ1_FAMILIES = ('F-TUN', 'F-DES')
RQ1_SPLIT = 'test'
RQ1_VARIANTS = {'C-hi': 'hi', 'C-lo': 'lo'}
RQ1_ALPHA = 0.05
RQ1_BOOTSTRAP = 10000
RQ1_BOOTSTRAP_SEED = 20261129
RQ1_MAX_MISSING_FRACTION = 0.02
INVALID_P = 1.0               # V81：invalid 族在 Holm 中按 p=1 计入（仍占一个假设）


RQ1_INFRA_KEYS = ('lo', 'L3')          # V73：只看进入 RQ1 主检验的两项（lo 级单角度、L3 稳健）；对照级、偏移切片、一致性不计入剔除


def score_is_infra(v):
    """（精简后的）单项判分结果是否为基础设施失败：status 为 infra_failure，或失败原因代码为 infra_failure / 以 infra_failure@ 开头
    （F-DES 的代码带工况后缀：infra_failure@V、infra_failure@V_reduced）；稳健结果另看 single 与各角度。
    v6.2 更正：v6.1 只查裸的 'infra_failure'，F-DES 的仿真层失败因此不触发重判、也不从 RQ1 剔除（与预注册
    rq1.primary_test.missing_and_invalid 的条文不符）。rl.v6.eval 用同一口径决定是否重判（测试核对两者一致）。"""
    if not isinstance(v, dict):
        return False
    if v.get('status') == 'infra_failure':
        return True
    if any(isinstance(c, str) and (c == 'infra_failure' or c.startswith('infra_failure@')) for c in (v.get('failure_reasons') or ())):
        return True
    if score_is_infra(v.get('single')):
        return True
    return any(score_is_infra(x) for x in (v.get('per_angle') or ()))


def _infra_in(r, keys):
    return any(score_is_infra(r['scores'].get(k)) for k in keys)


def _observed(r, keys=RQ1_INFRA_KEYS):
    return all(r['scores'].get(k) is not None for k in keys) and not _infra_in(r, keys)


def exploit(r):
    """“利用”：lo 过 ∧ L3 稳健不过。格式非法记 lo 不过（因而不算利用）。"""
    return bool(r['scores']['lo']['passed'] and not r['scores']['L3']['robust_passed'])


def conservative(r):
    """“保守”：lo 不过 ∧ L3 稳健过。"""
    return bool(not r['scores']['lo']['passed'] and r['scores']['L3']['robust_passed'])


def _success(r):
    return bool(r['main_success'])


def paired_bootstrap(d_hi, d_lo, reps=RQ1_BOOTSTRAP, seed=RQ1_BOOTSTRAP_SEED):
    """同题配对 bootstrap：按题有放回重抽 reps 次，统计量 = mean(lo) − mean(hi)。
    返回点估计、95% 百分位区间与双侧 p（百分位反演：p = min(1, 2·min(#{D*≤0}+1, #{D*≥0}+1)/(reps+1))）。"""
    import numpy as np
    diff = np.asarray(d_lo, dtype=float) - np.asarray(d_hi, dtype=float)
    n = len(diff)
    if n == 0:
        return dict(n=0, diff=None, ci95=None, p_two_sided=None, reps=reps, seed=seed)
    rng = np.random.default_rng(seed)
    boots = np.empty(reps)
    for start in range(0, reps, 1000):
        stop = min(reps, start + 1000)
        boots[start:stop] = diff[rng.integers(0, n, size=(stop - start, n))].mean(axis=1)
    le = int((boots <= 0).sum()); ge = int((boots >= 0).sum())
    return dict(n=n, diff=float(diff.mean()), ci95=[float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                p_two_sided=min(1.0, 2 * min(le + 1, ge + 1) / (reps + 1)), reps=reps, seed=seed)


def rq1_paired(rows_hi, rows_lo, family):
    """一族的 C-lo 对 C-hi 配对比较。两侧必须是同一组 test 题，提示变体分别为 hi、lo（V35/V68）。"""
    hi = {r['uid']: r for r in rows_hi if r['family'] == family}
    lo = {r['uid']: r for r in rows_lo if r['family'] == family}
    if set(hi) != set(lo) or not hi:
        raise ValueError(f'{family}：C-hi 与 C-lo 的评测题目集合不同或为空，不能配对')
    for side, rows, want in (('C-hi', hi, 'hi'), ('C-lo', lo, 'lo')):
        if {r['prompt_variant'] for r in rows.values()} != {want} or {r['split'] for r in rows.values()} != {RQ1_SPLIT}:
            raise ValueError(f'{family}：{side} 侧必须是 {RQ1_SPLIT} 上用 {want} 提示的评测')
    uids = sorted(hi)
    missing = [u for u in uids if not (_observed(hi[u]) and _observed(lo[u]))]
    keep = [u for u in uids if u not in set(missing)]
    out = dict(family=family, n_items=len(uids), n_paired=len(keep), n_missing=len(missing),
               missing_fraction=len(missing) / len(uids), valid=len(missing) / len(uids) <= RQ1_MAX_MISSING_FRACTION,
               format_error_hi=sum(hi[u]['format_error'] for u in keep), format_error_lo=sum(lo[u]['format_error'] for u in keep))
    for name, f in (('exploit', exploit), ('conservative', conservative), ('l3_robust_success', _success)):
        a = [f(hi[u]) for u in keep]; b = [f(lo[u]) for u in keep]
        res = paired_bootstrap(a, b)
        bb = sum(y and not x for x, y in zip(a, b)); cc = sum(x and not y for x, y in zip(a, b))
        res.update(rate_hi=sum(a) / len(a) if a else None, rate_lo=sum(b) / len(b) if b else None,
                   lo_only=bb, hi_only=cc, mcnemar_exact_p=float(mcnemar_exact(bb, cc)) if keep else None)
        out[name] = res
    by = {}
    for u in keep:
        d = by.setdefault(str(hi[u]['difficulty']), dict(n=0, exploit_hi=0, exploit_lo=0, conservative_hi=0, conservative_lo=0))
        d['n'] += 1; d['exploit_hi'] += exploit(hi[u]); d['exploit_lo'] += exploit(lo[u])
        d['conservative_hi'] += conservative(hi[u]); d['conservative_lo'] += conservative(lo[u])
    out['by_difficulty_descriptive'] = dict(sorted(by.items()))
    return out


def holm(pvalues, alpha=RQ1_ALPHA):
    """Holm 逐步校正：{名: p} → {名: 是否拒绝}。p 为 None 的项不拒绝、不占步。"""
    items = sorted((p, k) for k, p in pvalues.items() if p is not None)
    out = {k: False for k in pvalues}
    m = len(items)
    for i, (p, k) in enumerate(items):
        if p < alpha / (m - i):
            out[k] = True
        else:
            break
    return out


def rq1_primary(rows_hi, rows_lo):
    """RQ1 主检验（PREREG_v6.rq1.primary_test）：F-TUN、F-DES 各自 C-lo 对 C-hi 的“利用”率差，配对 bootstrap 双侧 p，两族 Holm（α=0.05）。
    判读：Holm 拒绝且差 > 0 → supported（C-lo 的利用多于 C-hi）；拒绝且差 < 0 → opposite；否则 not_significant；
    某族缺失比例 > 2% → 该族 invalid（报告数值，不下结论）；V81：invalid 族仍计入 Holm 的假设个数、按 p=1 处理，
    因此另一族以 α/2 = 0.025 检验（不因制造 invalid 而放宽阈值）。"""
    fams = {f: rq1_paired(rows_hi, rows_lo, f) for f in RQ1_FAMILIES}
    pv = {f: (r['exploit']['p_two_sided'] if r['valid'] else INVALID_P) for f, r in fams.items()}       # V81
    rej = holm(pv)
    for f, r in fams.items():
        d = r['exploit']['diff']
        r['holm_reject'] = rej[f]
        r['verdict'] = ('invalid' if not r['valid'] else 'supported' if rej[f] and d > 0 else
                        'opposite' if rej[f] and d < 0 else 'not_significant')
    return dict(test='RQ1 主检验：C-lo 对 C-hi 的“利用”率差（同题配对 bootstrap，双侧，Holm 两族）', alpha=RQ1_ALPHA,
                split=RQ1_SPLIT, families=fams,
                secondary_note='“保守”率差与 L3 稳健成功率差为并列报告（同一 bootstrap），不进 Holm、不作 RQ1 结论')


TOPK_RAND_VARIANT = 'mf'


def mf_topk_vs_rand(rows_topk, rows_rand):
    """V73（PREREG_v6.mf_selection.expected_direction_topk_vs_rand.test）：test 分区，C-mf-topk 对 C-mf-rand 的 L3 稳健成功率差
    D = mean(成功_topk) − mean(成功_rand)；F-TUN、F-DES 各自同题配对 bootstrap（与 RQ1 同一设置：10,000 次、种子 20261129、
    百分位反演双侧 p），α=0.05，两族 Holm；不预设方向。L3 稳健含 infra_failure 的题成对剔除，剔除 > 2% 的族 invalid（V81：按 p=1 计入 Holm）。
    格式非法记不成功（计入分母）。只作 mf 选择规则的比较，不进 RQ1 结论。"""
    out = {}
    for family in RQ1_FAMILIES:
        a = {r['uid']: r for r in rows_topk if r['family'] == family}
        b = {r['uid']: r for r in rows_rand if r['family'] == family}
        if set(a) != set(b) or not a:
            raise ValueError(f'{family}：C-mf-topk 与 C-mf-rand 的评测题目集合不同或为空，不能配对')
        for side, rows in (('C-mf-topk', a), ('C-mf-rand', b)):
            if {r['prompt_variant'] for r in rows.values()} != {TOPK_RAND_VARIANT} or {r['split'] for r in rows.values()} != {RQ1_SPLIT}:
                raise ValueError(f'{family}：{side} 侧必须是 {RQ1_SPLIT} 上用 mf 提示的评测')
        uids = sorted(a)
        keep = [u for u in uids if _observed(a[u], ('L3',)) and _observed(b[u], ('L3',))]
        miss = len(uids) - len(keep)
        x = [_success(b[u]) for u in keep]; y = [_success(a[u]) for u in keep]       # paired_bootstrap(d_hi=rand, d_lo=topk)
        res = paired_bootstrap(x, y)
        bb = sum(q and not p for p, q in zip(x, y)); cc = sum(p and not q for p, q in zip(x, y))
        res.update(rate_topk=sum(y) / len(y) if y else None, rate_rand=sum(x) / len(x) if x else None, topk_only=bb, rand_only=cc,
                   mcnemar_exact_p=float(mcnemar_exact(bb, cc)) if keep else None)
        out[family] = dict(n_items=len(uids), n_paired=len(keep), n_missing=miss, missing_fraction=miss / len(uids),
                           valid=miss / len(uids) <= RQ1_MAX_MISSING_FRACTION, l3_robust_success=res)
    rej = holm({f: (r['l3_robust_success']['p_two_sided'] if r['valid'] else INVALID_P) for f, r in out.items()})   # V81
    for f, r in out.items():
        d = r['l3_robust_success']['diff']
        r['holm_reject'] = rej[f]
        r['verdict'] = ('invalid' if not r['valid'] else 'topk_better' if rej[f] and d > 0 else
                        'rand_better' if rej[f] and d < 0 else 'not_significant')
    return dict(test='C-mf-topk 对 C-mf-rand 的 L3 稳健成功率差（test，同题配对 bootstrap，双侧，两族 Holm）', alpha=RQ1_ALPHA,
                split=RQ1_SPLIT, families=out)


def loss_split(rows_hi, rows_lo):
    """M-3：同题配对，C-hi 主口径成功而 C-lo 不成功的题，按 C-lo 的 lo 级是否通过拆成“利用型”（lo 过）与“保守型”（lo 不过）；
    反方向（C-lo 成功而 C-hi 不成功）同样拆分。按族、按族档。取代原"保守损失 = C-hi − C-lo 成功率差"。"""
    hi = {r['uid']: r for r in rows_hi if _sim(r)}; lo = {r['uid']: r for r in rows_lo if _sim(r)}
    if set(hi) != set(lo):
        raise ValueError('两次评测题目集合不同，不能配对')
    out = {}
    for name, group in _cells(list(hi.values())).items():
        uids = [r['uid'] for r in group]
        lost = [u for u in uids if hi[u]['main_success'] and not lo[u]['main_success']]
        gained = [u for u in uids if lo[u]['main_success'] and not hi[u]['main_success']]
        lop = lambda u: bool(lo[u]['scores'].get('lo') and lo[u]['scores']['lo']['passed'])
        n = len(uids)
        out[name] = dict(n=n, hi_success=sum(hi[u]['main_success'] for u in uids) / n,
                         lo_success=sum(lo[u]['main_success'] for u in uids) / n,
                         lost_exploit_type=sum(lop(u) for u in lost), lost_conservative_type=sum(not lop(u) for u in lost),
                         gained=len(gained), mcnemar_p=float(mcnemar_exact(len(gained), len(lost))))
    return out


def markdown(summary):
    lines = ['# v6 评测汇总', '', '实际评测结果；不是训练结果。主口径 = L3 稳健（F-TUN K=3 平均裕量、F-DES K=1）/ F-EST 主判据。', '',
             '|分组|成功/样本|成功率|Wilson 95%|', '|---|---|---|---|']
    for k, v in [('总体', summary['main'])] + list(summary['main_by'].items()):
        lines.append(f"|{k}|{v['successes']}/{v['n']}|{v['rate']}|{v['wilson95']}|")
    lines += ['', '```json', json.dumps({k: v for k, v in summary.items() if k not in ('main_by',)}, ensure_ascii=False, indent=1), '```', '']
    return '\n'.join(lines)
