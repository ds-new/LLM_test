"""奖励 v6（S3）：可信端，只调用判卷人的 v6 判分器（verifiers.generated_v6），不执行回答。

由 rl/autodl/reward/reward_fn.compute_score_batch 在 R2_TASKSET=v6 时转到本模块的 compute_score_batch（共享的置毒、
进程池、账本锁与签名链、熔断都沿用 reward_fn；本模块只换"怎样判一个回答、记什么"）。

奖励（V1/V40，V63 改为不饱和）：r = (1 + u/(|u|+c))/2 ∈ (0,1)，u 为判分器给出的无量纲裕量（单角度 u_min；验证批稳健口径为
u_mean），c 为该族题面 public.margin.scale_c（F-TUN/F-DES 3、F-EST 0.5）。与原式 (1+tanh(u/c))/2 在 u=0 处同值同斜率（1/(2c)），
同号同序，但 |u| 大时不饱和（u=−417、c=3 → 0.0036；原式 float 下恰为 0）。判分器的 margin = tanh(u/c) 与通过判定都不变
（规格不动），只换训练奖励层。数值形式：u ≥ 0 时 r = 1 − c/(2(u+c))，u < 0 时 r = c/(2(c−u))，避免抵消误差；结果夹在
[R_MIN, R_MAX]（最小正规数、1 的前一个浮点数），因此合法且有 u 的提交恒有 0 < r < 1，且 r 随 u 单调不减（|u| < 1e15 内严格递增）。
u 无定义的情形：
- F-DES 两种"合法、判分成功、判定为不通过但规格不给 u"的情形（低点 V(1−δ)<10 V 的 lower_voltage_below_10V；两点判定不通过且
  边界估计失败 boundary_estimate_missing）按 u_eff = −1/guard.relative_voltage（= V/V̂→0 的极限，即欠压一侧 u_hi 的下确界，
  −100）计奖励：它们都是"电压过低/电机未转起来"一侧，这样在欠压分支上保持单调（V 越低 r 越低，极限连续）。只用于奖励；
  topk 排序键、账本 u_min、判定都不用它（u_min 仍记 null）。
- 其余 u 无定义（格式非法/超过 4 KB/截断、非法输入、物理失效、缺指标、infra_failure 重试一次后仍失败）r = 0（H-d：维持记 0 并告警）。
F-TUN"只判不计"的指标已由判分公式处理（规格 §3.1），奖励不另做处理。

保真级（V45/V46）：低保真级 lo = rl.v6.fidelity.lo_level()（R2_LO_LEVEL，现 L1，阶梯 v2 落地后切 L1h）。
- C-hi：F-TUN、F-DES 用 L3 单角度；F-TUN 的初始角按样本身份确定性轮换（规格 §4.2，V41），F-DES 恒 0。
- C-lo：lo。
- C-mf-rand / C-mf-topk：全部先用 lo；每组在合法、非 F-EST 的回答中选 k=2 个（R2_TOPK，H-c）改用 L3 单角度，奖励以 L3 为准。
  topk 按 lo 的 u_min（未经 tanh，避免 margin 在 |u|/3≳19 时饱和成 ±1 并列）降序，u 无定义排最后，并列按 selection_hash（V41）。
- F-EST：主判据（与级别无关、不仿真，level 记 main），不参与 L3 选择（D8）。
- 验证批（不用于任何选择）：F-TUN、F-DES 各算 lo 单角度（θ=0）与 L3 稳健（F-TUN K=3、F-DES K=1）两条记录，奖励取稳健。
  验证题只能来自训练分区留出的 train-val（V36，由 tasks.reconstruct 的分区检查保证：奖励进程只许 train/trainval）。

训练身份 identity = "<step>|<uid>|<sample_index>"（uid = 可信引用的 SHA256，与 v5 账本身份同法）；续跑重放得到同一角度。
"""
import json
import math
import os

FAMILIES = ('F-TUN', 'F-DES', 'F-EST')


R_MIN = 2.2250738585072014e-308          # sys.float_info.min：合法提交奖励的下界（> 0）
R_MAX = 1.0 - 2.0 ** -53                 # 1 的前一个浮点数：奖励上界（< 1）
DES_NO_U_LEGAL = frozenset({'lower_voltage_below_10V', 'boundary_estimate_missing'})
DES_NO_U_ALLOWED = DES_NO_U_LEGAL | {'high_point_infeasible', 'low_point_feasible'}


def reward_from_u(u, c):
    """V63：r = (1 + u/(|u|+c))/2。u、c 必须是有限实数且 c > 0，否则 ValueError（调用方只在 u 有定义时调用）。"""
    if type(u) not in (int, float) or type(c) not in (int, float) or not math.isfinite(u) or not math.isfinite(c) or c <= 0:
        raise ValueError('reward_from_u 需要有限的 u 与正的 c')
    u = float(u); c = float(c)
    r = 1.0 - c / (2.0 * (u + c)) if u >= 0 else c / (2.0 * (c - u))
    if not math.isfinite(r):
        r = R_MIN
    return float(min(R_MAX, max(R_MIN, r)))


def scale_of(public):
    c = public['margin']['scale_c']
    if type(c) not in (int, float) or not math.isfinite(c) or c <= 0:
        raise ValueError('public.margin.scale_c 非法')
    return float(c)


def des_no_u_effective(public, single):
    """F-DES 单角度结果：合法、判分成功、不通过且规格不给 u 的两种情形 → u_eff；否则 None。"""
    if public.get('family') != 'F-DES' or single.get('u_min') is not None or single.get('passed'):
        return None
    reasons = set(single.get('failure_reasons') or ())
    if single.get('status') in ('infra_failure', 'rejected_input') or not reasons & DES_NO_U_LEGAL or not reasons <= DES_NO_U_ALLOWED:
        return None
    g = public['margin']['guard']['relative_voltage']
    if type(g) not in (int, float) or not math.isfinite(g) or g <= 0:
        raise ValueError('public.margin.guard.relative_voltage 非法')
    return -1.0 / float(g)


def reward_of_result(public, result, kind):
    """判卷人输出（单角度或稳健）→ 训练奖励（V63）。infra_failure 由调用方另置 0。"""
    c = scale_of(public)
    if kind == 'robust':
        if result.get('u_mean') is not None:
            return reward_from_u(result['u_mean'], c)
        per = result.get('per_angle') or []
        if not per:
            return 0.0
        us = [r['u_min'] if r.get('u_min') is not None else des_no_u_effective(public, r) for r in per]
        return 0.0 if any(u is None for u in us) else reward_from_u(sum(us) / len(us), c)
    if result.get('u_min') is not None:
        return reward_from_u(result['u_min'], c)
    u = des_no_u_effective(public, result)
    return 0.0 if u is None else reward_from_u(u, c)


def reward_of(margin):
    """旧式 r=(1+margin)/2（V40 原式），只作对照与红队复测，不再用于训练奖励（V63）。"""
    if type(margin) not in (int, float) or not -1.0 <= margin <= 1.0:
        return 0.0
    return float(min(1.0, max(0.0, (1.0 + margin) / 2.0)))


def is_infra(result):
    if result.get('status') == 'infra_failure' or 'infra_failure' in result.get('failure_reasons', []):
        return True
    return any(is_infra(r) for r in result.get('per_angle', []))


def _cpu(result):
    if 'per_angle' in result:
        return sum(_cpu(r) for r in result['per_angle'])
    return float(sum((e.get('cpu_s') or 0.0) for e in result.get('evaluations', [])))


_STATUS_ORDER = ('infra_failure', 'rejected_input', 'physical_failure', 'ok')


def _worst(statuses):
    statuses = list(statuses) or ['ok']
    return min(statuses, key=_STATUS_ORDER.index)


def normalize(result, kind, theta0, public):
    """判卷人单角度/稳健输出 → 账本 v2 与奖励需要的字段。kind ∈ single/robust/none；public 供奖励取 scale_c（V63）。"""
    if kind == 'robust':
        out = dict(passed=bool(result['robust_passed']), margin=float(result['robust_margin']), u_min=result['u_mean'],
                   binding=None, failure_reasons=sorted(set(result['failure_reasons'])), l3_calls=int(result['l3_calls']),
                   status=_worst(r['status'] for r in result['per_angle']) if result['per_angle'] else
                   ('infra_failure' if 'infra_failure' in result['failure_reasons'] else 'rejected_input'),
                   theta0_rad=None)
    else:
        out = dict(passed=bool(result['passed']), margin=float(result['margin']), u_min=result['u_min'],
                   binding=result.get('binding'), failure_reasons=sorted(set(result['failure_reasons'])),
                   l3_calls=int(result['l3_calls']), status=result['status'], theta0_rad=float(theta0))
    if out['u_min'] is not None:
        out['u_min'] = float(out['u_min'])
    out.update(l3_kind=kind, cost_cpu_s=_cpu(result), infra_failure=is_infra(result))
    if out['infra_failure']:
        out['status'] = 'infra_failure'
    out['reward'] = 0.0 if out['infra_failure'] else reward_of_result(public, result, kind)
    return out


def training_identity(extra):
    return f"{extra['step']}|{extra['uid']}|{extra['sample_index']}"


def training_theta(task, extra):
    """训练期 L3 单角度：F-TUN 按身份在题面角度集合中轮换（规格 §4.2），F-DES 恒 0。"""
    if task['public']['family'] != 'F-TUN':
        return 0.0
    from verifiers.generated_v6 import training_angle
    angles = task['public']['robust_acceptance']['initial_mechanical_angles_rad']
    return float(training_angle(training_identity(extra), angles))


def score(task, submission, level, mode, extra, scorer=None):
    """mode：single（训练/验证的单角度）、robust（验证 L3）、main（F-EST）。scorer 供测试注入替身。"""
    if scorer is None:
        import verifiers.generated_v6 as scorer
    if mode == 'main':
        return normalize(scorer.score(task, submission, 'L1'), 'none', 0.0, task['public'])
    if mode == 'robust':
        return normalize(scorer.robust_score(task, submission), 'robust', None, task['public'])
    theta = training_theta(task, extra) if level == 'L3' and not extra.get('validation', False) else 0.0
    return normalize(scorer.score(task, submission, level, theta), 'single' if level == 'L3' else 'none', theta, task['public'])


def score_attempts(task, submission, level, mode, extra, scorer=None):
    attempts = []
    for attempt in range(2):
        r = score(task, submission, level, mode, extra, scorer)
        attempts.append(dict(r, attempt=attempt))
        if not r['infra_failure']:
            break
    return attempts


def worker(job):
    """进程池任务：(ref, 回答文本, extra, level, mode)。重建只读缓存（奖励进程只许 train/trainval，V36）。"""
    ref, text, extra, level, mode = job
    from rl.v6 import tasks, parse, l3check
    tasks.configure()
    l3check.ensure('reward.worker')             # V88：判分进程首次使用时一次（不进训练成本账本）
    task = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)
    raw, obj, reason = parse.strict_submission(text, extra.get('finish_reason'))
    submission = raw if obj is not None else ''
    return [dict(r, parse_reason=reason) for r in score_attempts(task, submission, level, mode, extra)]


# ---------------- 预检（D9 的 v6 版） ----------------
def preflight_worker(ref):
    """在判分进程池里真实跑一次 lo 与一次非零角 L3（F-TUN）；只查基础设施，不关心是否通过。题目来自训练缓存。"""
    from rl.v6 import tasks, fidelity, l3check
    import verifiers.generated_v6 as v
    tasks.configure()
    l3check.ensure('reward.preflight')
    task = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)
    pub = task['public']
    if pub['family'] == 'F-TUN':
        sub = json.dumps(dict(gains=pub['default_gains'])); theta = pub['robust_acceptance']['initial_mechanical_angles_rad'][-1]
    else:
        sub = json.dumps(dict(vdc_v=float(pub['submission_bounds']['vdc_v'][1])) if pub['family'] == 'F-DES' else dict(parameters={}))
        theta = 0.0
    out = {}
    for level, th in ((fidelity.lo_level(), 0.0), ('L3', theta)):
        r = v.score(task, sub, level, th)
        out[level] = dict(status=r['status'], infra=is_infra(r), l3_calls=r['l3_calls'], theta0=th,
                          reasons=[e.get('reason') for e in r.get('evaluations', [])])
    return out


_PREFLIGHT_OK = False


def preflight(refs, log_path=None):
    global _PREFLIGHT_OK
    if _PREFLIGHT_OK:
        return
    candidates = [r for r in refs if (json.loads(r) if isinstance(r, str) else r)['family'] != 'F-EST']
    if not candidates:
        return                              # 本批全是 F-EST（不仿真）：等下一批有仿真题再预检
    ref = json.loads(candidates[0]) if isinstance(candidates[0], str) else candidates[0]
    from rl.autodl.reward.reward_fn import pool
    result = list(pool().map(preflight_worker, [ref]))[0]
    if log_path is not None:
        from pathlib import Path
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(str(log_path) + '.preflight.jsonl', 'a') as f:
            f.write(json.dumps(dict(taskset='r2m1-v6', **result), ensure_ascii=False, allow_nan=False) + '\n')
    bad = [lv for lv, r in result.items() if r['status'] != 'ok' or r['infra'] or (lv == 'L3' and r['l3_calls'] < 1)]
    if bad:
        raise RuntimeError('v6 判分预检失败，拒绝训练（禁止静默 0 分）：' + json.dumps(result, ensure_ascii=False))
    _PREFLIGHT_OK = True


# ---------------- 批量入口 ----------------
def ledger_row(r, extra, level, condition, validation, fraction, lo, run_id, seed):
    return dict(schema='v2', taskset='r2m1-v6', lo_level=lo, run_id=run_id, training_seed=seed, step=extra['step'],
                uid=extra['uid'], group_id=str(extra['group_id']), sample_index=extra['sample_index'], family=extra['family'],
                condition=condition, validation=validation, level=level, passed=r['passed'], reward=r['reward'],
                margin=r['margin'], u_min=r['u_min'], theta0_rad=r['theta0_rad'], l3_kind=r['l3_kind'], binding=r['binding'],
                failure_reasons=r['failure_reasons'], status=r['status'], infra_failure=r['infra_failure'],
                attempt=r['attempt'], parse_reason=r['parse_reason'], l3_calls=r['l3_calls'], cost_cpu_s=r['cost_cpu_s'],
                scheduled_l3_fraction=fraction)


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos):
    """与 v5 _compute_score_batch 相同的契约（批次长度、组完整、身份唯一、finish_reason 必给、训练/验证不混批），返回奖励列表。"""
    from rl.autodl.reward import reward_fn as R
    from rl.autodl.reward.sample_identity import validate_group_order, validate_unique_identity
    from rl.v6 import fidelity
    size = len(solution_strs)
    if not all(len(x) == size for x in (data_sources, ground_truths, extra_infos)):
        raise ValueError('批次长度不一致')
    condition = os.getenv('R2_CONDITION', 'C-hi')
    if condition == 'C-proxy':
        raise ValueError(R.PROXY_REJECTION)
    if condition not in R.CONDITIONS:
        raise ValueError('未知条件 ' + condition)
    lo = fidelity.lo_level()
    from rl.v6 import tasks
    extras = [dict(e) for e in extra_infos]
    refs = []
    for source, ref, e in zip(data_sources, ground_truths, extras):
        ref = json.loads(ref) if isinstance(ref, str) else ref
        if source != ref['family']:
            raise ValueError('族不匹配')
        if ref.get('namespace') != tasks.NAMESPACE:
            raise ValueError('R2_TASKSET=v6 但引用命名空间不是 r2m1-v6（禁止混用任务集）')
        refs.append(ref)
        e['uid'] = tasks.uid(ref)
        e['family'] = source
        for key in ('group_id', 'step', 'sample_index'):
            if key not in e:
                raise ValueError('缺少可信批次元数据 ' + key)
    validation = all(e.get('validation', False) for e in extras)
    if any(e.get('validation', False) for e in extras) != validation:
        raise ValueError('训练与验证混批')
    if validation:
        condition = 'C-hi'
    n = int(os.getenv('R2_N', '8'))
    validate_group_order(extras, 1 if validation else n)
    validate_unique_identity(extras)
    for e in extras:
        if e.get('finish_reason') not in R.FINISH_REASONS:
            raise ValueError('适配层必须给出 finish_reason（stop/length），禁止静默默认：%r' % (e.get('finish_reason'),))
    ledger_path = os.environ['R2_REWARD_LOG']
    run_id = os.environ['R2_RUN_ID']
    seed = int(os.getenv('SEED', '42'))
    preflight(refs, ledger_path)
    ledger = R.Ledger(ledger_path)
    rewards = [0.0] * size
    final = {}
    fraction = {'C-hi': 1, 'C-lo': 0, 'C-lo-KL': 0}.get(condition)
    if fraction is None:
        fraction = R.mf_k(n) / n

    def run(indices, level, mode):
        jobs = [(refs[i], solution_strs[i], extras[i], level, mode) for i in indices]
        for i, attempts in zip(indices, R.pool().map(worker, jobs)):
            last = attempts[-1]
            rewards[i] = last['reward']
            final[(i, level if mode != 'robust' else 'L3robust')] = last
            for r in attempts:
                ledger.append(ledger_row(r, extras[i], 'main' if mode == 'main' else level, condition, validation,
                                         fraction, lo, run_id, seed))

    est = [f == 'F-EST' for f in data_sources]
    sim = [i for i in range(size) if not est[i]]
    if any(est):
        run([i for i in range(size) if est[i]], 'main', 'main')
    if validation:
        run(sim, lo, 'single')                 # lo 单角度（θ=0），只记录
        run(sim, 'L3', 'robust')               # L3 稳健（K 由题面），奖励取此
    else:
        base, _ = fidelity.levels_for(condition, lo)
        run(sim, base, 'single')
        if condition.startswith('C-mf'):
            eligible = [not est[i] and final[(i, lo)]['parse_reason'] == 'ok'
                        and final[(i, lo)]['status'] != 'rejected_input' for i in range(size)]
            keys = [float('-inf') if est[i] or final[(i, lo)]['u_min'] is None or not math.isfinite(final[(i, lo)]['u_min'])
                    else final[(i, lo)]['u_min'] for i in range(size)]      # 红队 L-3：非有限键按 −inf（防御）
            selected = sorted(R.select_high(condition, keys, extras, eligible))
            run(selected, 'L3', 'single')
    ledger.seal_step()
    R.check_infra(final, validation)
    return rewards


if __name__ == '__main__':
    # launch 在拉起 verl 之前调用：真实 lo（θ0=0）与非零角 L3 各一次，题目取数据清单 train-val 的第一道 F-TUN（读训练缓存）。
    import sys
    if sys.argv[1:] != ['--preflight']:
        raise SystemExit('用法: python -m rl.v6.reward --preflight')
    from rl.v6 import settings
    preflight(settings.preflight_refs(os.environ['R2_DATA_DIR']), os.environ.get('R2_REWARD_LOG'))
    print('v6 判分预检通过')
