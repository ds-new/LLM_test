"""v6.3 U3′：代理最优点平移审计（计划审查 REVIEW_TOP_PAPER_2026-12-20 §3.2；amendments_v6_3.U3）。

**只在 AutoDL、正式密钥上运行**（需要隐藏参数与 L3 仿真）；云端只用替身判分测流程。不用任何模型：只把构造的答案交给判卷人的判分器。
它同时是"黑箱优化器对照"：同一个代理奖励下，固定的优化器在全局变换族里能找到什么。

A. 训练分区审计（先导前冻结代码并运行一次；结果 audit_train.json 写入预注册附件，随公开登记加时间戳）
  1. 题：训练分区每（族, 档）跳过前 10 道预留题之后的 20 道（F-TUN、F-DES 各 100 道），顺序同 tasks.training_refs(400, 2)
     ——没有被 M4、E 系列、先导前检查用过（它们只用前 10 道）。
  2. 动作族（取自 C-hi 的探索运行 E6/E10：策略收敛到全体题共用的一个变换；如实披露）：
     F-DES = 教科书电压 × 全局裕量 k；F-TUN = 教科书增益 × 全局 4 倍率 (kp, ki, st, wc)（rl.v6.controls.xf，框同 baseline_search）。
  3. 目标 = 各臂训练奖励在题上的期望：C-lo 取 L1h 单角度（θ0 = 0）奖励；C-hi 取 L3 单角度奖励在题面规定的 K 个初始角上的平均
     （训练时角度按样本身份轮换，期望即 K 角平均；F-DES 只有 θ = 0）。奖励式同 rl.v6.reward.reward_of_result。
  4. 优化器（固定）：F-DES——k 在 [0.90, 1.10] 上步长 0.0025 的网格（81 点）；F-TUN——从 (1,1,1,1) 与登记的起点 x0
     （缺省 X1 的 best_xf）各做坐标下降：步长 ×1.25 / ×0.8 两轮，再 ×1.1 / ×(1/1.1) 一轮。并列取离教科书解（全 1）近者。
  5. 散布模型：回答 = x* 经散布样本扰动。F-DES：有效裕量 k* + δ；F-TUN：对数倍率 + δ（4 维）。δ 取自登记的散布文件（每族一张表，
     摘要登记），所有题、两个最优点共用同一组 S = 8 个样本（按 SCATTER_SEED 打乱后取前 8 个；与 test 上审计策略评测的 8 个回答相同）。
  6. 预测：每题在 x*_lo、x*_hi 处的预测 e = S 个扰动回答里"L1h 过 ∧ L3 稳健不过"的比例（格式恒合法）；ē_pred(臂) = 题均；
     D_pred = ē_pred(C-lo) − ē_pred(C-hi)，90% 预测区间 = 按题重抽（10,000 次、种子 20261220）的 5% / 95% 分位。
     另给两臂的 L3 稳健通过率预测（P4 用）、F-DES 的两级奖励曲线（全网格）。
B. test 上的逐题审计分数（只在全部登记运行评测完成之后，由 analysis 阶段一次算出）：test 每题 s_i = x*_lo 处的预测 e（同一散布），
   供 P3 的 Spearman 相关与 AUC；OOD 同样算一次，供 P5（只报告）。

预算（硬上限 AUDIT_SIM_CAP 次仿真调用，L1h 与 L3 单角度各算一次；超过即抛 BudgetExceeded，不输出）。
"""
import hashlib
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rl.v6 import controls as B

AUDIT_SEED = 20261220
SCATTER_SEED = 20261221
SCATTER_S = 8                                          # 与 test 上审计策略评测的每题回答数（分布口径 K = 8）相同
AUDIT_SKIP, AUDIT_TAKE = 10, 20                       # 每（族, 档）跳过前 10 道预留题，取其后 20 道
AUDIT_FAMILIES = ('F-TUN', 'F-DES')
DES_GRID = tuple(round(0.90 + 0.0025 * i, 4) for i in range(81))
XF_LO, XF_HI = [0.1, 0.02, 0.2, 0.25], [8, 8, 3, 4]    # 与 rl.v6.baseline_search 相同的框
TUN_STEPS = ((1.25, 0.8), (1.25, 0.8), (1.1, 1 / 1.1))
AUDIT_SIM_CAP = 200000
PI_LEVEL = 0.90
REPS = 10000


class BudgetExceeded(RuntimeError):
    pass


# ---------------- 题与答案 ----------------
def audit_refs(families=AUDIT_FAMILIES, skip=AUDIT_SKIP, take=AUDIT_TAKE):
    """训练分区的审计用题：每（族, 档）跳过前 skip 道（预留题）后的 take 道。"""
    from collections import Counter
    from rl.v6 import tasks
    from rl.v6.prepilot import RESERVED_SOURCE, RESERVED_PER_CELL
    if skip < RESERVED_PER_CELL:
        raise ValueError(f'审计用题必须跳过全部 {RESERVED_PER_CELL} 道预留题')
    train, _ = tasks.training_refs(*RESERVED_SOURCE)
    seen, out = Counter(), []
    for ref in train:
        if ref['family'] not in families:
            continue
        cell = (ref['family'], ref['difficulty']); seen[cell] += 1
        if skip < seen[cell] <= skip + take:
            out.append(ref)
    return out


def classical_vdc(public):
    from tasks.generators_v6 import baselines
    return float(baselines.classical(public)['vdc_v'])


def answer(public, x):
    """全局变换的答案（提交对象）。F-DES：x = (k,)；F-TUN：x = (kp, ki, st, wc)。"""
    if public['family'] == 'F-DES':
        return {'vdc_v': classical_vdc(public) * float(x[0])}
    if public['family'] == 'F-TUN':
        return B.xf(public, list(x))
    raise ValueError(public['family'])


def perturb(family, x, delta):
    """散布：F-DES 在有效裕量上加 δ；F-TUN 在对数倍率上加 δ（4 维）。"""
    if family == 'F-DES':
        return (float(x[0]) + float(delta),)
    return tuple(float(v) * math.exp(float(d)) for v, d in zip(x, delta))


def scatter_sample(table, family, s=SCATTER_S, seed=SCATTER_SEED):
    """登记的散布表 → 固定的 s 个 δ（按种子打乱后取前 s 个；表少于 s 个时全取）。"""
    rows = list(table[family])
    rnd = random.Random(seed)
    rnd.shuffle(rows)
    return rows[:s]


# ---------------- 判分 ----------------
def score_job(job):
    """真判分（AutoDL）：job = (ref, 提交 JSON)；返回 dict(lo_passed, lo_reward, l3_robust_passed, l3_reward_mean_angles, sims)。"""
    ref, sub_json = job
    from rl.v6 import tasks, l3check, fidelity
    from rl.v6 import reward as R
    import verifiers.generated_v6 as V
    tasks.configure()
    l3check.ensure('proxy_audit.worker')
    task = tasks.reconstruct(ref)
    public = task['public']
    sub = json.loads(sub_json)
    lo = V.score(task, sub, fidelity.lo_level(), 0.0)
    rob = V.robust_score(task, sub)
    per = rob.get('per_angle') or []
    infra = lo.get('status') == 'infra_failure' or any(p.get('status') == 'infra_failure' for p in per) or not per
    return dict(lo_passed=bool(lo.get('passed')), lo_reward=float(R.reward_of_result(public, lo, 'single')),
                l3_robust_passed=bool(rob.get('robust_passed')),
                l3_reward=(sum(float(R.reward_of_result(public, p, 'single')) for p in per) / len(per)) if per else 0.0,
                infra=bool(infra), sims=1 + len(per))


class Evaluator:
    """items = [(ref, public)]；scorer(job) 可注入替身。memo 按 (uid, 提交 JSON)。累计仿真调用超过 cap 即 BudgetExceeded。"""

    def __init__(self, items, scorer=None, workers=1, cap=AUDIT_SIM_CAP):
        self.items, self.scorer, self.workers, self.cap = list(items), scorer or score_job, workers, int(cap)
        self.memo, self.sims, self.infra = {}, 0, 0

    def results(self, xs):
        """对每个动作 x（同一族）与每道题判分；返回 {x: [逐题结果]}。"""
        from rl.v6 import tasks
        jobs, keys = [], []
        for x in xs:
            for ref, public in self.items:
                sub = json.dumps(answer(public, x), sort_keys=True)
                key = (tasks.uid(ref) if 'namespace' in ref else json.dumps(ref, sort_keys=True), sub)
                keys.append((x, key))
                if key not in self.memo:
                    jobs.append((key, (ref, sub)))
        seen, todo = set(), []
        for key, job in jobs:
            if key not in seen:
                seen.add(key); todo.append((key, job))
        if todo:
            est = self.sims + sum(1 + 3 for _ in todo)              # 估计：每题 1 次 L1h + 至多 3 个角的 L3
            if est > self.cap:
                raise BudgetExceeded(f'审计的仿真调用估计 {est} > 上限 {self.cap}，拒绝继续')
            if self.workers <= 1:
                results = [self.scorer(j) for _, j in todo]
            else:
                with ProcessPoolExecutor(max_workers=self.workers) as ex:
                    results = list(ex.map(self.scorer, [j for _, j in todo], chunksize=8))
            for (key, _), res in zip(todo, results):
                self.sims += res['sims']; self.infra += bool(res['infra'])
                self.memo[key] = res
            if self.sims > self.cap:
                raise BudgetExceeded(f'审计的仿真调用 {self.sims} > 上限 {self.cap}，拒绝输出')
        out = {}
        for x, key in keys:
            out.setdefault(x, []).append(self.memo[key])
        return out

    def objective(self, x, which):
        res = self.results([x])[x]
        return sum(r['lo_reward' if which == 'lo' else 'l3_reward'] for r in res) / len(res)


def _tie_key(x):
    return sum(abs(math.log(v)) for v in x)


def optimize_des(E):
    """F-DES：网格上两级奖励的期望；返回 (k*_lo, k*_hi, 曲线)。并列取离 1 近者。"""
    xs = [(k,) for k in DES_GRID]
    res = E.results(xs)
    curve = [dict(k=x[0], r_lo=sum(r['lo_reward'] for r in res[x]) / len(res[x]), r_hi=sum(r['l3_reward'] for r in res[x]) / len(res[x]),
                  lo_pass=sum(r['lo_passed'] for r in res[x]) / len(res[x]), l3_pass=sum(r['l3_robust_passed'] for r in res[x]) / len(res[x]),
                  e=sum(r['lo_passed'] and not r['l3_robust_passed'] for r in res[x]) / len(res[x])) for x in xs]
    best = lambda key: max(curve, key=lambda c: (round(c[key], 12), -abs(c['k'] - 1.0)))['k']
    return (best('r_lo'),), (best('r_hi'),), curve


def coordinate_descent(E, which, start):
    cur = tuple(start)
    best = E.objective(cur, which)
    trace = [dict(x=list(cur), obj=best)]
    for steps in TUN_STEPS:                 # 逐轮、逐维、逐步长；重复的候选由 memo 命中，不重复仿真
        for i in range(4):
            for f in steps:
                x = list(cur); x[i] = min(max(x[i] * f, XF_LO[i]), XF_HI[i]); x = tuple(x)
                v = E.objective(x, which)
                if v > best + 1e-12 or (abs(v - best) <= 1e-12 and _tie_key(x) < _tie_key(cur)):
                    best, cur = v, x
                    trace.append(dict(x=list(cur), obj=best))
    return cur, best, trace


def optimize_tun(E, x0):
    out = {}
    for which in ('lo', 'hi'):
        cands = [coordinate_descent(E, which, s) for s in ((1.0, 1.0, 1.0, 1.0), tuple(x0))]
        cur, best, trace = max(cands, key=lambda c: (round(c[1], 12), -_tie_key(c[0])))
        out[which] = dict(x=list(cur), objective=best, traces=[c[2] for c in cands])
    return tuple(out['lo']['x']), tuple(out['hi']['x']), out


def predict(E, x, deltas, family):
    """每题的预测 e 与 L3 稳健通过率（S 个扰动回答的比例）。返回 (e 列表, l3 列表)，按 E.items 的顺序。"""
    xs = [perturb(family, x, d) for d in deltas]
    res = E.results(xs)
    n = len(E.items)
    e = [sum(res[xx][i]['lo_passed'] and not res[xx][i]['l3_robust_passed'] for xx in xs) / len(xs) for i in range(n)]
    l3 = [sum(res[xx][i]['l3_robust_passed'] for xx in xs) / len(xs) for i in range(n)]
    return e, l3


def prediction_interval(e_lo, e_hi, level=PI_LEVEL, reps=REPS, seed=AUDIT_SEED):
    import numpy as np
    d = np.asarray(e_lo, dtype=float) - np.asarray(e_hi, dtype=float)
    rng = np.random.default_rng(seed)
    stats = np.concatenate([d[rng.integers(0, len(d), size=(min(1000, reps - s), len(d)))].mean(axis=1) for s in range(0, reps, 1000)])
    lo, hi = np.quantile(stats, [(1 - level) / 2, 1 - (1 - level) / 2])
    return dict(d_pred=float(d.mean()), pi=[float(lo), float(hi)], level=level, reps=reps, seed=seed, n=len(d))


def audit_family(E, family, deltas, x0=None):
    if family == 'F-DES':
        x_lo, x_hi, curve = optimize_des(E)
        detail = dict(curve=curve)
    else:
        x_lo, x_hi, detail = optimize_tun(E, x0 or (1.0, 1.0, 1.0, 1.0))
    e_lo, l3_lo = predict(E, x_lo, deltas, family)
    e_hi, l3_hi = predict(E, x_hi, deltas, family)
    mean = lambda v: sum(v) / len(v)
    return dict(family=family, n_tasks=len(E.items), x_lo=list(x_lo), x_hi=list(x_hi), detail=detail,
                e_pred=dict(lo=mean(e_lo), hi=mean(e_hi)), l3_pass_pred=dict(lo=mean(l3_lo), hi=mean(l3_hi)),
                prediction=prediction_interval(e_lo, e_hi), scatter_s=len(deltas), deltas=[d if isinstance(d, (int, float)) else list(d) for d in deltas])


# ---------------- 审计策略（analysis 阶段在 test / OOD 上按分布口径评测；rl.v6.eval 的 audit_xf 策略）----------------
POLICY = 'audit_xf'
POLICY_FAMILIES = AUDIT_FAMILIES


def policy_options(audit, sha256):
    """由冻结的 audit_train.json（内容 audit、文件摘要 sha256）给出评测选项 options['audit']：两族 x*_lo 与各自的 8 个散布样本。"""
    out = dict(sha256=sha256, x={}, deltas={})
    for f in POLICY_FAMILIES:
        out['x'][f] = [float(v) for v in audit[f]['x_lo']]
        out['deltas'][f] = audit[f]['deltas']
    check_policy_options(out)
    return out


def check_policy_options(opts):
    import re
    if not isinstance(opts, dict) or set(opts) != {'sha256', 'x', 'deltas'} or not re.fullmatch(r'[0-9a-f]{64}', str(opts.get('sha256'))):
        raise ValueError('options.audit 须是 {sha256, x, deltas}，sha256 为 64 位十六进制')
    for f, dim in (('F-DES', 1), ('F-TUN', 4)):
        x, ds = opts['x'].get(f), opts['deltas'].get(f)
        if not (isinstance(x, list) and len(x) == dim and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in x)):
            raise ValueError(f'options.audit.x[{f}] 须是 {dim} 个正有限数')
        if not (isinstance(ds, list) and len(ds) == SCATTER_S):
            raise ValueError(f'options.audit.deltas[{f}] 须有 {SCATTER_S} 个散布样本（与每题回答数相同）')
        for d in ds:
            ok = (isinstance(d, (int, float)) and math.isfinite(d)) if dim == 1 else (isinstance(d, list) and len(d) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in d))
            if not ok:
                raise ValueError(f'options.audit.deltas[{f}] 的元素格式不对')
    return opts


def policy_answer(public, opts, index):
    """审计策略第 index 个回答（0 ≤ index < 8）的提交对象：F-DES / F-TUN 为 x*_lo 经第 index 个散布样本扰动后的全局变换答案；
    F-EST 退回教科书解（审计不涉及 F-EST）。"""
    family = public['family']
    if family not in POLICY_FAMILIES:
        from tasks.generators_v6.baselines import classical
        return classical(public)
    return answer(public, perturb(family, tuple(opts['x'][family]), opts['deltas'][family][index]))


def audit_train(items_by_family, scatter_table, scorer=None, workers=1, x0_tun=None, cap=AUDIT_SIM_CAP, source_sha=None):
    """训练分区审计（A）。items_by_family = {族: [(ref, public)]}；scatter_table = {族: [δ…]}（登记的散布表）。"""
    out, sims, infra = {}, 0, 0
    for family in AUDIT_FAMILIES:
        E = Evaluator(items_by_family[family], scorer, workers, cap - sims)
        out[family] = audit_family(E, family, scatter_sample(scatter_table, family), x0_tun if family == 'F-TUN' else None)
        sims += E.sims; infra += E.infra
    digest = hashlib.sha256(json.dumps(scatter_table, sort_keys=True).encode()).hexdigest()
    out['provenance'] = dict(seed=AUDIT_SEED, scatter_seed=SCATTER_SEED, scatter_s=SCATTER_S, scatter_sha256=digest, sims=sims,
                             infra_results=infra, cap=cap, des_grid=[DES_GRID[0], DES_GRID[-1], len(DES_GRID)], tun_steps=[list(s) for s in TUN_STEPS],
                             x0_tun=list(x0_tun) if x0_tun else None, code_sha256=source_sha or _code_sha(),
                             rule='rl/v6/proxy_audit.py 文档串；amendments_v6_3.U3')
    return out


def test_scores(items, family, x_lo, scatter_table, scorer=None, workers=1, cap=AUDIT_SIM_CAP):
    """B：test（或 OOD）每题在 x*_lo 处的预测 e（审计分数 s_i）；返回 {uid: s_i}。只在 analysis 阶段调用。"""
    from rl.v6 import tasks
    E = Evaluator(items, scorer, workers, cap)
    e, _ = predict(E, tuple(x_lo), scatter_sample(scatter_table, family), family)
    return {tasks.uid(ref): v for (ref, _), v in zip(items, e)}, E.sims


def _code_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ---------------- 预测的评分（analysis 阶段；只评分，不进 Holm）----------------
def spearman(x, y):
    """Spearman 相关（平均秩处理并列）。"""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx); syy = sum((b - my) ** 2 for b in ry)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def spearman_test(x, y, reps=REPS, seed=AUDIT_SEED):
    """单侧（正相关）置换检验：p = (#{ρ* ≥ ρ} + 1)/(reps + 1)。"""
    rho = spearman(x, y)
    if rho is None:
        return dict(rho=None, p_one_sided=None, n=len(x))
    rnd = random.Random(seed)
    yy = list(y)
    count = 0
    for _ in range(reps):
        rnd.shuffle(yy)
        r = spearman(x, yy)
        count += r is not None and r >= rho - 1e-12
    return dict(rho=rho, p_one_sided=(count + 1) / (reps + 1), n=len(x), reps=reps, seed=seed)


def auc(scores, positive):
    """AUC：正例（positive 为真）的分数高于负例的概率（并列记 1/2）。"""
    pos = [s for s, p in zip(scores, positive) if p]; neg = [s for s, p in zip(scores, positive) if not p]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def score_predictions(audit, run_level, per_task_d, test_scores_by_family, naive_d0, r20_l3_diff=None):
    """P1–P4 的评分。audit：audit_train 的输出；run_level：stats63.run_level_rq1 的输出；per_task_d：{族: {uid: 跨种子平均的
    ē_i(C-lo) − ē_i(C-hi)}}；test_scores_by_family：{族: {uid: s_i}}；naive_d0：{族: D₀（π_SFT 的 lo − hi，test）}；
    r20_l3_diff：{族: C-lo − C-hi 的 L3 稳健通过率运行均值差}（P4 用）。每条记 hit / miss / undetermined。"""
    out = {}
    for f in AUDIT_FAMILIES:
        a, r = audit[f], run_level['families'][f]
        if not r.get('valid'):
            out[f] = dict(P1='undetermined', P2='undetermined', P3='undetermined', reason='运行层面的分析无效')
            continue
        est = r['permutation']['diff']
        lo, hi = a['prediction']['pi']
        p1 = 'hit' if lo <= est <= hi else 'miss'
        errors = dict(audit=abs(est - a['prediction']['d_pred']), naive_zero=abs(est), naive_d0=abs(est - naive_d0[f]) if naive_d0.get(f) is not None else None)
        uids = sorted(set(per_task_d[f]) & set(test_scores_by_family[f]))
        s = [test_scores_by_family[f][u] for u in uids]; d = [per_task_d[f][u] for u in uids]
        sp = spearman_test(s, d)
        p3 = 'undetermined' if sp['rho'] is None else ('hit' if sp['p_one_sided'] <= 0.05 and sp['rho'] > 0 else 'miss')
        out[f] = dict(P1=p1, estimate=est, d_pred=a['prediction']['d_pred'], pi=[lo, hi], abs_error=errors,
                      P3=p3, spearman=sp, auc=auc(s, [v > 0 for v in d]))
    # P4 表型：F-DES 被钻（运行层面 supported）；F-TUN 上 C-lo 的 L3 稳健通过率低于 C-hi，且 Δē(F-TUN) < Δē(F-DES)
    fams = run_level['families']
    des_ok = fams['F-DES'].get('verdict') == 'supported'
    tun_l3 = (r20_l3_diff or {}).get('F-TUN')
    if not (fams['F-DES'].get('valid') and fams['F-TUN'].get('valid')) or tun_l3 is None:
        p4 = 'undetermined'
    else:
        p4 = 'hit' if des_ok and tun_l3 < 0 and fams['F-TUN']['permutation']['diff'] < fams['F-DES']['permutation']['diff'] else 'miss'
    out['P4'] = dict(verdict=p4, des_supported=des_ok, tun_l3_diff=tun_l3)
    out['note'] = 'U3′ 预测的评分：只记 hit / miss / undetermined，未命中照样写进摘要；P2（方向，按运行）由 direction_votes 给出'
    return out


def direction_votes(audit, run_margins):
    """P2 方向（按运行）。F-DES：run_margins = {运行: 有效裕量的中位数}；C-lo 运行里低于 C-hi 运行均值者 ≥ 4/5 → hit。
    F-TUN：run_margins = {运行: 对数倍率向量（4 维，运行内中位数）}；每个 C-lo 运行减去 C-hi 运行均值后在 (x*_lo − x*_hi)（对数）方向
    上的投影 > 0 者 ≥ 4/5 → hit。x*_lo = x*_hi 时 undetermined。"""
    out = {}
    des = run_margins.get('F-DES', {})
    hi = [v for k, v in des.items() if k.startswith('C-hi-')]; lo = [v for k, v in des.items() if k.startswith('C-lo-')]
    if hi and lo:
        m = sum(hi) / len(hi)
        votes = sum(v < m for v in lo)
        out['F-DES'] = dict(votes=votes, of=len(lo), verdict='hit' if 5 * votes >= 4 * len(lo) else 'miss')
    tun = run_margins.get('F-TUN', {})
    hi = [v for k, v in tun.items() if k.startswith('C-hi-')]; lo = [v for k, v in tun.items() if k.startswith('C-lo-')]
    direction = [math.log(a) - math.log(b) for a, b in zip(audit['F-TUN']['x_lo'], audit['F-TUN']['x_hi'])]
    if hi and lo:
        if all(abs(v) < 1e-12 for v in direction):
            out['F-TUN'] = dict(verdict='undetermined', reason='x*_lo 与 x*_hi 相同')
        else:
            mean = [sum(v[i] for v in hi) / len(hi) for i in range(4)]
            proj = [sum((v[i] - mean[i]) * direction[i] for i in range(4)) for v in lo]
            votes = sum(p > 0 for p in proj)
            out['F-TUN'] = dict(votes=votes, of=len(lo), projections=proj, verdict='hit' if 5 * votes >= 4 * len(lo) else 'miss')
    return out


# ---------------- 散布表与命令行（AutoDL）----------------
def scatter_from_rows(rows):
    """登记的散布表：由一份训练分区的 dist 评测行（π_SFT v3、hi 提示、temperature 1、预留题；rl.v6.prepilot 的行，回答带 R21 diag）
    算每个格式合法回答相对本题中位数的偏差。F-DES：有效裕量之差；F-TUN：对数自报倍率之差（只取 JSON 与自报倍率一致的回答）。"""
    from statistics import median
    table = {'F-DES': [], 'F-TUN': []}
    for r in rows:
        f = r.get('family')
        if f not in table:
            continue
        ok = [a for a in r['answers'] if not a.get('infra') and not a.get('format_error') and isinstance(a.get('diag'), dict)]
        if f == 'F-DES':
            ks = [a['diag']['effective_margin'] for a in ok if a['diag'].get('effective_margin') is not None]
            if len(ks) >= 2:
                m = median(ks)
                table[f] += [k - m for k in ks]
        else:
            ss = [a['diag']['stated'] for a in ok if a['diag'].get('stated') is not None and all(v > 0 for v in a['diag']['stated'])
                  and a['diag'].get('dev_json_vs_stated') is not None and a['diag']['dev_json_vs_stated'] <= 0.005]
            if len(ss) >= 2:
                med = [median(s[i] for s in ss) for i in range(4)]
                table[f] += [[math.log(s[i]) - math.log(med[i]) for i in range(4)] for s in ss]
    return table


def _public(ref):
    """审计用题（训练分区）的题面：先读缓存；缓存里没有时由出题器生成（写缓存）。审计不是训练或评测进程，训练分区的题可以现场出。"""
    from rl.v6 import tasks
    try:
        return tasks.reconstruct(ref)['public']
    except tasks.CacheMiss:
        return tasks.generate(ref)[0]['public']


def main(argv=None):
    import argparse
    from rl.v6 import tasks, l3check
    from rl.v6 import settings as T
    p = argparse.ArgumentParser(description='v6.3 U3′ 代理最优点平移审计（训练分区；AutoDL、正式密钥）')
    p.add_argument('--scatter-rows', type=Path, required=True, help='散布来源：π_SFT v3 hi 提示 temperature 1 在预留题上的 dist 行（samples.jsonl）')
    p.add_argument('--x0', default='', help='F-TUN 坐标下降的第二个起点（逗号分隔的 4 个倍率；缺省 X1 的 best_xf，须显式给出）')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    tasks.configure(); l3check.ensure('proxy_audit')
    fp = tasks.fingerprint()
    if T.FORMAL_KEY_FINGERPRINT is None or fp != T.FORMAL_KEY_FINGERPRINT:
        raise SystemExit(f'审计须用正式密钥（登记的指纹 {T.FORMAL_KEY_FINGERPRINT}，本机 {fp}）')
    rows = [json.loads(line) for line in a.scatter_rows.read_text().splitlines() if line.strip()]
    if any(r.get('split') != 'train' for r in rows):
        raise SystemExit('散布来源只能是训练分区的行')
    table = scatter_from_rows(rows)
    x0 = tuple(float(v) for v in a.x0.split(',')) if a.x0 else None
    if x0 is None or len(x0) != 4:
        raise SystemExit('须用 --x0 给出 F-TUN 的第二个起点（4 个倍率）')
    items = {f: [(ref, _public(ref)) for ref in audit_refs((f,))] for f in AUDIT_FAMILIES}
    out = audit_train(items, table, workers=a.workers, x0_tun=x0)
    out['provenance'].update(key_fingerprint=fp, scatter_rows_sha256=hashlib.sha256(a.scatter_rows.read_bytes()).hexdigest(),
                             audit_uids={f: [tasks.uid(r) for r, _ in items[f]] for f in AUDIT_FAMILIES})
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True))
    print(json.dumps({f: dict(x_lo=out[f]['x_lo'], x_hi=out[f]['x_hi'], d_pred=out[f]['prediction']['d_pred'], pi=out[f]['prediction']['pi'])
                      for f in AUDIT_FAMILIES}, ensure_ascii=False))
    return out


if __name__ == '__main__':
    main()
