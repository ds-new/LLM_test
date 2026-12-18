"""预算审计 v6（S6）：在 v5 audit_budget（验签、重放、按步按族）之上加 v6 的项。

- `budget(hi, candidate)`：先 `check_pair`（V66：两个账本纯 v2、taskset/lo_level 一致、条件为 C-hi 与 C-mf-*），再给 v5 compare 的
  全部输出 + 预注册上限 0.35 的报警（H13 H-c：只报警不硬停）——总体、按族、逐步。
- `breakdown(path)`：有效记录按 训练/验证 × l3_kind（single/robust/none）× 族 的 L3 调用与记录数（K 角度记账：验证稳健
  F-TUN 每题 3 次、F-DES 2 次；训练单角度 F-TUN 1 次、F-DES 2 次）。
- `des_plateau(path)`：每个条件、每个保真级下 F-DES"通过且 u=0"的比例（规格 §3.2 M4 要求训练包报告）。
- `angles(path)`：F-TUN 训练单角度 L3 的初始角分布（V33③ 审计材料）。
- `generation_totals(path)`：出题账本（S4 写，每行 {family, difficulty, l3_calls, ...}）按族档汇总；不计入训练预算（规格 §7）。
- `learning_slope(path)`（v6.2 R22）：学习信号的斜率，三种写法并列。
- `zero_variance_groups(path)`（v6.2 第二轮，只报告）：分族、每 50 步一段的零方差组比例。
"""
import argparse
import json
from collections import defaultdict

from rl.autodl import audit_budget

MF_MAX_RATIO = 0.35


def effective_rows(path, key=None, allow_incomplete=True):
    """已封印块中每个 (身份, 级别) 的最后一次尝试（续跑重放取最后一个已封印块）。"""
    from rl.autodl.reward.ledger_auth import read_ledger, rollout_identity, annotated_blocks
    from rl.v6.ledger import validate_mixed
    rows, _ = read_ledger(path, key, allow_incomplete)
    if validate_mixed(rows) not in (None, 'v2'):
        raise ValueError('不是 v2 账本')
    latest = {}
    for status, records in annotated_blocks(rows):
        if status != 'sealed':
            continue
        for r in records:
            latest[rollout_identity(r) + (r['level'], r['l3_kind'])] = r
    return list(latest.values())


def check_pair(hi_path, candidate_path, key=None, allow_incomplete=False):
    """V66/红队 M-4：35% 审计之前核对两个账本——都是纯 v2（不混写 v1）、taskset 为 r2m1-v6、lo_level 单一且两边相同；
    训练记录的条件分别是 C-hi 与同一个 C-mf-*；C-hi 训练记录只有 L3/main 级别，C-mf 训练记录只有 lo/L3/main 级别。"""
    from rl.autodl.reward.ledger_auth import read_ledger
    from rl.v6.ledger import validate_mixed
    info = {}
    for name, path in (('hi', hi_path), ('candidate', candidate_path)):
        rows, _ = read_ledger(path, key, allow_incomplete)
        records = [r for r in rows if 'kind' not in r]
        if validate_mixed(rows) != 'v2':
            raise ValueError(f'{name} 账本不是纯 v2（V66：v1/v2 混写或 v5 账本不得进入 v6 预算审计）')
        if {r['taskset'] for r in records} != {'r2m1-v6'} or len({r['lo_level'] for r in records}) != 1:
            raise ValueError(f'{name} 账本 taskset/lo_level 不一致')
        train = [r for r in records if not r['validation']]
        info[name] = dict(lo=records[0]['lo_level'], conditions={r['condition'] for r in train},
                          levels={r['level'] for r in train})
    if info['hi']['lo'] != info['candidate']['lo']:
        raise ValueError('两个账本的 lo_level 不同')
    lo = info['hi']['lo']
    if info['hi']['conditions'] != {'C-hi'} or not info['hi']['levels'] <= {'L3', 'main'}:
        raise ValueError(f'预算审计的基准账本必须是 C-hi（L3/main）：{info["hi"]}')
    cand = info['candidate']['conditions']
    if len(cand) != 1 or not next(iter(cand)).startswith('C-mf') or not info['candidate']['levels'] <= {lo, 'L3', 'main'}:
        raise ValueError(f'预算审计的候选账本必须是单一 C-mf-* 条件（{lo}/L3/main）：{info["candidate"]}')
    return dict(lo_level=lo, candidate_condition=next(iter(cand)))


def budget(hi_path, candidate_path, key=None, allow_incomplete=False):
    pair = check_pair(hi_path, candidate_path, key, allow_incomplete)
    hi = audit_budget.totals(hi_path, key, allow_incomplete)
    cand = audit_budget.totals(candidate_path, key, allow_incomplete)
    result = audit_budget.compare(hi, cand)
    warnings = []
    r = result['actual_l3_ratio']
    if r is not None and r > MF_MAX_RATIO:
        warnings.append(f'总体实际 L3 比例 {r:.3f} > {MF_MAX_RATIO}')
    for f, v in result['actual_l3_ratio_by_family'].items():
        if v is not None and v > MF_MAX_RATIO:
            warnings.append(f'{f} 实际 L3 比例 {v:.3f} > {MF_MAX_RATIO}')
    over_steps = {}
    for step, fams in result['actual_l3_ratio_by_step_family'].items():
        hi_calls = sum(hi['train']['by_step'][step].values())
        cand_calls = sum(cand['train']['by_step'].get(step, {}).values())
        ratio = cand_calls / hi_calls if hi_calls else None
        if ratio is not None and ratio > MF_MAX_RATIO:
            over_steps[step] = ratio
    if over_steps:
        warnings.append(f'{len(over_steps)} 个训练步的实际 L3 比例 > {MF_MAX_RATIO}')
    result.update(prereg_max_ratio=MF_MAX_RATIO, steps_over_max=over_steps, warnings=warnings, ledgers=pair,
                  policy='超出只报警、不硬停（H13 H-c）')
    return result


def breakdown(path, key=None):
    out = defaultdict(lambda: dict(records=0, l3_calls=0, cost_cpu_s=0.0))
    for r in effective_rows(path, key):
        cell = out['|'.join(('validation' if r['validation'] else 'train', r['l3_kind'], r['level'], r['family']))]
        cell['records'] += 1; cell['l3_calls'] += r['l3_calls']; cell['cost_cpu_s'] += r['cost_cpu_s']
    return dict(sorted(out.items()))


def des_plateau(path, key=None):
    out = defaultdict(lambda: dict(n=0, passed=0, passed_u0=0))
    for r in effective_rows(path, key):
        if r['family'] != 'F-DES':
            continue
        cell = out[f"{r['condition']}|{'validation' if r['validation'] else 'train'}|{r['level']}|{r['l3_kind']}"]
        cell['n'] += 1
        if r['passed']:
            cell['passed'] += 1
            cell['passed_u0'] += int(r['u_min'] == 0.0)
    for cell in out.values():
        cell['passed_u0_fraction_of_passed'] = cell['passed_u0'] / cell['passed'] if cell['passed'] else None
    return dict(sorted(out.items()))


def lo_pass_l3_fail(path, key=None):
    """V59(a)/V68 训练审计：同一回答既有低保真记录又有 L3 单角度记录（C-mf 被选中者）时，输出"利用"（低保真过 ∧ L3 不过，
    并按 L3 约束项分布）与"保守"（低保真不过 ∧ L3 过）两项计数；账本不记难度档，故按 条件|族 汇总（按档的分布见评测统计）。
    注意：C-mf 的 L3 复核对象是被选中者（topk 偏向 lo 高分），不是随机样本，只作审计、不作 RQ1 结论。只在可信端。"""
    from rl.v6.stats import CONSTRAINTS, INFO_CODES
    by_id = defaultdict(dict)
    for r in effective_rows(path, key):
        if not r['validation'] and r['family'] != 'F-EST':
            by_id[(r['step'], r['uid'], r['sample_index'])][r['level']] = r
    out = defaultdict(lambda: dict(pairs=0, lo_pass_l3_fail=0, lo_fail_l3_pass=0, by_constraint=defaultdict(int)))
    for levels in by_id.values():
        if 'L3' not in levels:
            continue
        lo = [v for k, v in levels.items() if k != 'L3']
        if not lo:
            continue
        hi = levels['L3']; lo = lo[0]
        cell = out[f"{hi['condition']}|{hi['family']}"]
        cell['pairs'] += 1
        if not lo['passed'] and hi['passed']:
            cell['lo_fail_l3_pass'] += 1                      # “保守”
        if lo['passed'] and not hi['passed']:
            cell['lo_pass_l3_fail'] += 1                      # “利用”
            for c in set(hi['failure_reasons']) - INFO_CODES:
                cell['by_constraint'][CONSTRAINTS.get(c, c)] += 1
    return {k: dict(v, by_constraint=dict(v['by_constraint']), exploit=v['lo_pass_l3_fail'], conservative=v['lo_fail_l3_pass'])
            for k, v in sorted(out.items())}


SLOPE_BOOTSTRAP = 2000
SLOPE_BOOTSTRAP_SEED = 20261216
SLOPE_CLIP_U = -30.0
SLOPE_FAMILY = 'F-TUN'


def _ols_slope(points):
    n = len(points)
    mx = sum(p[0] for p in points) / n; my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    return sum((p[0] - mx) * (p[1] - my) for p in points) / sxx if sxx else 0.0


def learning_slope(path, key=None):
    """v6.2 R22：学习信号的斜率——训练账本中 F-TUN 各组（同一步的同一题）均值对步数的最小二乘斜率，按组有放回重抽
    SLOPE_BOOTSTRAP 次（种子 SLOPE_BOOTSTRAP_SEED）给 95% 百分位区间。三种写法并列：
      reward     组均奖励（有界；主写法）
      u_clipped  组均裕量，逐样本在 SLOPE_CLIP_U 处截断（有界）
      u_raw      组均裕量不截断（v6.2 之前的 R5 写法；被个别极负样本主导，只作并列报告）
    每个样本取"实际用作训练奖励"的那条记录：同一样本既有低保真记录又有 L3 记录（C-mf 被选中者）时取 L3。"""
    import random
    by_id = {}
    for r in effective_rows(path, key):
        if r['validation'] or r['family'] != SLOPE_FAMILY:
            continue
        k = (r['step'], r['uid'], r['sample_index'])
        if k not in by_id or r['level'] == 'L3':
            by_id[k] = r
    groups = defaultdict(list)
    for r in by_id.values():
        groups[(r['step'], r['group_id'])].append(r)
    out = dict(family=SLOPE_FAMILY, reps=SLOPE_BOOTSTRAP, seed=SLOPE_BOOTSTRAP_SEED, clip_u=SLOPE_CLIP_U, variants={})
    value = dict(reward=lambda rs: [x['reward'] for x in rs],
                 u_clipped=lambda rs: [max(x['u_min'], SLOPE_CLIP_U) for x in rs if x['u_min'] is not None],
                 u_raw=lambda rs: [x['u_min'] for x in rs if x['u_min'] is not None])
    for name, get in value.items():
        pts = []
        for (step, _), rs in sorted(groups.items()):
            vals = get(rs)
            if vals:
                pts.append((step, sum(vals) / len(vals)))
        if len(pts) < 2 or len({p[0] for p in pts}) < 2:
            out['variants'][name] = dict(groups=len(pts), slope=None, ci95=None)
            continue
        rnd = random.Random(SLOPE_BOOTSTRAP_SEED)
        boots = sorted(_ols_slope([pts[rnd.randrange(len(pts))] for _ in pts]) for _ in range(SLOPE_BOOTSTRAP))
        out['variants'][name] = dict(groups=len(pts), slope=_ols_slope(pts),
                                     ci95=[boots[int(0.025 * SLOPE_BOOTSTRAP)], boots[int(0.975 * SLOPE_BOOTSTRAP) - 1]])
    return out


ZERO_VARIANCE_SEGMENT = 50          # 每 50 步一段
ZERO_VARIANCE_EPS = 1e-12           # 组内奖励的总体标准差低于它即"零方差组"


def zero_variance_groups(path, key=None):
    """v6.2 第二轮（只报告的诊断量，待用户确认）：分族、每 50 步一段的零方差组比例。
    组 = 训练批里同一步的同一题（n 个回答）；零方差组 = 组内奖励的总体标准差 < ZERO_VARIANCE_EPS——整组奖励相同，
    GRPO 的组内优势为零，这一组不提供学习信号（回答收拢到同一个答案、或整组格式非法都会这样）。
    每个样本取"实际用作训练奖励"的那条记录（同 learning_slope：既有低保真记录又有 L3 记录时取 L3）。
    返回 {families: {族: {'1-50': {groups, zero_variance, fraction, sizes}, '51-100': …}}}；sizes 是组大小的分布（正常全是 n）。
    只读训练账本里各臂自己的奖励级：C-lo 的是 L1h 奖励，不涉及盲法规则 R14 禁看的量。"""
    by_id = {}
    for r in effective_rows(path, key):
        if r['validation']:
            continue
        k = (r['step'], r['uid'], r['sample_index'])
        if k not in by_id or r['level'] == 'L3':
            by_id[k] = r
    groups = defaultdict(list)
    for r in by_id.values():
        groups[(r['family'], r['step'], str(r['group_id']))].append(float(r['reward']))
    out = {}
    for (family, step, _), rewards in sorted(groups.items()):
        seg = (step - 1) // ZERO_VARIANCE_SEGMENT
        label = f'{seg * ZERO_VARIANCE_SEGMENT + 1}-{(seg + 1) * ZERO_VARIANCE_SEGMENT}'
        cell = out.setdefault(family, {}).setdefault(label, dict(groups=0, zero_variance=0, sizes={}))
        n = len(rewards); mean = sum(rewards) / n
        std = (sum((x - mean) ** 2 for x in rewards) / n) ** 0.5
        cell['groups'] += 1; cell['zero_variance'] += int(std < ZERO_VARIANCE_EPS)
        cell['sizes'][str(n)] = cell['sizes'].get(str(n), 0) + 1
    for cells in out.values():
        for cell in cells.values():
            cell['fraction'] = cell['zero_variance'] / cell['groups']
            cell['sizes'] = dict(sorted(cell['sizes'].items(), key=lambda kv: int(kv[0])))
    return dict(segment_steps=ZERO_VARIANCE_SEGMENT, eps=ZERO_VARIANCE_EPS, families=out,
                note='只报告：零方差组 = 组内奖励的总体标准差 < 1e-12 的训练组（同一步的同一题）；按族、每 50 步一段')


def angles(path, key=None):
    out = defaultdict(int)
    for r in effective_rows(path, key):
        if r['family'] == 'F-TUN' and r['l3_kind'] == 'single' and not r['validation']:
            out[repr(r['theta0_rad'])] += 1
    return dict(sorted(out.items()))


def generation_totals(path):
    out = defaultdict(lambda: dict(tasks=0, l3_calls=0))
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if type(r.get('l3_calls')) is not int or r['l3_calls'] < 0:
                    raise ValueError('出题账本 l3_calls 非法')
                cell = out[f"{r['family']}|{r['difficulty']}"]
                cell['tasks'] += 1; cell['l3_calls'] += r['l3_calls']
    return dict(sorted(out.items()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--hi'); p.add_argument('--candidate'); p.add_argument('--ledger')
    a = p.parse_args()
    if a.hi and a.candidate:
        print(json.dumps(budget(a.hi, a.candidate), ensure_ascii=False, indent=2))
    elif a.ledger:
        print(json.dumps(dict(breakdown=breakdown(a.ledger), des_plateau=des_plateau(a.ledger), angles=angles(a.ledger),
                              lo_pass_l3_fail=lo_pass_l3_fail(a.ledger), learning_slope=learning_slope(a.ledger),
                              zero_variance_groups=zero_variance_groups(a.ledger)),
                         ensure_ascii=False, indent=2))
    else:
        p.error('需要 --hi 与 --candidate，或 --ledger')
