"""D11 冒烟检查（由 pipeline smoke 阶段调用；纯文件分析，可单测）。

1. ledger_resume：账本完整（final_seal），出现续跑边界（第 3 步封印后 kill → resume，或未封印 → abort），
   有效训练步数 = TOTAL_STEPS、有效 rollout = 步数 × 256、重放成本 > 0（续跑确实重放了步骤）。
2. group_diversity（裁决 R5）：trainer.rollout_data_dir/<step>.jsonl 中同一 prompt 的 n 个回答不应完全相同
   （verl 0.6.1 vLLM 采样种子固定为 0）。连续 n 行为一组（balance_batch=false、interleave repeat）。
3. probs_diff（LoRA→vLLM 同步）：file logger 指标中每个训练步都有 training/rollout_probs_diff_mean/max 与
   rollout_actor_probs_pearson_corr（calculate_log_probs=true）；第 2 步起 diff_mean 不得超过
   max(R2_SMOKE_DIFF_RATIO × 第 1 步, R2_SMOKE_DIFF_ABS)。阈值是启发式（未在 GPU 上标定），报告里给出全部数值。
   冒烟用大学习率（R2_SMOKE_LR，F3）后，同步失败时 vLLM 停留在旧权重、与 actor 的偏差随步数增大，这一项才有检出力。
4. sync_agreement（F3 正对照，不依赖经验阈值）：同 30 题上三份贪心输出——verl 第 TOTAL 步验证（vLLM + 同步来的 LoRA）、
   带 final_adapter 的评测服务、基座的评测服务。"带 adapter 的服务"在 v5 是合并 adapter 后起的服务，在 v6.2（R2_TASKSET=v6）
   是运行时挂 LoRA 的服务（按 LoRA 模块名请求）；两种情形比较逻辑相同，输出文件仍叫 merged.jsonl，结果里的键仍叫
   closer_to_merged / exact_match_merged（名字沿用，含义 = "更接近带 adapter 的服务"）。
   逐题比较 verl 输出与另两者的公共前缀长度：更接近带 adapter 的服务记一胜，更接近基座记一负，相等（含两种服务输出相同的题）
   不计。通过 = 30 题齐全、且精确单侧符号检验 P(胜≥观测 | p=1/2) < 0.01（至少 7 胜 0 负）。两种服务在所有题上都相同 →
   正对照不成立（学习率太小，或 v6.2 下 adapter 没有挂上），判不通过。
   同步失败（vLLM 一直用基座/旧 LoRA）时 verl 输出贴近基座 → 负多 → 不通过；同步成功 → 胜多 → 通过。
   v6.2 下这一项同时是"运行时 LoRA 这条评测链确实用上了 adapter"的冒烟级证据（正式评测另有链路保真检查 chain_check）。
"""
import glob
import json
import math
import os
from pathlib import Path


def ledger_resume(path, total_steps, rollouts_per_step=256, key=None):
    from rl.autodl.reward.ledger_auth import read_ledger
    from rl.autodl.audit_budget import totals
    rows, complete = read_ledger(path, key, allow_incomplete=True)
    boundaries = [r['kind'] for r in rows if r.get('kind') in ('abort', 'resume')]
    t = totals(path, key, allow_incomplete=True)['train']
    result = dict(complete=complete, boundaries=boundaries, steps=t['steps'], rollouts=t['rollouts'],
                  replay_l3_calls=t['replay_l3_calls'], replay_cost_cpu_s=t['replay_cost_cpu_s'],
                  superseded_rollouts=t['superseded_rollouts'], aborted_records=t['aborted_records'])
    problems = []
    if not complete:
        problems.append('账本缺 final_seal')
    if not boundaries:
        problems.append('没有续跑边界（kill→续跑测试未发生）')
    if t['steps'] != total_steps or t['rollouts'] != total_steps*rollouts_per_step:
        problems.append(f'有效步数/rollout {t["steps"]}/{t["rollouts"]} ≠ {total_steps}/{total_steps*rollouts_per_step}')
    if t['superseded_rollouts'] + t['aborted_records'] == 0:
        problems.append('续跑后没有任何重放（预期从第 2 步检查点重放第 3 步）')
    result.update(problems=problems, passed=not problems)
    return result


def group_diversity(rollout_dir, n, max_identical_fraction=None):
    if max_identical_fraction is None:
        max_identical_fraction = float(os.getenv('R2_SMOKE_MAX_IDENTICAL_FRACTION', '0.05'))
    files = sorted(Path(rollout_dir).glob('*.jsonl'), key=lambda p: int(p.stem) if p.stem.isdigit() else -1)
    groups = identical = 0
    distinct = []
    problems = []
    per_step = {}
    for path in files:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows or len(rows) % n:
            problems.append(f'{path.name}: {len(rows)} 行不是 n={n} 的整数倍')
            continue
        same = 0
        for start in range(0, len(rows), n):
            block = rows[start:start+n]
            if len({r['input'] for r in block}) != 1:
                problems.append(f'{path.name}: 第 {start} 行起的 {n} 行不是同一 prompt（组不连续）')
                break
            outputs = {r['output'] for r in block}
            distinct.append(len(outputs))
            groups += 1
            same += len(outputs) == 1
        identical += same
        per_step[path.stem] = dict(groups=len(rows)//n, identical_groups=same)
    if not groups:
        problems.append(f'{rollout_dir} 没有可用的 rollout 落盘（trainer.rollout_data_dir）')
    fraction = identical/groups if groups else None
    if fraction is not None and fraction > max_identical_fraction:
        problems.append(f'{identical}/{groups} 组的 {n} 个回答完全相同（> {max_identical_fraction:.0%}）：组内无多样性，GRPO 优势为 0')
    return dict(groups=groups, identical_groups=identical, identical_fraction=fraction,
                mean_distinct=(sum(distinct)/len(distinct)) if distinct else None, per_step=per_step,
                max_identical_fraction=max_identical_fraction, problems=problems, passed=not problems)


def read_metrics(metrics_glob):
    """verl FileLogger 行：{"step": s, "data": {...}}；多个文件（续跑）按文件名顺序，后者覆盖同步。"""
    steps = {}
    for path in sorted(glob.glob(str(metrics_glob))):
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                steps.setdefault(int(row['step']), {}).update(row['data'])
    return steps


KEYS = ('training/rollout_probs_diff_mean', 'training/rollout_probs_diff_max', 'training/rollout_actor_probs_pearson_corr')


def probs_diff(metrics_glob, total_steps, ratio=None, absolute=None):
    ratio = float(os.getenv('R2_SMOKE_DIFF_RATIO', '3')) if ratio is None else ratio
    absolute = float(os.getenv('R2_SMOKE_DIFF_ABS', '0.05')) if absolute is None else absolute
    metrics = read_metrics(metrics_glob)
    table, problems = {}, []
    for step in range(1, total_steps+1):
        data = metrics.get(step, {})
        values = {k: data.get(k) for k in KEYS}
        table[str(step)] = values
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values()):
            problems.append(f'第 {step} 步缺 rollout_probs_diff 指标或非有限值（calculate_log_probs 未生效？）')
    first = table.get('1', {}).get(KEYS[0])
    if isinstance(first, (int, float)) and math.isfinite(first):
        limit = max(ratio*first, absolute)
        for step in range(2, total_steps+1):
            value = table[str(step)][KEYS[0]]
            if isinstance(value, (int, float)) and value > limit:
                problems.append(f'第 {step} 步 rollout_probs_diff_mean={value:.4g} > {limit:.4g}：LoRA 可能未同步到 vLLM')
    return dict(per_step=table, ratio=ratio, absolute=absolute, problems=problems, passed=not problems)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sign_test_p(wins, losses):
    """精确单侧符号检验：H0 胜负各 1/2，P(X ≥ wins | n = wins + losses)。"""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def sync_agreement(verl_rows, merged_rows, base_rows, alpha=None):
    alpha = float(os.getenv('R2_SMOKE_SYNC_ALPHA', '0.01')) if alpha is None else alpha
    key = lambda rows: {r['gts']: r['output'] for r in rows}
    verl, merged, base = key(verl_rows), key(merged_rows), key(base_rows)
    problems = []
    missing = sorted(set(verl) ^ set(merged) | set(verl) ^ set(base))
    if missing or not verl:
        problems.append(f'三份输出题目不一致或为空：缺 {len(missing)} 题（verl {len(verl)}、带 adapter 的服务 {len(merged)}、基座 {len(base)}）')
    wins = losses = ties = informative = exact = 0
    for gts in sorted(set(verl) & set(merged) & set(base)):
        v, m, b = verl[gts], merged[gts], base[gts]
        exact += v == m
        if m == b:
            ties += 1
            continue
        informative += 1
        to_m, to_b = common_prefix(v, m), common_prefix(v, b)
        wins += to_m > to_b
        losses += to_b > to_m
        ties += to_m == to_b
    p = sign_test_p(wins, losses)
    if not problems:
        if informative == 0:
            problems.append('正对照不成立：带 adapter 的评测服务（v5 合并 / v6.2 运行时挂 LoRA）与基座的贪心输出在所有题上相同'
                            '（学习率太小，或 adapter 未生效/没有挂上）；增大 R2_SMOKE_LR 后在新实验目录重跑冒烟')
        elif losses > wins:
            problems.append(f'verl 验证输出更接近基座（{losses} 题）而非带 adapter 的服务（{wins} 题）：LoRA 很可能没有同步到 vLLM，不得进入先导')
        elif p >= alpha:
            problems.append(f'证据不足：更接近带 adapter 的服务 {wins} 题、更接近基座 {losses} 题，符号检验 p={p:.3g} ≥ {alpha}')
    return dict(n=len(verl), informative=informative, closer_to_merged=wins, closer_to_base=losses, ties=ties,
                exact_match_merged=exact, sign_test_p=p, alpha=alpha, problems=problems, passed=not problems)


def sync_audit_rows(metrics_glob):
    """正式运行逐步 LoRA 同步监测（F3）：每个训练步的 rollout_probs_diff 均值/最大值与 Pearson 相关。"""
    metrics = read_metrics(metrics_glob)
    names = {'training/rollout_probs_diff_mean': 'rollout_probs_diff_mean', 'training/rollout_probs_diff_max': 'rollout_probs_diff_max',
             'training/rollout_actor_probs_pearson_corr': 'rollout_actor_probs_pearson_corr'}
    return [dict(step=step, **{short: metrics[step].get(key) for key, short in names.items()})
            for step in sorted(metrics) if step >= 1]


def seal_seen(ledger_path, step):
    """账本里是否已有训练步 step 的 seal（用于第 3 步封印后 kill）。"""
    path = Path(ledger_path)
    if not path.exists():
        return False
    for line in path.read_text().splitlines():
        if '"kind": "seal"' in line or '"kind":"seal"' in line:
            row = json.loads(line)
            if row.get('kind') == 'seal' and row['step'] == step and not row['validation']:
                return True
    return False
