"""比较真实日志调用预算；验证费用单列，不把抽样比例当实际成本比。

D9：rollout 身份 = (validation, step, 可信任务引用 uid, sample_index)，不使用 verl 每步随机的 group_id。
同一身份在续跑中被重放时取最后一次已封印的结果为"有效"结果；被 abort 关闭的记录、被后续重放取代的记录
照样计入实际花费（*_all），差额单独报告为重放成本（replay_*）。
D8：L3 调用按实际账本记录计，并按任务族报告。
裁决 R1：逐步、按族输出实际 L3 比例（by_step / actual_l3_ratio_by_step_family；键为字符串步数，JSON 往返不变）。
D12：validation_curve() 给出每个验证步按族的 L1 与 L3（EST 为主判据）通过率。
"""
import argparse
import json
import math
from pathlib import Path

FAMILIES = ('F-TUN', 'F-DES', 'F-EST')


def validate_cost(r):
    for name in ('l3_calls',):
        if type(r[name]) is not int or r[name] < 0:
            raise ValueError('非法调用数 '+name)
    value = r['cost_cpu_s']
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('非法 CPU 成本')


def _empty():
    return dict(l3_calls=0, cost_cpu_s=0., infra_failures=0, infra_final_failures=0, steps=0, rollouts=0, task_exposures={},
                l3_calls_all=0, cost_cpu_s_all=0., replay_l3_calls=0, replay_cost_cpu_s=0.,
                aborted_records=0, superseded_rollouts=0, by_step={},
                by_family={f: dict(l3_calls=0, l3_calls_all=0, rollouts=0, cost_cpu_s=0.) for f in FAMILIES})


def totals(path, key=None, allow_incomplete=False):
    from rl.autodl.reward.ledger_auth import read_ledger, rollout_identity, annotated_blocks
    rows, _ = read_ledger(path, key, allow_incomplete)
    result = {name: _empty() for name in ('train', 'validation')}
    effective = {}      # 身份 -> 最后一个已封印块的序号
    occurrences = {}    # 身份 -> 出现过的已封印块数
    blocks = annotated_blocks(rows)
    for index, (status, records) in enumerate(blocks):
        for r in records:
            validate_cost(r)
            x = result['validation' if r['validation'] else 'train']
            x['l3_calls_all'] += r['l3_calls']; x['cost_cpu_s_all'] += r['cost_cpu_s']
            x['by_family'][r['family']]['l3_calls_all'] += r['l3_calls']
            if status != 'sealed':
                x['aborted_records'] += 1
                continue
            ident = rollout_identity(r)
            if effective.get(ident) != index:
                occurrences[ident] = occurrences.get(ident, 0) + 1
            effective[ident] = index
    steps = {name: set() for name in result}
    for index, (status, records) in enumerate(blocks):
        if status != 'sealed':
            continue
        for r in records:
            ident = rollout_identity(r)
            if effective[ident] != index:
                continue
            name = 'validation' if r['validation'] else 'train'
            x = result[name]
            x['l3_calls'] += r['l3_calls']; x['cost_cpu_s'] += r['cost_cpu_s']
            x['infra_failures'] += int(r['infra_failure'])
            x['infra_final_failures'] += int(r['infra_failure'] and r['attempt'] == 1)
            family = x['by_family'][r['family']]
            family['l3_calls'] += r['l3_calls']; family['cost_cpu_s'] += r['cost_cpu_s']
            per_step = x['by_step'].setdefault(str(r['step']), {f: 0 for f in FAMILIES})
            per_step[r['family']] += r['l3_calls']
            steps[name].add(r['step'])
    for ident, index in effective.items():
        validation, step, uid, sample_index = ident
        x = result['validation' if validation else 'train']
        x['rollouts'] += 1
        x['task_exposures'][uid] = x['task_exposures'].get(uid, 0) + 1
        x['superseded_rollouts'] += occurrences[ident] - 1
    for index, (status, records) in enumerate(blocks):
        if status != 'sealed':
            continue
        seen = set()
        for r in records:
            ident = rollout_identity(r)
            if effective[ident] == index and ident not in seen:
                seen.add(ident)
                result['validation' if r['validation'] else 'train']['by_family'][r['family']]['rollouts'] += 1
    for name, x in result.items():
        x['steps'] = len(steps[name])
        x['replay_l3_calls'] = x['l3_calls_all'] - x['l3_calls']
        x['replay_cost_cpu_s'] = x['cost_cpu_s_all'] - x['cost_cpu_s']
    return result


def compare(hi, candidate):
    def ratio(a, b):
        return a/b if b else None
    h, c = hi['train'], candidate['train']
    comparable = all(h[k] == c[k] for k in ('steps', 'rollouts', 'task_exposures'))
    by_step = {step: {f: ratio(c['by_step'].get(step, {}).get(f, 0), calls[f]) for f in FAMILIES}
               for step, calls in sorted(h['by_step'].items(), key=lambda kv: int(kv[0]))}
    return dict(hi=hi, candidate=candidate, comparable=comparable,
                actual_l3_ratio=ratio(c['l3_calls'], h['l3_calls']),
                actual_l3_ratio_including_replays=ratio(c['l3_calls_all'], h['l3_calls_all']),
                actual_l3_ratio_by_family={f: ratio(c['by_family'][f]['l3_calls'], h['by_family'][f]['l3_calls'])
                                           for f in FAMILIES},
                actual_l3_ratio_by_step_family=by_step)


def validation_curve(path, key=None, allow_incomplete=True):
    """D12：每个验证步（取每个身份最后一个已封印块）按族、按判分级的通过数/样本数。键为字符串步数。"""
    from rl.autodl.reward.ledger_auth import read_ledger, rollout_identity, annotated_blocks
    rows, _ = read_ledger(path, key, allow_incomplete)
    latest = {}
    for status, records in annotated_blocks(rows):
        if status != 'sealed':
            continue
        for r in records:
            if r['validation']:
                # 按账本顺序覆盖：同块内后一次尝试、后一个已封印块（续跑重放）分别取代前者。
                latest[rollout_identity(r) + (r['level'],)] = r
    curve = {}
    for (validation, step, uid, sample_index, level), r in sorted(latest.items(), key=lambda kv: kv[0][1]):
        cell = curve.setdefault(str(step), {}).setdefault(r['family'], {}).setdefault(level, dict(n=0, passed=0))
        cell['n'] += 1; cell['passed'] += int(r['passed'] and not r['infra_failure'])
    for families in curve.values():
        for levels in families.values():
            for cell in levels.values():
                cell['rate'] = cell['passed']/cell['n']
    return curve


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--hi')
    p.add_argument('--candidate')
    p.add_argument('--validation-curve', help='打印该账本的验证 L1/L3 曲线（D12）')
    a = p.parse_args()
    if a.validation_curve:
        print(json.dumps(validation_curve(a.validation_curve), indent=2, ensure_ascii=False))
    else:
        if not (a.hi and a.candidate):
            p.error('需要 --hi 与 --candidate')
        hi, candidate = totals(a.hi), totals(a.candidate)
        print(json.dumps(compare(hi, candidate), indent=2))
