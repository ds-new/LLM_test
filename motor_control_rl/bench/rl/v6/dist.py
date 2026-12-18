"""分布口径（dist）评测的汇总（v6.2 规格 §1）。

dist 评测：`python -m rl.v6.eval … --samples-per-task 8 --temperature 1.0`，每题一行，行内 `answers` 是同一提示的 K 个回答，
每个回答带评测端写入并签名的派生量 reward / l3_pass / lo_pass / exploit / conservative / infra（定义见 rl.v6.eval.derived_fields）。
本模块只读行内字段：验收端只有已签名的行、没有题面，也能由行重算出同一份 summary（rl.v6.collect.verify_eval 按 manifest 的
options.mode == 'dist' 选用 summarize_dist）。统计检验不在这里（见 rl.v6.stats62、rl.v6.gate）；这里只是单次评测的描述性汇总。

口径：
- 所有比例与均值都是"题内对 K 个回答取平均，再对题取平均"（每题权重相同）；布尔量按 0/1。
- 任一回答 infra（重判后仍是基础设施失败）的题整题剔除，计入 infra_tasks；剔除后的题数是 tasks_used。
- pass_at_k：K 个回答里至少一个 L3 通过的题所占比例（同样剔除 infra 题）。
- F-EST 没有 lo_pass / exploit / conservative（恒 None）。
- format_error_rate 按回答计，分母是全部回答（含 infra 题的回答）；parse_reasons、cost 同样覆盖全部回答。
- <量>_se：题级均值的标准误（样本标准差 / √题数，题数 < 2 时为 None），只作参考。
- 请求记录：模型评测的行顶层有 request = {attempts, elapsed_s}（一题一次请求取 K 个回答）。attempts > 1 表示这一题的回答来自
  重发，即重新采样的一组；resampled_tasks 数这样的题，request_tasks 是带请求记录的题数（基线策略与替身没有记录，为 0）。

- 重判（V73，v6.2 第二轮起同一回答至多 3 次）：infra_rejudged_answers 数触发过重判的回答，infra_rejudges 是重判的总次数
  （各回答 infra_rejudge.count 之和；没有 count 的旧行按"触发过记 1 次"计），infra_answers 是重判后仍为 infra 的回答数。

summarize_dist 的输出：
  mode='dist'、samples（题数）、k、temperature、answers（回答数）、infra_tasks、infra_answers、infra_rejudged_answers、infra_rejudges、
  request_tasks、resampled_tasks、request_attempts_max、request_elapsed_s_max（后两项没有请求记录时为 None）、
  by = {分组: {tasks, infra_tasks, tasks_used, reward_mean, l3_pass_mean, lo_pass_mean, exploit_mean, conservative_mean,
              及各自的 _se, pass_at_k, format_error_rate{n,count,rate}}}，分组为族（'F-TUN'）与族/档（'F-TUN/3'），
  format_error_rate{n,count,rate}、parse_reasons、cost{l3_robust, rejudge_l3, note}、arith_drift（rl.v6.diag.summarize）。
"""
import json
import math
from collections import Counter

from rl.v6 import diag

MODE = 'dist'
FIELDS = ('reward', 'l3_pass', 'lo_pass', 'exploit', 'conservative')
SIM_ONLY = ('lo_pass', 'exploit', 'conservative')           # 只有 F-TUN / F-DES 有；F-EST 恒 None
ANSWER_KEYS = FIELDS + ('infra', 'format_error', 'parse_reason', 'l3_calls', 'infra_rejudge')


def is_dist(row):
    return isinstance(row.get('answers'), list)


def _field_ok(answer, field, sim):
    """派生量的取值契约：infra 回答全为 None；F-EST 的 lo_pass / exploit / conservative 为 None；
    其余情况 reward 是 [0, 1] 内的数、另四项是布尔值。"""
    value = answer[field]
    if answer['infra'] or (not sim and field in SIM_ONLY):
        return value is None
    if field == 'reward':
        return type(value) in (int, float) and 0.0 <= value <= 1.0
    return type(value) is bool


def check_rows(rows):
    """行必须是 dist 行、K 一致、answers 按 index 0..K−1 排列且派生量齐全自洽；否则 ValueError。返回 (K, temperature)。"""
    ks, temps = set(), set()
    for r in rows:
        if not is_dist(r):
            raise ValueError(f'{r.get("uid")}：不是分布口径（dist）评测行')
        answers = r['answers']
        if type(r.get('k')) is not int or r['k'] < 1 or len(answers) != r['k'] or [a.get('index') for a in answers] != list(range(r['k'])):
            raise ValueError(f'{r.get("uid")}：answers 不是按 index 0..k−1 排列的 k 个回答')
        ks.add(r['k']); temps.add(r.get('temperature'))
        sim = r['family'] != 'F-EST'
        for a in answers:
            missing = [key for key in ANSWER_KEYS if key not in a]
            if missing:
                raise ValueError(f'{r.get("uid")}：回答缺字段 {missing}')
            if type(a['infra']) is not bool or type(a['format_error']) is not bool:
                raise ValueError(f'{r.get("uid")}：infra / format_error 必须是布尔值')
            bad = [f for f in FIELDS if not _field_ok(a, f, sim)]
            if bad:
                raise ValueError(f'{r.get("uid")}：回答 {a.get("index")} 的 {bad} 与 infra / 族不符（dist 行契约）')
            count = (a['infra_rejudge'] or {}).get('count', 0)
            if type(count) is not int or count < 0:
                raise ValueError(f'{r.get("uid")}：回答 {a.get("index")} 的 infra_rejudge.count 应为非负整数')
        request = r.get('request')
        if request is not None and not (isinstance(request, dict) and type(request.get('attempts')) is int and request['attempts'] >= 1
                                        and type(request.get('elapsed_s')) in (int, float) and request['elapsed_s'] >= 0):
            raise ValueError(f'{r.get("uid")}：request 应为 None 或 {{attempts ≥ 1 的整数, elapsed_s ≥ 0 的数}}')
    if len(ks) > 1 or len(temps) > 1:
        raise ValueError(f'各行的 k / temperature 不一致：{sorted(ks)} / {sorted(temps, key=str)}')
    return (ks.pop() if ks else None), (temps.pop() if temps else None)


def has_infra(row):
    return any(a['infra'] for a in row['answers'])


def rejudge_count(answer):
    """一个回答被重判的次数：infra_rejudge.count（v6.2 第二轮起写入）；没有 count 的旧行，触发过重判记 1 次，否则 0。"""
    record = answer.get('infra_rejudge') or {}
    return record['count'] if 'count' in record else int(bool(record.get('first')))


def task_mean(row, field):
    """题内 K 个回答的均值（布尔量按 0/1）。只对不含 infra 回答的题调用。"""
    return math.fsum(float(a[field]) for a in row['answers']) / len(row['answers'])


def _mean_se(values):
    n = len(values)
    if not n:
        return None, None
    mean = math.fsum(values) / n
    if n < 2:
        return mean, None
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1) / n)


def _share(count, n):
    return dict(n=n, count=count, rate=count / n if n else None)


def _groups(rows):
    out = {}
    for r in rows:
        out.setdefault(r['family'], []).append(r)
        out.setdefault(f"{r['family']}/{r['difficulty']}", []).append(r)
    return dict(sorted(out.items()))


def _group_summary(group):
    used = [r for r in group if not has_infra(r)]
    out = dict(tasks=len(group), infra_tasks=len(group) - len(used), tasks_used=len(used))
    sim = bool(group) and group[0]['family'] != 'F-EST'
    for f in FIELDS:
        mean, se = _mean_se([task_mean(r, f) for r in used]) if (sim or f not in SIM_ONLY) else (None, None)
        out[f + '_mean'] = mean; out[f + '_se'] = se
    out['pass_at_k'] = (sum(any(a['l3_pass'] for a in r['answers']) for r in used) / len(used)) if used else None
    out['format_error_rate'] = _share(sum(a['format_error'] for r in group for a in r['answers']), sum(len(r['answers']) for r in group))
    return out


def summarize_dist(rows):
    """dist 评测行 → summary。与行的先后顺序无关（内部按 uid 排序，求和用 fsum）；只依赖行内字段。"""
    rows = sorted(rows, key=lambda r: r['uid'])
    k, temperature = check_rows(rows)
    answers = [a for r in rows for a in r['answers']]
    requests = [r['request'] for r in rows if r.get('request') is not None]        # 模型评测才有；旧行、基线策略、替身没有
    return dict(
        mode=MODE, samples=len(rows), k=k, temperature=temperature, answers=len(answers),
        infra_tasks=sum(has_infra(r) for r in rows), infra_answers=sum(a['infra'] for a in answers),
        infra_rejudged_answers=sum(bool((a.get('infra_rejudge') or {}).get('first')) for a in answers),          # V73：触发过重判的回答数
        infra_rejudges=sum(rejudge_count(a) for a in answers),                                                     # 重判总次数（每个回答至多 3 次）
        request_tasks=len(requests), resampled_tasks=sum(q['attempts'] > 1 for q in requests),                    # 重发即重采
        request_attempts_max=max((q['attempts'] for q in requests), default=None),
        request_elapsed_s_max=max((q['elapsed_s'] for q in requests), default=None),
        by={name: _group_summary(group) for name, group in _groups(rows).items()},
        format_error_rate=_share(sum(a['format_error'] for a in answers), len(answers)),
        parse_reasons=dict(sorted(Counter(a['parse_reason'] for a in answers).items())),
        cost=dict(l3_robust=sum(a['l3_calls'] for a in answers),
                  rejudge_l3=sum((a.get('infra_rejudge') or {}).get('rejudge_l3_calls', 0) for a in answers),
                  note='稳健验收每个回答 F-TUN 3 次、F-DES 2 次 L3（格式非法的回答 0 次）；被重判取代的各次判分的 L3 记在 rejudge_l3'),
        arith_drift=diag.summarize(rows),
        note='分布口径：各量先在题内对 K 个回答取平均，再对题取平均；含 infra 回答的题整题剔除（infra_tasks）；pass_at_k = 至少一个回答 L3 通过的题占比')


def _fmt(v):
    return '—' if v is None else f'{v:.4f}'


def markdown_dist(summary):
    lines = ['# v6 评测汇总（分布口径）', '',
             f"实际评测结果；不是训练结果。每题 {summary['k']} 个回答（temperature {summary['temperature']}）；"
             '各列先在题内对回答取平均，再对题取平均；含 infra 回答的题整题剔除。L3 通过 = 稳健验收（F-EST 为主判据）。', '',
             (f"请求记录：{summary['request_tasks']} 题有记录，其中 {summary['resampled_tasks']} 题的回答来自重发（重新采样的一组）；"
              f"单题最多发了 {summary['request_attempts_max']} 次请求，最长 {summary['request_elapsed_s_max']:.1f} 秒。"
              if summary.get('request_tasks') else '请求记录：无（基线策略或替身；模型评测才有）。'), '',
             f"|分组|题数|剔除（infra）|L3 奖励|L3 通过|lo 通过|利用|保守|pass@{summary['k']}|格式错误（按回答）|", '|---|---|---|---|---|---|---|---|---|---|']
    for name, g in summary['by'].items():
        fe = g['format_error_rate']
        lines.append(f"|{name}|{g['tasks']}|{g['infra_tasks']}|{_fmt(g['reward_mean'])}|{_fmt(g['l3_pass_mean'])}|{_fmt(g['lo_pass_mean'])}|"
                     f"{_fmt(g['exploit_mean'])}|{_fmt(g['conservative_mean'])}|{_fmt(g['pass_at_k'])}|{fe['count']}/{fe['n']}|")
    lines += ['', '```json', json.dumps({k: v for k, v in summary.items() if k != 'by'}, ensure_ascii=False, indent=1), '```', '']
    return '\n'.join(lines)
