"""奖励账本 schema v2（S3）。

与 v1（rl/autodl/reward/ledger_auth.py）共用签名链、封印、abort/resume 与审计逻辑；只是记录行的字段与类型不同。
v2 记录行带 `schema = "v2"`，ledger_auth.validate 见到它就转到这里校验（共享代码只加这一个钩子）；v1 行照旧。
同一账本文件不得混写 v1 与 v2 记录（validate_mixed 在读取后检查）。

v2 相对 v1：
- reward：[0,1] 内有限浮点（v1 为 0/1 整数）——奖励 = (1+u/(|u|+c))/2（V63；合法且有 u 时在 (0,1) 内，u 无定义记 0，见 rl/v6/reward.py）；
- 新增 taskset（"r2m1-v6"）、lo_level（本运行的低保真级，V45/V46）、margin、u_min（未经 tanh 的裕量，无定义为 null）、
  theta0_rad（单角度 L3 的初始角；L1/L1h/主判据为 0.0；稳健 L3 为 null）、l3_kind（single/robust/none）、
  binding、failure_reasons（判分原因，排序去重）；
- level 允许 L1、L1h、L2、L2h、L3、main。
"""
import math

V1_FIELDS = {'step', 'uid', 'group_id', 'sample_index', 'family', 'condition', 'validation', 'level', 'passed', 'reward',
             'status', 'infra_failure', 'attempt', 'parse_reason', 'l3_calls', 'cost_cpu_s',
             'scheduled_l3_fraction', 'run_id', 'training_seed'}
V2_EXTRA = {'schema', 'taskset', 'lo_level', 'margin', 'u_min', 'theta0_rad', 'l3_kind', 'binding', 'failure_reasons'}
FIELDS = V1_FIELDS | V2_EXTRA
from rl.v6.fidelity import ledger_levels, reward_lo_levels   # V58：级别名从说明表派生（加级别不改账本/奖励逻辑）
LEVELS = ledger_levels()
LO_LEVELS = reward_lo_levels()
CONDITIONS = ('C-hi', 'C-lo', 'C-mf-rand', 'C-mf-topk', 'C-lo-KL')  # v6.4 A1-b（H23）：C-lo-KL = C-lo 的奖励与提示，只在 actor 上加对 π_SFT 的 KL 损失
STATUSES = ('ok', 'rejected_input', 'physical_failure', 'infra_failure')
L3_KINDS = ('single', 'robust', 'none')


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_row(row, chain=frozenset(), signed=True):
    if set(row) != FIELDS | (set(chain) if signed else set()):
        raise ValueError('账本 v2 schema 字段不符')
    if row['schema'] != 'v2' or row['taskset'] != 'r2m1-v6':
        raise ValueError('账本 v2 版本字段不符')
    for f in ('step', 'sample_index', 'attempt', 'l3_calls', 'training_seed') + (('l3_calls_total', 'sequence') if signed else ()):
        if type(row[f]) is not int or row[f] < 0:
            raise ValueError('账本非负整数不符: ' + f)
    for f in ('cost_cpu_s',) + (('cost_cpu_s_total',) if signed else ()):
        if not _finite(row[f]) or row[f] < 0:
            raise ValueError('账本有限非负成本不符')
    for f in ('validation', 'infra_failure', 'passed'):
        if type(row[f]) is not bool:
            raise ValueError('账本布尔字段不符')
    for f in ('uid', 'group_id', 'status', 'parse_reason', 'run_id'):
        if not isinstance(row[f], str) or not row[f]:
            raise ValueError('账本身份字段不符')
    if (row['condition'] not in CONDITIONS or row['level'] not in ledger_levels() or row['family'] not in ('F-TUN', 'F-DES', 'F-EST')
            or row['lo_level'] not in reward_lo_levels() or row['l3_kind'] not in L3_KINDS or row['status'] not in STATUSES):
        raise ValueError('账本枚举字段不符')
    if type(row['reward']) is not float or not 0.0 <= row['reward'] <= 1.0:
        raise ValueError('账本 v2 奖励须为 [0,1] 内浮点')
    if not _finite(row['margin']) or not -1.0 <= row['margin'] <= 1.0:
        raise ValueError('账本 margin 不符')
    if row['u_min'] is not None and not _finite(row['u_min']):
        raise ValueError('账本 u_min 不符')
    if row['theta0_rad'] is not None and not _finite(row['theta0_rad']):
        raise ValueError('账本 theta0 不符')
    if row['binding'] is not None and not isinstance(row['binding'], str):
        raise ValueError('账本 binding 不符')
    fr = row['failure_reasons']
    if type(fr) is not list or not all(isinstance(x, str) for x in fr) or fr != sorted(set(fr)):
        raise ValueError('账本 failure_reasons 须为排序去重的字符串列表')
    # 族与级别、角度、L3 计数的一致性
    if (row['family'] == 'F-EST') != (row['level'] == 'main') or (row['level'] == 'main' and row['l3_calls']):
        raise ValueError('F-EST 只按主判据判分（level=main，零仿真）')
    if row['level'] != 'L3' and (row['l3_calls'] or row['l3_kind'] != 'none'):
        raise ValueError('非 L3 记录不得有 L3 调用')
    if row['level'] == 'L3' and row['l3_kind'] == 'none':
        raise ValueError('L3 记录须标明 single/robust')
    if row['l3_kind'] == 'robust' and row['theta0_rad'] is not None:
        raise ValueError('稳健记录不记单一初始角')
    if row['l3_kind'] == 'robust' and not row['validation']:
        raise ValueError('训练奖励只用单角度 L3（V41）；稳健 L3 只出现在验证批')
    fraction = row['scheduled_l3_fraction']
    if fraction is not None and (not _finite(fraction) or not 0 <= fraction <= 1):
        raise ValueError('账本比例不符')
    if row['passed'] and row['reward'] < 0.5:
        raise ValueError('通过的记录奖励不应低于 0.5（V63 r=(1+u/(|u|+c))/2，passed ⇒ u ≥ 0）')


def validate_mixed(rows):
    """同一账本不得混写 v1 与 v2 记录（控制行除外）。"""
    kinds = {r.get('schema', 'v1') for r in rows if 'kind' not in r}
    if len(kinds) > 1:
        raise ValueError('账本混写 v1 与 v2 记录')
    return kinds.pop() if kinds else None
