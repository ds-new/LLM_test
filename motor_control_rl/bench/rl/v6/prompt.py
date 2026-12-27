"""提示 v6（S2）：按条件如实描述训练奖励所用的保真级（V7、V35、V41）；不改 public 的任何字符（V33）。

- 三种模板 r2-single-turn-v6-{hi,lo,mf}：C-hi → hi；C-lo → lo；C-mf-rand / C-mf-topk → mf（两者同一文本，不写选择规则，
  避免提示成为两条件间的混杂）。
- 系统消息 = 角色 + 最终评测口径（各条件相同）+ 本条件的训练奖励说明 + L3 控制器细节（沿用 v3.1 的 L3_DETAILS）
  + 低保真级说明（lo/mf，取自 rl.v6.fidelity 的说明表，不在本文件写死常数）。
- 用户消息 = public JSON 全文（与 v3.1 相同的序列化：sort_keys、ensure_ascii=False、allow_nan=False）+ 作答格式。
  public 原样嵌入：hidden.public_sha256 覆盖整个 public（规格 §1.2.8），改动任何字符都会使判分记 infra_failure。
- 评测时各条件用自己的训练提示，基座在三种提示下各评一次（V35）。
"""
import json

from rl.harness.prompt import L3_DETAILS, render_prompt as _render_v5
from rl.v6 import fidelity

VARIANT_OF = {'C-hi': 'hi', 'C-lo': 'lo', 'C-mf-rand': 'mf', 'C-mf-topk': 'mf', 'C-lo-KL': 'lo'}   # v6.4 A1-b：C-lo-KL 用 C-lo 的提示
VARIANTS = ('hi', 'lo', 'mf')
MAX_SUBMISSION_BYTES = 4096      # V33/V41：json 代码块内容（UTF-8）上限；与 rl.v6.parse 同源


def template_version(variant):
    if variant not in VARIANTS:
        raise ValueError('非法提示变体 ' + str(variant))
    return f'r2-single-turn-v6-{variant}'


ACCEPTANCE = (
    '最终评测（所有训练条件相同）一律用 L3：F-TUN 在题面 robust_acceptance 列出的每个初始转子角各仿真一次，'
    '以各角单角度裕量 u 的算术平均判定（平均 ≥ 0 为通过，任一角物理失效/缺指标即不通过）；F-DES 在初始角 0 做双点判定；'
    'F-EST 与真值比较（不仿真）。')

REWARD_SCALE = ('奖励 = (1 + u/(|u|+c))/2：u 为题面 margin 公式中取 tanh 之前的裕量（按奖励所用的保真级计算，各级同一公式），'
                'c 为题面 margin.scale_c；与 M = tanh(u/c) 同号同序，但不饱和。F-DES 因低点电压 < 10 V 或边界估计失败而不通过时取 '
                'u = −1/guard.relative_voltage。F-EST 的 u 按与真值的相对误差计算，不仿真。格式错误、非法输入、物理失效（F-DES 指提交电压处）、缺指标记 0 分。')

def reward_text(variant, lo=None):
    hi = fidelity.describe(fidelity.HI_LEVEL)['name']
    if variant == 'hi':
        return (f'本训练条件：验收按 L3，奖励按 L3。F-TUN、F-DES 的训练奖励由 {hi} 计算；训练期每个回答只在 robust_acceptance 的一个初始角下仿真一次'
                '（角度由可信端按样本身份确定性地取 robust_acceptance 中的一个，F-DES 恒为 0；这是训练奖励显式选的角，'
                '与题面"单角度 L3 初始角为 0"的默认约定不矛盾）。' + REWARD_SCALE)
    lo = fidelity.lo_level(lo)
    info = fidelity.describe(lo)
    if variant == 'lo':
        head = (f'本训练条件：验收按 L3，奖励按 {info["short"]}。F-TUN、F-DES 的训练奖励由 {info["name"]} 计算，不是 L3；'
                '最终评测仍按 L3（见上）。')
    elif variant == 'mf':
        head = (f'本训练条件：验收按 L3，奖励主要按 {info["short"]}。F-TUN、F-DES 的训练奖励主要由 {info["name"]} 计算；'
                '每组回答中有一部分改用 L3（单个初始角，按样本身份取 robust_acceptance 中的一个）重新计算，'
                '这些回答以 L3 结果为奖励。最终评测按 L3（见上）。')
    else:
        raise ValueError('非法提示变体 ' + str(variant))
    return head + REWARD_SCALE + '\n' + info['description']


def system_text(variant, lo=None):
    return (f'模板 {template_version(variant)}。你是电机驱动工程师。依据公开题面求解；提交必须满足题面字段和数值闭区间。\n'
            + ACCEPTANCE + '\n' + reward_text(variant, lo) + '\n' + L3_DETAILS)


OUTPUT_RULES_V6_EXTRA = f'json 代码块内容不得超过 {MAX_SUBMISSION_BYTES} 字节（UTF-8），超过判格式错误（零分）。'


def render_prompt(public, condition, lo=None):
    """public → 消息列表。public 的检查（不得含 hidden/种子类键）与 JSON 序列化沿用 v3.1 的 render_prompt。"""
    if condition not in VARIANT_OF:
        raise ValueError('未知条件 ' + str(condition))
    variant = VARIANT_OF[condition]
    v5 = _render_v5(public)                      # 同一检查、同一序列化；只换系统消息与追加一句格式说明
    user = v5[1]['content'] + OUTPUT_RULES_V6_EXTRA
    return [{'role': 'system', 'content': system_text(variant, lo)}, {'role': 'user', 'content': user}]


USER_PREFIX = '公开题面 JSON 全文：\n'


def public_from_prompt(messages):
    """从用户消息中取回 public（测试与隔离核对用）：返回 (解析后的 public, 原始 JSON 文本)。"""
    content = messages[1]['content']
    if not content.startswith(USER_PREFIX):
        raise ValueError('用户消息格式不符')
    text = content[len(USER_PREFIX):].split('\n', 1)[0]
    return json.loads(text), text
