"""R21 演算漂移诊断（v6.2）：回答正文里自报的倍率 / 裕量系数，与提交的 JSON 对不对得上。

只读公开题面（public）、回答原文和已解析的提交；不仿真、不读 hidden。只报告：不进奖励、不进任何判据、不影响判分。
评测（rl.v6.eval）把每个回答的诊断写进已签名的行（旧口径行放顶层 `diag`，dist 行放每个 answer 的 `diag`），
汇总 `summarize(rows)` 只依赖行内字段，验收端没有题面也能重算。

单一入口 `answer_diag(public, family, raw_text, parsed)`，返回固定 5 个键的 dict（见 KEYS）：
- `stated`                F-TUN：正文自报倍率 [a_kp, a_ki, a_st, a_wc]（小数，100% 记 1.0）；其余族 None。
- `stated_k`              F-DES：正文自报裕量系数 k（小数）；其余族 None。
- `dev_json_vs_stated`    提交的 JSON 相对"教科书公式 × 自报倍率"的偏差：
                          F-TUN = 7 个增益相对 rl.v6.controls.xf(public, stated)['gains']（含裁剪到 gain_bounds）的最大相对偏差；
                          F-DES = |提交的 vdc_v / (v0·k) − 1|，v0 = tasks.generators_v6.baselines.classical(public)['vdc_v']。
- `dev_json_vs_classical` F-TUN：7 个增益相对教科书解（倍率全 1，同样裁剪）的最大相对偏差；其余族 None。
- `effective_margin`      F-DES：提交的 vdc_v / v0（有效裕量。R21：F-DES 的分析用它，不用自报的 k）；其余族 None。
F-EST 全部 None。解析不到的项为 None；任何异常都不上抛（诊断不能让一次评测失败），返回值里不会出现 NaN / 无穷大（行要签名落盘）。

解析规则与 SFT v3 验收脚本（accept_v3.py 的 mults / kdes）和 E6 的 mult_view.py 用同一组正则，取正文里的第一处匹配：
- F-TUN：`kp=<数>%，ki=<数>%，st=<数>%，wc=<数>%`（全角或半角逗号，逗号后可有空白；整数或小数百分数）。
  只认百分数写法；accept_v3.mults 里给 v2 旧格式留的"不带 % 的小数"回退这里不要（规格 §3 只列百分数）。
- F-DES：`vdc_v=<数>*<数>%=`（演算末行）。
"提交的 7 个增益"按判分器的口径取：提交里没写的键用 public.default_gains 补（verifiers/generated_v6/tun.py 同样处理），
补完仍缺键或有非有限数时 dev 记 None。期望值为 0（自报倍率 0%）时：提交也为 0 记偏差 0，否则记 DEV_CAP；偏差超过 DEV_CAP 一律记 DEV_CAP。
"""
import math
import re

KEYS = ('stated', 'stated_k', 'dev_json_vs_stated', 'dev_json_vs_classical', 'effective_margin')
MULTIPLIERS = ('kp', 'ki', 'st', 'wc')                     # stated 的四项依次是 a_kp、a_ki、a_st、a_wc（controls.xf 的参数顺序）
DEV_CAP = 1e12                                             # 相对偏差的封顶值（溢出与"期望为 0"都落到这里）
DEV_THRESHOLDS = (('dev_gt_0_5pct', 0.005), ('dev_gt_2pct', 0.02))    # 汇总里"偏差 > 0.5% / > 2%"两条线（严格大于）

PCT = re.compile(r'kp=([0-9.]+)%[\uff0c,]\s*ki=([0-9.]+)%[\uff0c,]\s*st=([0-9.]+)%[\uff0c,]\s*wc=([0-9.]+)%')
KDES = re.compile(r'vdc_v=[0-9.]+\*([0-9.]+)%=')


def empty():
    """全 None 的诊断（F-EST、解析不到、出异常时的返回值）。"""
    return dict.fromkeys(KEYS)


def _number(value):
    """有限的 int / float（bool 不算）→ float；其余 → None。"""
    if type(value) not in (int, float):
        return None
    try:
        value = float(value)
    except OverflowError:                                  # 超大整数
        return None
    return value if math.isfinite(value) else None


def _percent(text):
    """'72' / '72.5' → 0.72 / 0.725；写法不是一个数（如 '1.2.3'、'.'）或数值非有限 → None。"""
    try:
        value = float(text) / 100.0
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def stated_multipliers(text):
    """F-TUN：正文第一处 `kp=..%，ki=..%，st=..%，wc=..%` → [a_kp, a_ki, a_st, a_wc]；找不到或任一项不是有限数 → None。"""
    match = PCT.search(text) if isinstance(text, str) else None
    if match is None:
        return None
    values = [_percent(x) for x in match.groups()]
    return None if any(v is None for v in values) else values


def stated_margin(text):
    """F-DES：正文第一处 `vdc_v=<v0>*<k>%=` 里的 k（小数）；找不到 → None。"""
    match = KDES.search(text) if isinstance(text, str) else None
    return None if match is None else _percent(match.group(1))


def _relative(value, expected):
    """|value / expected − 1|，封顶 DEV_CAP。expected 为 0：value 也为 0 → 0，否则 → DEV_CAP。"""
    if expected == 0:
        return 0.0 if value == 0 else DEV_CAP
    deviation = abs(value / expected - 1.0)
    return deviation if deviation <= DEV_CAP else DEV_CAP          # 无穷大 / NaN 的比较为假，同样落到封顶值


def submitted_gains(public, parsed):
    """F-TUN 生效的 7 个增益：提交里的 gains，缺的键用 public.default_gains 补（与判分器相同）；取不全或含非有限数 → None。"""
    from rl.v6.controls import GAINS
    if not isinstance(parsed, dict) or not isinstance(parsed.get('gains'), dict):
        return None
    default = public.get('default_gains')
    merged = {**(default if isinstance(default, dict) else {}), **parsed['gains']}
    values = {k: _number(merged.get(k)) for k in GAINS}
    return None if any(v is None for v in values.values()) else values


def _max_deviation(gains, expected):
    return max(_relative(gains[k], float(expected[k])) for k in gains)


def _tun(public, parsed, stated):
    """F-TUN 的两项偏差（需要 public 与提交；任何一步取不到就留 None）。"""
    from rl.v6 import controls
    out = {}
    gains = submitted_gains(public, parsed)
    if gains is None:
        return out
    out['dev_json_vs_classical'] = _max_deviation(gains, controls.xf(public, [1.0, 1.0, 1.0, 1.0])['gains'])
    if stated is not None:
        out['dev_json_vs_stated'] = _max_deviation(gains, controls.xf(public, stated)['gains'])
    return out


def _des(public, parsed, stated_k):
    """F-DES 的有效裕量与偏差。"""
    from tasks.generators_v6.baselines import classical
    out = {}
    vdc = _number(parsed.get('vdc_v')) if isinstance(parsed, dict) else None
    if vdc is None:
        return out
    v0 = _number(classical(public)['vdc_v'])
    if v0 is None or v0 <= 0:
        return out
    out['effective_margin'] = vdc / v0
    if stated_k is not None:
        out['dev_json_vs_stated'] = _relative(vdc, v0 * stated_k)
    return out


def _clean(out):
    """落盘前的最后一道：只留有限数（stated 须是 4 个有限数），其余置 None。"""
    stated = out.get('stated')
    if stated is not None and not (isinstance(stated, list) and len(stated) == len(MULTIPLIERS)
                                   and all(_number(v) is not None for v in stated)):
        stated = None
    return dict(stated=stated, **{k: _number(out.get(k)) for k in KEYS if k != 'stated'})


def answer_diag(public, family, raw_text, parsed):
    """一个回答的 R21 诊断。public：题面；family：F-TUN / F-DES / F-EST；raw_text：回答原文；
    parsed：rl.v6.parse.strict_submission 解析出的提交对象（格式非法时为 None）。从不抛异常。"""
    out = empty()
    try:
        if family == 'F-TUN':
            out['stated'] = stated_multipliers(raw_text)
        elif family == 'F-DES':
            out['stated_k'] = stated_margin(raw_text)
        else:
            return out
    except Exception:
        return empty()
    try:                        # 依赖 public 的部分单独兜底：题面缺字段时仍保留已从正文解析到的自报值
        out.update(_tun(public, parsed, out['stated']) if family == 'F-TUN' else _des(public, parsed, out['stated_k']))
    except Exception:
        pass
    try:
        return _clean(out)
    except Exception:
        return empty()


# ---------------- 汇总 ----------------
def iter_answers(rows):
    """逐个回答给出 (族, diag 或 None)。dist 行（有 answers 列表）逐个 answer；旧口径行取顶层 diag（v6.1 的行没有，给 None）。"""
    for row in rows:
        answers = row.get('answers')
        if isinstance(answers, list):
            for a in answers:
                yield row.get('family'), (a.get('diag') if isinstance(a, dict) else None)
        else:
            yield row.get('family'), row.get('diag')


def _rank(xs, p):
    """最近秩分位数（xs 已排序、非空）；与 rl.v6.stats._quantiles 同一取法，不插值。"""
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]


def _spread(values):
    xs = sorted(values)
    if not xs:
        return dict(n=0, p10=None, median=None, p90=None)
    return dict(n=len(xs), p10=_rank(xs, .1), median=_rank(xs, .5), p90=_rank(xs, .9))


def _share(count, n):
    return dict(n=n, count=count, rate=count / n if n else None)


def _family_summary(family, diags):
    n = len(diags)
    present = [d for d in diags if isinstance(d, dict)]
    key = 'stated' if family == 'F-TUN' else 'stated_k'
    devs = sorted(d['dev_json_vs_stated'] for d in present if d.get('dev_json_vs_stated') is not None)
    out = dict(answers=n, diag_missing=n - len(present),
               stated_parsed=_share(sum(d.get(key) is not None for d in present), n),
               dev_available=_share(len(devs), n),
               dev_json_vs_stated=dict(n=len(devs), median=_rank(devs, .5) if devs else None, p90=_rank(devs, .9) if devs else None,
                                       max=devs[-1] if devs else None))
    for name, line in DEV_THRESHOLDS:
        out[name] = _share(sum(x > line for x in devs), len(devs))
    if family == 'F-TUN':
        cls = sorted(d['dev_json_vs_classical'] for d in present if d.get('dev_json_vs_classical') is not None)
        out['dev_json_vs_classical'] = dict(n=len(cls), median=_rank(cls, .5) if cls else None, p90=_rank(cls, .9) if cls else None,
                                            max=cls[-1] if cls else None)
        stated = [d['stated'] for d in present if d.get('stated') is not None]
        out['stated'] = {name: _spread(s[i] for s in stated) for i, name in enumerate(MULTIPLIERS)}
    else:
        out['effective_margin'] = _spread(d['effective_margin'] for d in present if d.get('effective_margin') is not None)
        out['stated_k'] = _spread(d['stated_k'] for d in present if d.get('stated_k') is not None)
    return out


NOTE = ('R21 演算漂移诊断：只报告，不做检验。按回答合并统计（dist 行的每个 answer 各算一次，含格式非法与 infra 的回答）；'
        'stated_parsed = 正文里解析到自报倍率 / k 的回答；dev_available = 同时取得提交数值、偏差可算的回答；'
        'dev_gt_0_5pct / dev_gt_2pct 的分母是 dev_available；分位数取最近秩（不插值）；F-EST 不做诊断')


def summarize(rows):
    """按族汇总（F-TUN、F-DES；两种行格式都能处理）。只依赖行内的 family 与 diag。出异常时返回 {'error': …}，不上抛。"""
    try:
        groups = {'F-TUN': [], 'F-DES': []}
        for family, d in iter_answers(rows):
            if family in groups:
                groups[family].append(d)
        out = {family: _family_summary(family, diags) for family, diags in groups.items()}
        out['note'] = NOTE
        return out
    except Exception as exc:                                # 诊断出错不让评测收尾失败；验收端重算会得到同一个 error
        return dict(error=f'{type(exc).__name__}: {exc}')
