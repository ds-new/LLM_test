"""D11 先导学习信号判据：dev（300 题）同题配对。

通过 ⇔ Δ = p_post − p_pre ≥ 10pp（整数比较，避免 0.7−0.6=0.0999… 的浮点误判，审查 L1）
       且 精确 McNemar 双侧 p < 0.01（只用不一致对 b、c；p = min(1, 2·P[X ≤ min(b,c)])，X ~ Bin(b+c, 1/2)）。
同时报告格式错误率变化（格式学习本身可能带来"提升"，methodology M10 / efficiency E9）与按族 Δ。
成功 = 该题 L3 主判据 passed（与 summary.json 的 l3 同一口径，rl/harness/stats.py）。test 不参与判据，只在最终评测使用。
"""
from fractions import Fraction
import json
from math import comb
from pathlib import Path

DELTA_MIN = Fraction(10, 100)
ALPHA = Fraction(1, 100)


def mcnemar_exact(b, c):
    """精确 McNemar 双侧 p 值（Fraction，精确有理数）。b、c 为两类不一致对数。"""
    if type(b) is not int or type(c) is not int or b < 0 or c < 0:
        raise ValueError('b、c 必须是非负整数')
    n = b + c
    if n == 0:
        return Fraction(1)
    tail = sum(comb(n, i) for i in range(min(b, c) + 1))
    return min(Fraction(1), Fraction(2*tail, 2**n))


def read_samples(directory):
    rows = {}
    for line in (Path(directory)/'samples.jsonl').read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row['uid'] in rows:
                raise ValueError('评测结果含重复 uid')
            rows[row['uid']] = row
    return rows


def success(row):
    return bool(row['scores']['L3']['passed'])


def paired(pre, post):
    """pre/post: {uid: 评测行}。两侧题目集合必须完全相同（同题配对）。"""
    if set(pre) != set(post) or not pre:
        raise ValueError('先导判据要求 pre 与 post 在同一组题上完成评测（同题配对）')
    n = len(pre)
    counts = dict(both=0, pre_only=0, post_only=0, neither=0)
    families = {}
    for uid, a in pre.items():
        x, y = success(a), success(post[uid])
        counts['both' if x and y else 'pre_only' if x else 'post_only' if y else 'neither'] += 1
        f = families.setdefault(a['family'], dict(n=0, pre=0, post=0))
        f['n'] += 1; f['pre'] += x; f['post'] += y
    b, c = counts['post_only'], counts['pre_only']
    k0, k1 = counts['both'] + c, counts['both'] + b
    delta = Fraction(k1 - k0, n)
    p = mcnemar_exact(b, c)
    fmt0 = sum(bool(r['format_error']) for r in pre.values())
    fmt1 = sum(bool(post[u]['format_error']) for u in pre)
    return dict(n=n, pre_successes=k0, post_successes=k1, discordant_post_only=b, discordant_pre_only=c,
                delta=float(delta), delta_exact=f'{delta.numerator}/{delta.denominator}',
                mcnemar_p=float(p), mcnemar_p_exact=f'{p.numerator}/{p.denominator}',
                passed=bool(delta >= DELTA_MIN and p < ALPHA),
                criterion='Δ≥10pp（整数比较）且精确 McNemar 双侧 p<0.01；dev 同题配对',
                format_error_rate_pre=fmt0/n, format_error_rate_post=fmt1/n, format_error_rate_change=(fmt1-fmt0)/n,
                by_family={f: dict(v, delta=(v['post']-v['pre'])/v['n']) for f, v in sorted(families.items())})


def decide(pre_dir, post_dir, out=None):
    result = paired(read_samples(pre_dir), read_samples(post_dir))
    result.update(pre=str(pre_dir), post=str(post_dir))
    if out is not None:
        out = Path(out)
        if out.exists() and json.loads(out.read_text()) != result:
            raise ValueError(f'{out} 已存在且结果不同，禁止覆盖')
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    import sys
    print(json.dumps(decide(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=2))
