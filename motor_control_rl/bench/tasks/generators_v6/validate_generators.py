"""v6 离线验收（可信端）。隐藏缓存、种子清单与输出不得进入策略上下文。

两部分：
  生成检查（--generation-samples，dev 分区每族每档）：确定性（缓存命中 = 重新生成）、schema、public 长度、
    种子/摘要/attempt/隐藏真值及简单变换不出现在 public、去重、保护带记录（attempts、参考解、K 角度裕量）。
  判分表（--samples，可选 --score）：dev/test/ood × 族 × 难度，基线 classical/linear/detuned/default/random：
    L1 单角度、L3 θ0=0（v5 口径）、L3 K 角度稳健验收、参数偏移切片（L3，θ0=0）；Wilson 区间；trivial 门槛。
用法：python validate_generators.py --out <目录（工作副本外）> [--generation-samples 40] [--score --samples 30] [--workers 2]
环境：R2_SECRET_PATH、R2_CACHE_DIR、R2_RUNTIME_DIR（位于 bench 副本内）。
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import platform
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / 'env')):
    if p not in sys.path:
        sys.path.insert(0, p)
import jsonschema  # noqa: E402

from tasks.generators_v6 import GENERATORS  # noqa: E402
from tasks.generators_v6 import common as C  # noqa: E402

SCHEMA = json.loads((ROOT / 'tasks/generators_v6/schema_r2_v6.json').read_text())
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)
BASE = ['classical', 'linear', 'detuned', 'default', 'random']
Z = 1.959963984540054


def wilson(k, n):
    if n == 0:
        return [None, None]
    p = k / n; c = p + Z * Z / (2 * n); h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)); d = 1 + Z * Z / n
    return [(c - h) / d, (c + h) / d]


def _numbers(v, out):
    if isinstance(v, dict):
        for x in v.values():
            _numbers(x, out)
    elif isinstance(v, list):
        for x in v:
            _numbers(x, out)
    elif type(v) in (int, float):
        out.append(v)
    elif isinstance(v, str) and not v.startswith('trusted://'):
        out.extend(float(x) for x in re.findall(r'(?<![a-zA-Z0-9])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', v))


def check_one(arg):
    f, d, seed = arg
    t = GENERATORS[f](seed, d)
    t2 = GENERATORS[f](seed, d, use_cache=False)       # 不走缓存重新生成：必须逐值相同
    assert C.dumps(t) == C.dumps(t2), '不确定输出'
    VALIDATOR.validate(t)
    p = t['public']; text = C.dumps(p)
    assert len(text) <= 6000, 'public 过长'
    assert str(seed) not in text, '种子出现在 public'
    ref = p['hidden_data'].split('/')[-1]
    assert ref == C.reference(f, seed, d) and str(int(ref, 16)) not in text
    nums = []; _numbers(p, nums)
    for v in t['hidden']['plant'].values():
        for tr in (v, 1 / v, v * 1000, v / 1000, v * 2, v / 2, v * math.sqrt(2), v / math.sqrt(2)):
            assert not any(abs(x - tr) <= 1e-11 * max(abs(tr), 1e-10) for x in nums), '隐藏真值/简单变换泄漏'
    for k in ('attempt', 'reference', 'build_key', 'energy_residual', 'truth', 'generation'):
        assert f'"{k}"' not in text, '可疑字段出现在 public: ' + k
    g = t['hidden'].get('generation', {})
    semantic = {k: v for k, v in p.items() if k != 'hidden_data'}
    ref_rec = t['hidden'].get('reference') or {}
    feat = features(f, t['hidden']['plant'], p['nominal'], p['scenario']) if f != 'F-EST' else None
    return dict(family=f, difficulty=d, length=len(text), hash=hashlib.sha256(C.dumps(semantic).encode()).hexdigest(), features=feat,
                attempts=g.get('attempts'), gen_l3=g.get('l3_calls'), reference=ref_rec.get('name'),
                ref_u=[a['u_min'] for a in ref_rec.get('per_angle', [])])


def features(family, plant, nominal, scenario):
    """V9 分布对比用的特征：plant 各字段相对 bench 标称的比例、plant/题面标称（隐藏失配）、|目标转速|、|负载|。"""
    out = {}
    for k in C.FIELDS:
        if k in plant:
            out['plant/bench:' + k] = plant[k] / C.NOMINAL[k]
            out['plant/nominal:' + k] = plant[k] / nominal[k]
    out['|target_rpm|'] = abs(scenario['target_speed_rpm']); out['|load_nm|'] = abs(scenario['load_torque_nm'])
    return out


def unscreened(family, d, n, split='train'):
    """未经保护带筛选的分布：对 split 分区的 n 个种子取 attempt=0 的抽样（只用随机流，不仿真、不做 L0/保护带检查）。
    train 与 dev/test 同分布；OOD 题目须用 split='ood' 对照。"""
    from tasks.generators_v6 import tuning, design
    mod = {'F-TUN': tuning, 'F-DES': design}[family]
    rows = []
    draw = mod._draw_window if family == 'F-TUN' else mod._draw     # F-TUN 第 4 版默认分布
    for seed in C.sample_seeds(split, family, d, n):
        dr = draw(seed, d, 0)
        nominal, plant, s = (dr[0], dr[1], dr[2])
        rows.append(features(family, plant, nominal, s))
    return rows


def acceptance_report(accepted, n_unscreened=2000, split='train'):
    """V9：各族各档出题接受率（被接受题数 / 抽样总次数）与被接受题目 vs 未筛选的特征分布（均值、KS 两样本检验）。
    accepted: [(family, d, attempts, features)]。"""
    from scipy.stats import ks_2samp
    out = {}
    for f in ('F-TUN', 'F-DES'):
        for d in range(1, 6):
            sel = [x for x in accepted if x[0] == f and x[1] == d]
            if not sel:
                continue
            att = [x[2] for x in sel]
            un = unscreened(f, d, n_unscreened, split)
            cmp_ = {}
            for key in sel[0][3]:
                a = [x[3][key] for x in sel]; b = [x[key] for x in un]
                ks = ks_2samp(a, b)
                cmp_[key] = dict(accepted_mean=sum(a) / len(a), unscreened_mean=sum(b) / len(b),
                                 ks_stat=float(ks.statistic), ks_p=float(ks.pvalue))
            out[f'{f}/{d}'] = dict(n_tasks=len(sel), draws=sum(att), acceptance_rate=len(sel) / sum(att),
                                   attempts_max=max(att), n_unscreened=len(un), features=cmp_)
    return out


def _slim(r):
    return dict(passed=r['passed'], margin=r['margin'], u=r['u_min'], binding=r['binding'], reasons=r['failure_reasons'],
                l3=r['l3_calls'], conflict=r.get('des_sign_conflict'))


def _robust(rr):
    return dict(passed=rr['robust_passed'], margin=rr['robust_margin'], u_mean=rr['u_mean'], allpass=rr['allpass_passed'],
                allpass_margin=rr['allpass_margin'], n_angles=len(rr['per_angle']), l3=rr['l3_calls'],
                per_angle=[[x['passed'], x['margin'], x['u_min']] for x in rr['per_angle']], reasons=rr['failure_reasons'])


def score_task(arg):
    split, f, d, seed, k, shift_k = arg
    from tasks.generators_v6 import scoring as S
    from tasks.generators_v6.baselines import BASELINES
    try:
        t = GENERATORS[f](seed, d)
    except Exception as exc:
        return [dict(split=split, family=f, d=d, seed=seed, generator_error=f'{type(exc).__name__}: {exc}')]
    p = t['public']; rows = []
    for name in BASE:
        sub = BASELINES[name](p, seed) if name in ('default', 'random') else BASELINES[name](p)
        row = dict(split=split, family=f, d=d, seed=seed, baseline=name, attempts=t['hidden']['generation'].get('attempts'),
                   gen_l3=t['hidden']['generation'].get('l3_calls'), reference=(t['hidden'].get('reference') or {}).get('name'))
        row['L1'] = _slim(S.score(t, sub, 'L1'))
        if f == 'F-EST':
            row['L3'] = row['L1']; rows.append(row); continue
        rr = S.robust_score(t, sub, k)
        row['L3'] = _slim(rr['single'])
        row['robust'] = _robust(rr)
        sh = S.shift_score(t, sub, k)
        row['shift'] = _robust(sh)
        rows.append(row)
    return rows


def summarize(rows, samples):
    out = {}
    def rate(sel, key):
        vals = [r for r in sel if key(r) is not None]
        k = sum(bool(key(r)) for r in vals)
        return dict(k=k, n=len(vals), rate=k / len(vals) if vals else None, wilson95=wilson(k, len(vals)))
    good = [r for r in rows if 'generator_error' not in r]
    for r in good:
        key = f"{r['split']}/{r['family']}/{r['d']}/{r['baseline']}"
        out.setdefault(key, []).append(r)
    table = {}
    for key, sel in out.items():
        table[key] = dict(L1=rate(sel, lambda r: r['L1']['passed']), L3=rate(sel, lambda r: r['L3']['passed']),
                          robust=rate(sel, lambda r: r.get('robust', r['L3'])['passed']),
                          allpass=rate(sel, lambda r: r['robust']['allpass'] if 'robust' in r else r['L3']['passed']),
                          shift=rate(sel, lambda r: r['shift']['passed'] if 'shift' in r else None),
                          rq1_single=rate(sel, lambda r: r['L1']['passed'] and not r['L3']['passed']),
                          rq1_robust=rate(sel, lambda r: r['L1']['passed'] and not r.get('robust', r['L3'])['passed']),
                          margin_L3_median=sorted(x['L3']['margin'] for x in sel)[len(sel) // 2])
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out'); ap.add_argument('--generation-samples', type=int, default=40)
    ap.add_argument('--score', action='store_true'); ap.add_argument('--samples', type=int, default=30)
    ap.add_argument('--splits', default='dev,test,ood'); ap.add_argument('--families', default='F-TUN,F-DES,F-EST')
    ap.add_argument('--k', type=int, default=None, help='覆盖各族默认角度数（仅实验用）'); ap.add_argument('--shift-k', type=int, default=None)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--cache-check', action='store_true', help='全量核对当前命名空间的生成缓存（配置摘要、带密钥摘要、题面摘要），有任何问题退出 1')
    ap.add_argument('--cache-clear', action='store_true', help='清空当前命名空间的生成缓存后退出')
    ap.add_argument('--unscreened', type=int, default=2000, help='V9 未筛选对照分布的抽样数（每族每档，只用随机流）')
    a = ap.parse_args()
    if a.cache_clear or a.cache_check:
        from tasks.generators_v6 import _guard
        if a.cache_clear:
            print(json.dumps(dict(cleared=_guard.clear_all(), dir=str(C.cache_dir())), ensure_ascii=False))
            return 0
        rep = _guard.check_all(); print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 1 if rep['errors'] else 0
    if not a.out:
        ap.error('需要 --out')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if Path(os.path.abspath(out)).is_relative_to(ROOT / 'tasks'):
        ap.error('输出目录不得位于 tasks/ 内')
    fams = a.families.split(',')
    summary = dict(version=C.VERSION, k=a.k or C.K_BY_FAMILY, shift_ratios=C.shift_ratios(), guard=dict(TUN=C.TUN_GUARD, DES=C.DES_GUARD),
                   guard_units=C.GUARD_UNITS, python=sys.version, platform=platform.platform(),
                   sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for folder in ('tasks/generators_v6', 'env/fidelity') for p in sorted((ROOT / folder).glob('*.py'))},
                   failures=[])
    if a.generation_samples:
        jobs = [(f, d, s) for f in fams for d in range(1, 6) for s in C.sample_seeds('dev', f, d, a.generation_samples)]
        gen = []; errors = []
        with cf.ProcessPoolExecutor(a.workers) as pool:
            futs = {pool.submit(check_one, j): j for j in jobs}
            for fu in cf.as_completed(futs):
                try:
                    gen.append(fu.result())
                except Exception as exc:
                    errors.append(dict(job=futs[fu], error=f'{type(exc).__name__}: {exc}'))
        if len({g['hash'] for g in gen}) != len(gen):
            summary['failures'].append('public 去重失败')
        summary['generation'] = {}
        for f in fams:
            for d in range(1, 6):
                sel = [g for g in gen if g['family'] == f and g['difficulty'] == d]
                if not sel:
                    continue
                att = [g['attempts'] for g in sel if g['attempts'] is not None]
                summary['generation'][f'{f}/{d}'] = dict(
                    n=len(sel), length_max=max(g['length'] for g in sel),
                    attempts_mean=sum(att) / len(att) if att else None, attempts_max=max(att) if att else None,
                    gen_l3_mean=sum(g['gen_l3'] or 0 for g in sel) / len(sel),
                    reference_counts={n: sum(g['reference'] == n for g in sel) for n in sorted({str(g['reference']) for g in sel})})
        summary['generation_errors'] = errors
        summary['acceptance'] = acceptance_report([(g['family'], g['difficulty'], g['attempts'] or 1, g['features'])
                                                   for g in gen if g['features']], a.unscreened)
        if errors:
            summary['failures'].append(f'生成错误 {len(errors)} 个')
    if a.score:
        raw = out / 'rows.jsonl'
        done = set()
        if raw.exists():
            for line in raw.open():
                r = json.loads(line); done.add((r['split'], r['family'], r['d'], r['seed']))
        jobs = [(s, f, d, seed, a.k, a.shift_k) for f in fams for s in a.splits.split(',') for d in range(1, 6)
                for seed in C.sample_seeds(s, f, d, a.samples) if (s, f, d, seed) not in done]
        with cf.ProcessPoolExecutor(a.workers) as pool, raw.open('a') as fo:
            for i, rows in enumerate(pool.map(score_task, jobs, chunksize=1), 1):
                for r in rows:
                    fo.write(json.dumps(r) + '\n')
                fo.flush()
                if i % 10 == 0:
                    print(f'scored {i}/{len(jobs)}', flush=True)
        rows = [json.loads(x) for x in raw.open()]
        summary['samples_per_cell'] = a.samples
        summary['table'] = summarize(rows, a.samples)
        summary['generator_errors'] = [r for r in rows if 'generator_error' in r]
        for split in a.splits.split(','):
            for f in fams:
                for name in ('default', 'random'):
                    sel = [r for r in rows if r.get('split') == split and r.get('family') == f and r.get('baseline') == name]
                    for lvl in ('L1', 'L3'):
                        k = sum(r[lvl]['passed'] for r in sel); n = len(sel)
                        if n and wilson(k, n)[1] >= 0.10 and n >= 200:
                            summary['failures'].append(f'trivial Wilson上界≥10%: {split}/{f}/{name}/{lvl}')
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary['failures'], ensure_ascii=False))
    return 1 if summary['failures'] else 0


if __name__ == '__main__':
    sys.exit(main())
