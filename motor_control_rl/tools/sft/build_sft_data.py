"""SFT 热启动数据 v6.2（只读 public；不读 hidden、不仿真、不用 dev 搜索乘数）。F-TUN = controls.xf(public, a)，
a 半数 LN(0,σ)、半数在 XF_LO/XF_HI 框内对数均匀，回答 = 乘数前缀行 + json 块。用法：python build_sft_data.py --out DIR"""
import argparse, hashlib, json, math, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

COND = {'hi': 'C-hi', 'lo': 'C-lo', 'mf': 'C-mf-rand'}
PROV = ('目标不使用隐藏参考解、不使用任何仿真结果、不使用 dev 上搜索得到的乘数；配方定稿 2026-12-10；定稿前见过的相关数字仅有云端'
        '测试密钥下的小样本（计划审查 3 道题 105 次判分、数据智能体 30 题 90 条）。')


def rng_for(seed, uid, k):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f'sft|{seed}|{uid}|{k}'.encode()).digest()[:8], 'big'))


def sig(v, b, n=6):  # n 位有效数字，舍入后仍在闭区间内
    return min(max(float(f'{v:.{n}g}'), float(b[0])), float(b[1]))


def target(pub, k, rng, a):
    """返回 (回答文本, 记录字段, 是否裁剪, {字段: log 量})。"""
    f = pub['family']
    if f == 'F-TUN':
        from rl.v6 import controls as C
        from rl.v6.baseline_search import XF_LO, XF_HI
        kind = 'ln' if k < 2 else 'box'
        if kind == 'ln':
            m = np.exp(rng.standard_normal(4) * a.sigma_tun)
        else:
            m = np.exp([rng.uniform(math.log(l), math.log(h)) for l, h in zip(XF_LO, XF_HI)])
        m = [float(f'{x:.4g}') for x in m]  # 前缀 4 位有效数字，增益按同一取值算
        xg, b = C.xf(pub, m)['gains'], pub['gain_bounds']  # xf 已裁剪；取到边界值记为裁剪
        sub = {'gains': {q: sig(xg[q], b[q]) for q in sorted(xg)}}
        pre = '经典结构乘数：kp={:.4g}，ki={:.4g}，st={:.4g}，wc={:.4g}\n'.format(*m)
        logs = dict(zip(('a_kp', 'a_ki', 'a_st', 'a_wc'), np.log(m)))
        return pre, sub, dict(a=m, kind=kind), any(xg[q] in (b[q][0], b[q][1]) for q in xg), {f'{kind}/{q}': v for q, v in logs.items()}
    from tasks.generators_v6.baselines import classical
    base = classical(pub)
    s, (bounds, vals) = (a.sigma_des, (pub['submission_bounds'], base)) if f == 'F-DES' else \
        (a.sigma_est, (pub['parameter_bounds'], base['parameters']))
    out, logs, clipped = {}, {}, False
    for q in sorted(vals):
        raw = float(vals[q]) * math.exp(rng.standard_normal() * s)
        clipped |= not bounds[q][0] <= raw <= bounds[q][1]
        out[q] = sig(raw, bounds[q])
        if out[q] > 0 and vals[q] > 0:
            logs[q] = math.log(out[q] / vals[q])
    return '', (out if f == 'F-DES' else {'parameters': out}), dict(a=None, kind='ln'), clipped, logs


def clean(pub, text):
    """清洗规则：None 合格，否则拒收原因；parse 失败为脚本缺陷，调用方报错。"""
    from rl.v6.parse import strict_submission
    from verifiers.generated_v6 import common as vc
    raw, obj, reason = strict_submission(text, 'stop')
    if reason != 'ok':
        return 'parse:' + reason
    vals = obj.get('gains') or obj.get('parameters') or obj
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals.values()):
        return 'nonfinite'
    try:
        vc.parse_submission(pub['family'], pub, raw)
    except Exception:
        return 'out_of_bounds'
    if pub['family'] == 'F-TUN' and all(vals.get(k) == v for k, v in pub['default_gains'].items()):
        return 'equals_default_gains'
    return None


def work(job):
    ref, pos, a = job
    from rl.v6 import tasks
    from rl.v6.prompt import render_prompt
    tasks.configure()
    uid, fam = tasks.uid(ref), ref['family']
    pub = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)['public']  # 只取 public，hidden 立即丢弃
    K = {'F-TUN': a.k_tun, 'F-DES': a.k_des, 'F-EST': a.k_est}[fam]
    rows, stats = [], []
    for k in range(K):
        try:
            pre, sub, rec, clipped, logs = target(pub, k, rng_for(a.seed, uid, k), a)
        except Exception as e:
            return dict(uid=uid, family=fam, error=f'classical:{type(e).__name__}')
        text = pre + '```json\n' + json.dumps(sub, allow_nan=False) + '\n```'
        why = clean(pub, text)
        if why and why.startswith('parse:'):
            raise AssertionError(f'{uid[:12]}/{k}: {why}')
        variant = ('hi', 'lo', 'mf')[(pos * K + k + ref['difficulty']) % 3]
        stats.append(dict(logs=logs, clipped=clipped, drop=why, kind=rec['kind']))
        if why is None:
            rows.append(dict(messages=render_prompt(pub, COND[variant]) + [{'role': 'assistant', 'content': text}],
                             family=fam, difficulty=ref['difficulty'], uid=uid, variant=variant, k=k, **rec))
    return dict(uid=uid, family=fam, rows=rows, stats=stats)


def q(x):
    x = np.asarray(x, float)
    return dict(n=len(x), mean=round(float(x.mean()), 4), std=round(float(x.std()), 4),
                **{f'p{p}': round(float(np.percentile(x, p)), 4) for p in (5, 25, 50, 75, 95)}) if len(x) else dict(n=0)


def digest(uids):
    return hashlib.sha256(''.join(sorted(uids)).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--k-tun', type=int, default=4)
    p.add_argument('--k-des', type=int, default=1)
    p.add_argument('--k-est', type=int, default=1)
    p.add_argument('--reserve-per-cell', type=int, default=10)
    p.add_argument('--limit-per-cell', type=int, default=None)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--sigma-tun', type=float, default=0.5)
    p.add_argument('--sigma-des', type=float, default=0.05)
    p.add_argument('--sigma-est', type=float, default=0.01)
    a = p.parse_args()
    from rl.v6 import tasks
    tasks.configure()
    train, val = tasks.training_refs(400, 2)
    seen, jobs, reserved = Counter(), [], []
    for r in train:
        c = (r['family'], r['difficulty']); seen[c] += 1
        if seen[c] <= a.reserve_per_cell:
            reserved.append(tasks.uid(r))
        elif a.limit_per_cell is None or seen[c] - a.reserve_per_cell <= a.limit_per_cell:
            jobs.append((r, seen[c] - a.reserve_per_cell - 1, a))
    used = {tasks.uid(j[0]) for j in jobs}
    assert not used & ({tasks.uid(r) for r in val} | set(reserved)), 'train-val 或预留题进入了数据'
    a.out.mkdir(parents=True, exist_ok=True)
    n, cnt, drops, skipped = 0, Counter(), Counter(), []
    logs, clip, tot = defaultdict(list), Counter(), Counter()
    with ProcessPoolExecutor(a.workers) as ex, (a.out / 'sft.jsonl').open('w') as fo:
        for res in ex.map(work, jobs, chunksize=4):
            f = res['family']
            if 'error' in res:
                skipped.append(dict(uid=res['uid'], family=f, error=res['error'])); continue
            for s in res['stats']:
                tk = f if f != 'F-TUN' else f'{f}/{s["kind"]}'
                tot[tk] += 1; clip[tk] += s['clipped']; drops[s['drop'] or 'kept'] += 1
                for key, v in s['logs'].items():
                    logs[f'{f}/{key}'].append(v)
            for row in res['rows']:
                fo.write(json.dumps(row, ensure_ascii=False) + '\n'); n += 1
                cnt[f"{row['family']}/{row['difficulty']}/{row['variant']}"] += 1
    man = dict(samples=n, counts=dict(sorted(cnt.items())), drops=dict(drops), equals_default_gains=drops['equals_default_gains'],
               classical_failures=dict(count=len(skipped), items=skipped), params={k: v for k, v in vars(a).items() if k != 'out'},
               tasks=len(jobs), task_uid_digest=digest(used), reserved=dict(count=len(reserved), uid_digest=digest(reserved)),
               trainval_excluded=len(val), key_fingerprint=tasks.fingerprint(),
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               log_quantiles={k: q(v) for k, v in sorted(logs.items())},
               clipped_sample_fraction={k: round(clip[k] / tot[k], 4) for k in sorted(tot)}, provenance=PROV)
    (a.out / 'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps(dict(samples=n, drops=man['drops'], classical_failures=len(skipped), reserved=len(reserved)), ensure_ascii=False))
    if drops['equals_default_gains']:
        sys.exit('存在与 default_gains 完全相同的样本')


if __name__ == '__main__':
    main()
