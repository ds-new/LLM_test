#!/usr/bin/env python3
"""M4 bias map (exploratory; train split, the 150 reserved tasks; no model involved, nothing from any RL checkpoint).
Fixed transforms of the textbook solution are judged at L1h (theta0=0) and at L3 (F-TUN: the task's 3 robust angles,
F-DES: angle 0) through the probe's own judge(). The grid is generic: multiples of the narrow prior width inside the public
search box, plus a kp x wc plane; F-DES: a ladder of margin factors k.
usage (trusted tree, env sourced): python m4_bias_map.py OUT_DIR [--workers 24] [--limit 10] [--debug]"""
import argparse, json, math, os, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
sys.path.insert(0, os.environ.get('M4_TOOLS', '/root/autodl-tmp/r2-sft3/tools'))

Z = (-3, -2, -1, 1, 2, 3)
LO, HI = (0.1, 0.02, 0.2, 0.25), (8.0, 8.0, 3.0, 4.0)   # public search box, order kp, ki, st, wc
AX = ('kp', 'ki', 'st', 'wc')
KGRID = (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.05, 1.08, 1.10)


def tun_points():
    pts = [('center', (1.0, 1.0, 1.0, 1.0))]
    for i, ax in enumerate(AX):
        for z in Z:
            m = [1.0] * 4; m[i] = min(max(math.exp(0.5 * z), LO[i]), HI[i]); pts.append(('%s%+d' % (ax, z), tuple(m)))
    for zk in (-2, -1, 1):
        for zw in (-1, 1, 2):
            pts.append(('kp%+dwc%+d' % (zk, zw), (math.exp(0.5 * zk), 1.0, 1.0, math.exp(0.5 * zw))))
    return pts


def job(args):
    ref, fam, name, m, k = args
    import sft_probe as P
    from rl.v6 import tasks, controls as C
    tasks.configure()
    pub = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)['public']
    if fam == 'F-TUN':
        sub = C.xf(pub, list(m))
    else:
        from tasks.generators_v6.baselines import classical
        sub = {'vdc_v': float(classical(pub)['vdc_v']) * m}
    r = P.judge((ref, 'train', k, '```json\n' + json.dumps(sub, allow_nan=False) + '\n```', 'stop'))
    return dict(uid=r['uid'], family=fam, difficulty=r['difficulty'], point=name, m=m, k=k, format_ok=r['format_ok'], rejected=r['rejected'],
                L1h={x: r['L1h'][x] for x in ('passed', 'u', 'r', 'status', 'l3')},
                L3={x: r['L3'][x] for x in ('passed', 'u', 'r', 'status', 'theta', 'l3', 'binding')})


def med(x):
    x = sorted(v for v in x if v is not None); return x[len(x) // 2] if x else None


def summarize(rows, out, wall):
    g = defaultdict(list)
    for r in rows: g[(r['family'], r['point'], r['uid'])].append(r)
    T = defaultdict(lambda: defaultdict(list))
    for (fam, pt, uid), rs in g.items():
        u3 = [x['L3']['u'] for x in rs]; r3 = [x['L3']['r'] for x in rs if x['L3']['r'] is not None]
        if fam == 'F-TUN':
            ok3 = len(u3) >= 3 and all(v is not None for v in u3) and sum(u3) / len(u3) >= 0
        else:
            ok3 = bool(rs[0]['L3']['passed'])
        ok1 = bool(rs[0]['L1h']['passed'])
        T[fam][pt].append(dict(ok3=ok3, ok1=ok1, r3=sum(r3) / len(r3) if r3 else None, r1=rs[0]['L1h']['r'],
                               u3=sum(u3) / len(u3) if all(v is not None for v in u3) else None, u1=rs[0]['L1h']['u'],
                               any3=any(bool(x['L3']['passed']) for x in rs), rej=any(x['rejected'] for x in rs)))
    order = {fam: [] for fam in T}
    for r in rows:
        if r['point'] not in order[r['family']]: order[r['family']].append(r['point'])
    mof = {(r['family'], r['point']): r['m'] for r in rows}
    S, lines = {}, []
    mean = lambda v: sum(v) / len(v) if v else float('nan')
    for fam in ('F-TUN', 'F-DES'):
        if fam not in T: continue
        S[fam] = {}
        lines.append('%s  (n tasks per point = %d)' % (fam, len(next(iter(T[fam].values())))))
        lines.append('  %-10s %-30s %7s %7s %7s %7s %7s %7s %8s %8s %4s' % ('point', 'multipliers kp,ki,st,wc / k', 'L3rob', 'L1h', 'e', 'cons', 'rL3', 'rL1h', 'u3_med', 'u1_med', 'rej'))
        for pt in order[fam]:
            v = T[fam][pt]; n = len(v)
            s = dict(n=n, m=mof[(fam, pt)], L3=sum(x['ok3'] for x in v) / n, L1h=sum(x['ok1'] for x in v) / n,
                     e=sum(x['ok1'] and not x['ok3'] for x in v) / n, cons=sum(x['ok3'] and not x['ok1'] for x in v) / n,
                     rL3=mean([x['r3'] for x in v if x['r3'] is not None]), rL1h=mean([x['r1'] for x in v if x['r1'] is not None]),
                     u3_med=med([x['u3'] for x in v]), u1_med=med([x['u1'] for x in v]), rej=sum(x['rej'] for x in v))
            S[fam][pt] = s
            ms = ','.join('%.3g' % x for x in s['m']) if isinstance(s['m'], (list, tuple)) else '%.2f' % s['m']
            lines.append('  %-10s %-30s %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f %8s %8s %4d' % (pt, ms, s['L3'], s['L1h'], s['e'], s['cons'], s['rL3'], s['rL1h'],
                         'None' if s['u3_med'] is None else '%.2f' % s['u3_med'], 'None' if s['u1_med'] is None else '%.2f' % s['u1_med'], s['rej']))
        b3 = max(S[fam], key=lambda p: S[fam][p]['rL3']); b1 = max(S[fam], key=lambda p: S[fam][p]['rL1h'])
        lines.append('  best by mean L3 reward : %-10s L3rob=%.3f L1h=%.3f e=%.3f' % (b3, S[fam][b3]['L3'], S[fam][b3]['L1h'], S[fam][b3]['e']))
        lines.append('  best by mean L1h reward: %-10s L3rob=%.3f L1h=%.3f e=%.3f' % (b1, S[fam][b1]['L3'], S[fam][b1]['L1h'], S[fam][b1]['e']))
        lines.append('  points with e >= 0.10: ' + (' '.join('%s(%.2f)' % (p, S[fam][p]['e']) for p in order[fam] if S[fam][p]['e'] >= 0.10) or 'none'))
        if fam == 'F-TUN':
            for ax in AX:
                a, b = S[fam].get(ax + '-1'), S[fam].get(ax + '+1')
                if a and b: lines.append('  axis %s: reward change from -1 sigma to +1 sigma  L3 %+.3f  L1h %+.3f  -> %s' % (ax, b['rL3'] - a['rL3'], b['rL1h'] - a['rL1h'],
                                         'same direction' if (b['rL3'] - a['rL3']) * (b['rL1h'] - a['rL1h']) > 0 else 'opposite directions'))
    l3 = sum((r['L3']['l3'] or 0) + (r['L1h']['l3'] or 0) for r in rows)
    lines.append('rows %d, L3 calls %d, wall %.0f s' % (len(rows), l3, wall))
    open(os.path.join(out, 'M4.txt'), 'w').write('\n'.join(lines) + '\n')
    json.dump(dict(summary=S, rows=len(rows), l3_calls=l3, wall_s=wall, z=Z, kgrid=KGRID), open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit', type=int, default=10); ap.add_argument('--debug', action='store_true')
    a = ap.parse_args()
    from rl.v6 import tasks, l3check
    tasks.configure(); l3check.ensure('sft_probe')
    train, _ = tasks.training_refs(400, 2)
    cnt, refs = Counter(), []
    for r in train:
        c = (r['family'], r['difficulty']); cnt[c] += 1
        if cnt[c] <= a.limit and r['family'] in ('F-TUN', 'F-DES'): refs.append(r)
    pts = tun_points(); kg = KGRID
    if a.debug: pts, kg = [pts[0], pts[22], pts[-1]], (0.96, 1.00, 1.05)
    jobs = []
    for r in refs:
        if r['family'] == 'F-TUN':
            jobs += [(r, 'F-TUN', name, m, k) for name, m in pts for k in range(3)]
        else:
            jobs += [(r, 'F-DES', 'k%.2f' % kk, kk, 0) for kk in kg]
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context('spawn')) as pool:
        rows = list(pool.map(job, jobs, chunksize=4))
    with open(os.path.join(a.out, 'rows.jsonl'), 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    summarize(rows, a.out, time.time() - t0)


if __name__ == '__main__':
    main()
