#!/usr/bin/env python3
"""Own-reward training trend from a run's rewards.jsonl (blind-safe: only the arm's own reward level is in the ledger).
usage: python3 ledger_view.py RUN_DIR [--block 5] [--max-step N] [--slope]
--slope : R5 criterion - bootstrap 95% CI of the OLS slope of F-TUN group-mean u against step (also a clipped variant).
"""
import json, sys, random, statistics as S, collections as C
a = sys.argv[1:]; run = a[0]
opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
block, maxstep = opt('--block', 5), opt('--max-step', 10 ** 9)
d = []
for l in open(run + '/rewards.jsonl'):
    try: x = json.loads(l)
    except ValueError: continue
    if 'kind' not in x and not x.get('validation') and 1 <= x.get('step', 0) <= maxstep: d.append(x)
steps = sorted({r['step'] for r in d})
print(run.rstrip('/').split('/')[-1], 'rows', len(d), 'steps', '%s..%s' % (steps[0], steps[-1]) if steps else '-',
      'status', dict(C.Counter(r['status'] for r in d)), 'parse', dict(C.Counter(r['parse_reason'] for r in d).most_common(3)),
      'levels', dict(C.Counter((r['family'], r['level']) for r in d)))
for fam in ('ALL', 'F-TUN', 'F-DES', 'F-EST'):
    f = [r for r in d if fam == 'ALL' or r['family'] == fam]
    for lo in range(1, (steps[-1] if steps else 0) + 1, block):
        g = [r for r in f if lo <= r['step'] < lo + block]
        if not g: continue
        u = sorted(r['u_min'] for r in g if r['u_min'] is not None)
        grp = C.defaultdict(list); anyp = C.defaultdict(bool)
        for r in g:
            grp[(r['step'], r['group_id'])].append(r['reward']); anyp[(r['step'], r['group_id'])] |= bool(r['passed'])
        gs = [S.pstdev(v) for v in grp.values() if len(v) > 1]
        dist = [len(set(round(x, 6) for x in v)) for v in grp.values()]
        print('%-5s %3d-%3d n=%4d grp=%3d rew=%.3f pass=%.3f pass@k=%.3f u50=%7.2f u75=%6.2f gstd=%.3f zero_std_grp=%.3f dist=%.2f bind=%s' % (
            fam, lo, lo + block - 1, len(g), len(grp), sum(r['reward'] for r in g) / len(g), sum(bool(r['passed']) for r in g) / len(g),
            sum(anyp.values()) / len(anyp), u[len(u) // 2] if u else 0, u[3 * len(u) // 4] if u else 0, sum(gs) / max(1, len(gs)),
            sum(x < 1e-12 for x in gs) / max(1, len(gs)), sum(dist) / max(1, len(dist)),
            C.Counter(str(r.get('binding'))[:14] for r in g).most_common(2)))
if '--slope' in a:
    def slope(pts):
        n = len(pts); mx = sum(p[0] for p in pts) / n; my = sum(p[1] for p in pts) / n
        sxx = sum((p[0] - mx) ** 2 for p in pts)
        return sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx if sxx else 0.0
    for name, clip in (('group-mean u (registered form)', None), ('group-mean u clipped at -30 (sensitivity)', -30.0)):
        grp = C.defaultdict(list)
        for r in d:
            if r['family'] == 'F-TUN' and r['u_min'] is not None:
                grp[(r['step'], r['group_id'])].append(r['u_min'] if clip is None else max(r['u_min'], clip))
        pts = [(k[0], sum(v) / len(v)) for k, v in grp.items()]
        rng = random.Random(20261216); bs = sorted(slope([pts[rng.randrange(len(pts))] for _ in pts]) for _ in range(2000))
        print('F-TUN slope per step of %s: %.4f  bootstrap95=[%.4f, %.4f]  groups=%d  -> %s' % (
            name, slope(pts), bs[49], bs[1949], len(pts), 'CI>0' if bs[49] > 0 else 'CI includes 0 or below'))
    last = max(steps); grp = C.defaultdict(set)
    for r in d:
        if r['family'] == 'F-TUN' and r['step'] == last: grp[r['group_id']].add(round(r['reward'], 6))
    ds = sorted(len(v) for v in grp.values())
    print('F-TUN distinct rewards per group at step %d: median=%s (n groups=%d)' % (last, ds[len(ds) // 2] if ds else '-', len(ds)))
