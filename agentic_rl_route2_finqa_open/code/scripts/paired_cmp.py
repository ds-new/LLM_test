#!/usr/bin/env python3
# paired_cmp.py A_rows.jsonl B_rows.jsonl [sub96.jsonl] -- paired per-question comparison (field 'main'), A minus B
import json, sys, random, math
def load(p):
    d = {}
    for l in open(p):
        l = l.strip()
        if l:
            r = json.loads(l); d[(r['sid'], r['qid'])] = int(r['main'])
    return d
a = load(sys.argv[1]); b = load(sys.argv[2])
keys = sorted(set(a) & set(b))
sub = set()
if len(sys.argv) > 3:
    for l in open(sys.argv[3]):
        if l.strip(): sub.add(json.loads(l)['metadata']['finrl']['sid'])
def rep(name, ks):
    n = len(ks)
    if not n: return
    pa = sum(a[k] for k in ks) / n; pb = sum(b[k] for k in ks) / n
    x = sum(1 for k in ks if a[k] and not b[k]); y = sum(1 for k in ks if b[k] and not a[k])
    m = x + y; lo = min(x, y)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(lo + 1)) / 2 ** m) if m else 1.0
    sids = sorted(set(k[0] for k in ks)); by = {}
    for k in ks: by.setdefault(k[0], []).append(a[k] - b[k])
    rnd = random.Random(0); ds = []
    for _ in range(4000):
        s = [by[rnd.choice(sids)] for _ in sids]
        ds.append(sum(sum(v) for v in s) / sum(len(v) for v in s))
    ds.sort()
    print('%s n=%d sessions=%d A=%.4f B=%.4f diff=%+.4f  A_only=%d B_only=%d mcnemar_p=%.4g  boot95=[%+.4f,%+.4f]' % (name, n, len(sids), pa, pb, pa - pb, x, y, p, ds[100], ds[3899]))
rep('all', keys)
if sub:
    rep('sub96', [k for k in keys if k[0] in sub])
    rep('other', [k for k in keys if k[0] not in sub])
