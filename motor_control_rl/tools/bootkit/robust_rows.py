#!/usr/bin/env python3
"""Pilot-like robust success from sft_probe probe_rows.jsonl (L3 columns only -> blind-safe for RL checkpoints).
Intended for runs made with --temperature 0 --samples 3 (three identical answers, one per initial angle).
F-TUN: robust pass = mean of L3 u over the K angles >= 0 (all K judged, same answer); F-DES / F-EST: L3 pass of sample k=0.
usage: python3 robust_rows.py DIR [DIR...]
"""
import json, os, sys
from collections import defaultdict
def load(d):
    rows = [json.loads(l) for l in open(os.path.join(d, 'probe_rows.jsonl'))]
    g = defaultdict(list)
    for r in rows: g[r['uid']].append(r)
    return g
def task_result(rs):
    rs = sorted(rs, key=lambda r: r['k']); fam = rs[0]['family']
    fmt = bool(rs[0]['format_ok']); same = len({r['canon'] for r in rs}) == 1
    single = sum(bool(r['L3']['passed']) for r in rs) / len(rs)
    if fam != 'F-TUN':
        return fam, rs[0]['difficulty'], fmt, same, bool(rs[0]['L3']['passed']), single, 1
    by = {}
    for r in rs:
        if r['canon'] == rs[0]['canon']: by.setdefault(round(r['L3']['theta'], 9), r['L3']['u'])
    us = list(by.values())
    ok = fmt and len(us) > 0 and all(u is not None for u in us) and sum(us) / len(us) >= 0
    return fam, rs[0]['difficulty'], fmt, same, ok, single, len(us)
for d in sys.argv[1:]:
    if not os.path.exists(os.path.join(d, 'probe_rows.jsonl')):
        print('%s: MISSING' % d); continue
    res = [task_result(rs) for rs in load(d).values()]
    print('== %s tasks=%d' % (d.rstrip('/').split('/')[-1], len(res)))
    tot = [0, 0]
    for fam in ('F-TUN', 'F-DES', 'F-EST'):
        x = [r for r in res if r[0] == fam]
        if not x: continue
        n = len(x); ok = sum(r[4] for r in x); tot[0] += ok; tot[1] += n
        byd = defaultdict(lambda: [0, 0])
        for r in x: byd[r[1]][0] += r[4]; byd[r[1]][1] += 1
        inc = sum(1 for r in x if fam == 'F-TUN' and r[6] < 3)
        print('  %-5s robust_pass=%d/%d=%.3f format=%.3f identical_answers=%.3f single_angle_pass=%.3f angles=%s%s by_difficulty=%s' % (
            fam, ok, n, ok / n, sum(r[2] for r in x) / n, sum(r[3] for r in x) / n, sum(r[5] for r in x) / n,
            sorted({r[6] for r in x}), ' INCOMPLETE_ANGLES=%d' % inc if inc else '',
            ' '.join('d%s:%d/%d' % (k, v[0], v[1]) for k, v in sorted(byd.items()))))
    if tot[1]: print('  ALL   merged_success=%d/%d=%.3f   TUN+DES only=%s' % (tot[0], tot[1], tot[0] / tot[1],
        '%d/%d' % (sum(r[4] for r in res if r[0] != 'F-EST'), sum(1 for r in res if r[0] != 'F-EST'))))
