#!/usr/bin/env python3
"""Do two probes give the same temperature-0 answer per task? Compares the parsed answers only (no scores).
usage: ans_agree.py DIR_A DIR_B"""
import json, math, sys
def load(d):
    out = {}
    for l in open(d + '/probe_rows.jsonl'):
        r = json.loads(l)
        if r['k'] == 0: out[r['uid']] = r
    return out
def nums(o, pre=''):
    if isinstance(o, dict):
        for k, v in sorted(o.items()): yield from nums(v, pre + k + '.')
    elif isinstance(o, (int, float)) and not isinstance(o, bool): yield pre, float(o)
a, b = load(sys.argv[1]), load(sys.argv[2]); keys = sorted(set(a) & set(b))
print('tasks compared %d (only A %d, only B %d)' % (len(keys), len(set(a) - set(b)), len(set(b) - set(a))))
for fam in ('F-TUN', 'F-DES', 'F-EST'):
    ks = [k for k in keys if a[k]['family'] == fam]
    if not ks: continue
    same = sum(a[k]['canon'] == b[k]['canon'] for k in ks); d = []
    for k in ks:
        if a[k]['canon'] and b[k]['canon']:
            x, y = dict(nums(json.loads(a[k]['canon']))), dict(nums(json.loads(b[k]['canon'])))
            v = [abs(math.log(x[q] / y[q])) for q in x if q in y and x[q] > 0 and y[q] > 0]
            if v: d.append(max(v))
    d.sort()
    print('  %-5s identical answers %d/%d ; max |log ratio| per task: median %.3g, 90th pct %.3g' % (
        fam, same, len(ks), d[len(d) // 2] if d else float('nan'), d[int(0.9 * (len(d) - 1))] if d else float('nan')))
