#!/usr/bin/env python3
"""Mean L3 reward per family from probe rows (reads the L3 reward field only), with paired differences against the first DIR.
usage: l3r_view.py REF_DIR [DIR ...]"""
import collections, json, math, sys


def load(d):
    g = collections.defaultdict(list)
    for l in open(d + '/probe_rows.jsonl'):
        r = json.loads(l)
        if r['L3'].get('r') is not None: g[(r['family'], r['uid'])].append(float(r['L3']['r']))
    return {k: sum(v) / len(v) for k, v in g.items()}


ref = load(sys.argv[1])
for d in sys.argv[1:]:
    cur = load(d); print('== %s' % d)
    for fam in ('F-TUN', 'F-DES', 'F-EST'):
        v = [x for (f, u), x in cur.items() if f == fam]
        if not v: continue
        line = '  %s tasks=%d mean L3 reward %.4f' % (fam, len(v), sum(v) / len(v))
        dd = [cur[k] - ref[k] for k in cur if k[0] == fam and k in ref]
        if d != sys.argv[1] and len(dd) > 1:
            md = sum(dd) / len(dd); se = math.sqrt(sum((x - md) ** 2 for x in dd) / (len(dd) - 1) / len(dd))
            line += ' | paired difference vs reference %+.4f (SE %.4f, n=%d)' % (md, se, len(dd))
        print(line)
