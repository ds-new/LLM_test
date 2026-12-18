#!/usr/bin/env python3
"""Multipliers / margin factors stated in answers (reads answer texts only; no scores).
usage: mult_view.py REF_DIR [DIR ...]   -- for each DIR after the first: how many tasks state the same values as REF (first answer per task)."""
import collections, json, re, sys
PCT = re.compile(r'kp=([0-9.]+)%[\uff0c,]\s*ki=([0-9.]+)%[\uff0c,]\s*st=([0-9.]+)%[\uff0c,]\s*wc=([0-9.]+)%')
KDES = re.compile(r'vdc_v=[0-9.]+\*([0-9.]+)%=')


def load(d):
    g = collections.defaultdict(list)
    for l in open(d + '/probe_rows.jsonl'):
        r = json.loads(l); g[(r['family'], r['uid'])].append(r)
    return g


def stated(r):
    t = r.get('text') or ''
    m = PCT.search(t) if r['family'] == 'F-TUN' else KDES.search(t) if r['family'] == 'F-DES' else None
    return tuple(m.groups()) if m else None


def qt(v, p):
    v = sorted(v); return v[int(p * (len(v) - 1))] if v else float('nan')


ref = None
for d in sys.argv[1:]:
    g = load(d); print('== %s' % d); cur = {}
    for fam, names in (('F-TUN', ('kp', 'ki', 'st', 'wc')), ('F-DES', ('k',))):
        grp = {u: sorted(rs, key=lambda r: r['k']) for (f, u), rs in g.items() if f == fam}
        if not grp: continue
        rows = [r for rs in grp.values() for r in rs]; ok = [s for s in map(stated, rows) if s]
        line = '  %s answers=%d stated=%.3f' % (fam, len(rows), len(ok) / len(rows))
        for i, n in enumerate(names):
            v = [float(s[i]) for s in ok]
            line += ' | %s%% p10/median/p90 %g/%g/%g' % (n, qt(v, 0.1), qt(v, 0.5), qt(v, 0.9))
        print(line)
        first = {u: stated(rs[0]) for u, rs in grp.items()}; cur[fam] = first
        c = collections.Counter(s for s in first.values() if s)
        print('    first answer per task: %d distinct stated tuples over %d tasks; most common: %s' % (len(c), len(first), ', '.join('%s x%d' % ('/'.join(s), n) for s, n in c.most_common(5))))
        if ref is not None and fam in ref:
            keys = [u for u in first if u in ref[fam]]
            print('    same stated values as the reference (first answer per task): %d/%d' % (sum(first[u] is not None and first[u] == ref[fam][u] for u in keys), len(keys)))
    if ref is None: ref = cur
