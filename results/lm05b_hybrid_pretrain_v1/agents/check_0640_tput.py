import json, math, sys, statistics as st
from datetime import datetime
import numpy as np
# 2026-12-29 06:40 check, item 1: throughput (perf/tokens_per_sec, one record per 10 steps) in wall-clock windows over the
# whole 02:35 check period and up to now, to see whether the 02:35 check chains (A-E, two nice-19 jobs) and overlap_score4
# (03:27:01-03:27:21, shorter than one 10-step record) slowed training. Windows in instance local time (month-day h:m:s),
# records after step 18020 (the end of the 02:35 export). Window medians are compared with a two-sided Mann-Whitney test
# (normal approximation with tie correction) against the quiet window, not against a single record's range (02:35 red team).
W = [('12-29 02:35:00', '12-29 02:42:00', 'quiet0', 'no side job (before the 02:35 chains)'),
     ('12-29 02:42:00', '12-29 03:26:40', 'two', '02:35 chains A-E (two nice-19 jobs; the 16000 cache at 02:58)'),
     ('12-29 03:26:40', '12-29 03:53:10', 'one', 'chain D alone (did201, clean32, reread) + overlap_score4 03:27:01-03:27:21'),
     ('12-29 03:53:10', '12-29 06:41:00', 'quiet', 'no side job (red team read-only GETs 03:35-04:15)'),
     ('12-29 06:41:00', '12-29 23:59:59', 'now', '06:40 check jobs')]
if len(sys.argv) > 1:   # optional later split of the last window: extra windows as 'start|end|label' (instance local time)
    W = W[:-1] + [tuple(a.split('|')[:2]) + ('x%d' % i, a.split('|')[2]) for i, a in enumerate(sys.argv[1:])]
rows = [json.loads(l) for l in open('/root/autodl-tmp/runs/a800x2_s1/metrics.jsonl')]
m = [r for r in rows if 'train/loss' in r and 'perf/tokens_per_sec' in r and r['step'] > 18020]
ts = lambda r: datetime.fromtimestamp(r['time']).strftime('%m-%d %H:%M:%S')


def mw(x, y):  # two-sided Mann-Whitney U (normal approximation, tie-corrected); returns U for x, z, p
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y)
    a = np.concatenate([x, y])
    order = a.argsort(kind='mergesort'); r = np.empty(len(a)); r[order] = np.arange(1, len(a) + 1)
    for v in np.unique(a):   # average ranks for ties
        k = a == v
        if k.sum() > 1:
            r[k] = r[k].mean()
    u = r[:n1].sum() - n1 * (n1 + 1) / 2
    _, c = np.unique(a, return_counts=True)
    n = n1 + n2
    var = n1 * n2 / 12.0 * ((n + 1) - (c ** 3 - c).sum() / (n * (n - 1)))
    z = (u - n1 * n2 / 2.0) / math.sqrt(var) if var > 0 else float('nan')
    return u, z, math.erfc(abs(z) / math.sqrt(2))


V = {}
for a, b, key, lab in W:
    x = [r for r in m if a <= ts(r) < b]
    V[key] = [r['perf/tokens_per_sec'] for r in x]
    v = V[key]
    if v:
        se = np.std(v, ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float('nan')
        print('%s - %s n %3d steps %d-%d tok/s median %.0f mean %.0f +- %.0f (se) | %s' % (a, b[6:], len(v), x[0]['step'], x[-1]['step'], st.median(v), np.mean(v), se, lab))
    else:
        print('%s - %s n   0 | %s' % (a, b[6:], lab))
q = V.get('quiet', [])
for key in [k for k in V if k != 'quiet']:
    if len(V[key]) >= 3 and len(q) >= 3:
        u, z, p = mw(V[key], q)
        print('Mann-Whitney %s vs quiet: n %d vs %d, median difference %+.0f tok/s (%+.3f%%), U %.0f, z %+.2f, p %.3g' % (
            key, len(V[key]), len(q), st.median(V[key]) - st.median(q), 100 * (st.median(V[key]) / st.median(q) - 1), u, z, p))
v = [r['perf/tokens_per_sec'] for r in m]
print('all after 18020: n %d tok/s median %.0f min %.0f max %.0f' % (len(v), st.median(v), min(v), max(v)))
