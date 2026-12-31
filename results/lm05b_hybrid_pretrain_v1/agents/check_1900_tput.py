import json, math, sys, statistics as st
from datetime import datetime
import numpy as np
# 2026-12-29 19:00 check, item 1: throughput (perf/tokens_per_sec, one record per 10 steps) in wall-clock windows over the
# whole 14:50 check period and up to now, to see whether the 14:50 check chains (A-F, two nice-19 jobs), chain D alone and
# the red team's read-only GETs slowed training. Windows in instance local time (month-day h:m:s), records after step 21050
# (the end of the 14:50 export; the step-21050 record is at 15:02:21 and the next, 21060, at 15:04:48, so the first window
# holds no record). The quiet window starts after the red team's period (16:27:11-16:50:57, left out); 16:17:32-16:27:11
# held only a light throughput read (16:21) and is kept as a window of its own. Window medians are compared with a two-sided
# Mann-Whitney test (normal approximation with tie correction) against the quiet window; neighbouring records are
# autocorrelated, so z and p are a reference only (06:40 red-team minor 10).
W = [('12-29 14:56:00', '12-29 15:04:03', 'pre', '14:50 check light reads (val, rec, tput; the 19000 cache at 15:03:47)'),
     ('12-29 15:04:03', '12-29 15:57:18', 'two', '14:50 chains A-F (two nice-19 jobs)'),
     ('12-29 15:57:18', '12-29 16:17:32', 'one', 'chain D alone (did201, clean32, reread, reread2)'),
     ('12-29 16:17:32', '12-29 16:27:11', 'post', 'no side job (a light throughput read at 16:21)'),
     ('12-29 16:27:11', '12-29 16:50:57', 'rt', 'red team read-only GETs 16:27:11-16:50:57 (not in the quiet window)'),
     ('12-29 16:50:57', '12-29 19:00:00', 'quiet', 'no side job (light terminal commands only; decisions sync about 17:06)'),
     ('12-29 19:00:00', '12-29 23:59:59', 'now', '19:00 check jobs')]
if len(sys.argv) > 1:   # optional later split of the last window: extra windows as 'start|end|label' (instance local time)
    W = W[:-1] + [tuple(a.split('|')[:2]) + ('x%d' % i, a.split('|')[2]) for i, a in enumerate(sys.argv[1:])]
rows = [json.loads(l) for l in open('/root/autodl-tmp/runs/a800x2_s1/metrics.jsonl')]
m = [r for r in rows if 'train/loss' in r and 'perf/tokens_per_sec' in r and r['step'] > 21050]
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
print('all after 21050: n %d tok/s median %.0f min %.0f max %.0f' % (len(v), st.median(v), min(v), max(v)))
