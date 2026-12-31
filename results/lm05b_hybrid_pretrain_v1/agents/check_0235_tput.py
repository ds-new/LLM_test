import json, statistics as st
from datetime import datetime
# 2026-12-29 02:35 check, item 1: throughput (perf/tokens_per_sec, one record per 10 steps) in wall-clock windows,
# to see whether the side jobs of the 22:30 check slowed training. Windows in instance local time (month-day h:m:s).
W = [('12-28 22:31:00', '12-28 23:50:00', '22:30 check chains (two nice-19 jobs)'),
     ('12-28 23:50:00', '12-28 23:55:10', 'no side job'),
     ('12-28 23:55:10', '12-29 00:17:00', 'selection cache (eval_dedup_en.py --select-only)'),
     ('12-29 00:17:00', '12-29 00:21:25', 'selection cache + h11 single-head baseline'),
     ('12-29 00:21:25', '12-29 00:23:00', 'no side job'),
     ('12-29 00:23:00', '12-29 00:30:30', 'CPU smoke test of the dedup scoring (peak RSS 20.76 GiB)'),
     ('12-29 00:30:30', '12-29 00:35:00', 'relay start and pre-start tests'),
     ('12-29 00:35:00', '12-29 02:42:00', 'no side job (relay waiting)'),
     ('12-29 02:42:00', '12-29 23:59:59', '02:35 check chains (two nice-19 jobs)')]
rows = [json.loads(l) for l in open('/root/autodl-tmp/runs/a800x2_s1/metrics.jsonl')]
m = [r for r in rows if 'train/loss' in r and 'perf/tokens_per_sec' in r and r['step'] > 17050]
def ts(r):
    return datetime.fromtimestamp(r['time']).strftime('%m-%d %H:%M:%S')
for a, b, lab in W:
    x = [r for r in m if a <= ts(r) < b]
    v = [r['perf/tokens_per_sec'] for r in x]
    if v:
        print('%s - %s n %2d steps %d-%d tok/s median %.0f min %.0f max %.0f | %s' % (a, b[6:], len(v), x[0]['step'], x[-1]['step'], st.median(v), min(v), max(v), lab))
    else:
        print('%s - %s n  0 | %s' % (a, b[6:], lab))
v = [r['perf/tokens_per_sec'] for r in m]
print('all after 17050: n %d tok/s median %.0f min %.0f max %.0f' % (len(v), st.median(v), min(v), max(v)))
