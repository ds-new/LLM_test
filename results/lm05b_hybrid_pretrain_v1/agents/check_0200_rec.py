import json, statistics as st, hashlib
import numpy as np
from datetime import datetime
rows = [json.loads(l) for l in open('/root/autodl-tmp/runs/a800x2_s1/metrics.jsonl')]
m = [r for r in rows if 'train/loss' in r]
last = m[-1]; L = last['step']
print('last', L, datetime.fromtimestamp(last['time']).strftime('%m-%d %H:%M:%S'), 'loss %.4f' % last['train/loss'], 'tokens', last['tokens_seen'], flush=True)
post = [r for r in m if r['step'] > 11060]
gn = [r['train/grad_norm'] for r in post]
print('post 11060: n', len(post), 'loss mean %.4f' % st.mean(r['train/loss'] for r in post), 'gn mean %.4f max %.4f at %d' % (st.mean(gn), max(gn), post[int(np.argmax(gn))]['step']), 'over thr', sum(1 for r in post if r['train/grad_norm'] > r['train/clip_threshold']), 'thr mean %.4f' % st.mean(r['train/clip_threshold'] for r in post), 'logz mean %.2f' % st.mean(r['train/logz'] for r in post), flush=True)
ur = [v for r in post for k, v in r.items() if k.startswith('update_ratio/')]
print('tok/s median %.0f | max mem %.2f | update ratio %.4f-%.4f' % (st.median(r['perf/tokens_per_sec'] for r in post), max(r['perf/max_mem_gb'] for r in post), min(ur), max(ur)), flush=True)
rs = [r for r in m if r['step'] > 7671]
segs = []; a = 7672
while a <= L:
    x = [r for r in rs if a <= r['step'] <= a + 299]
    if x:
        segs.append((a, a + 299, len(x), st.mean(r['train/loss'] for r in x), st.mean(r['train/grad_norm'] for r in x), max(r['train/grad_norm'] for r in x), st.mean(r['train/clip_threshold'] for r in x), st.mean(r['train/logz'] for r in x), sum(1 for r in x if r['train/grad_norm'] > r['train/clip_threshold'])))
    a += 300
for s in segs:
    print('seg %d-%d n %d loss %.4f gn %.3f max %.3f thr %.3f logz %.2f over %d' % s, flush=True)
full = [s for s in segs if s[2] >= 30]
alert = False
for i in range(2, len(full)):
    best = min(t[3] for t in full[:i - 1])
    if full[i - 1][3] >= best and full[i][3] >= best:
        alert = True; print('ALERT two segments not below the best earlier one:', full[i - 1][:2], full[i][:2], flush=True)
print('loss line alert', alert, '| best complete segment so far %.4f' % min(t[3] for t in full), flush=True)
x = [r for r in m if r['step'] > L - 900]
t = np.array([r['step'] for r in x], float); y = np.array([r['train/loss'] for r in x])
A = np.vstack([np.ones_like(t), t]).T; coef = np.linalg.lstsq(A, y, rcond=None)[0]; res = y - A @ coef
se = np.sqrt(res @ res / (len(y) - 2) / ((t - t.mean()) ** 2).sum())
print('OLS %d-%d n %d slope per 300 steps %.4f +- %.4f' % (t[0], t[-1], len(y), coef[1] * 300, se * 300), flush=True)
wins = []
for j in range(4, 0, -1):
    lo, hi = L - 100 * j, L - 100 * (j - 1)
    wins.append((lo + 1, hi, st.mean(r['train/grad_norm'] for r in m if lo < r['step'] <= hi)))
prev = st.mean(r['train/grad_norm'] for r in m if L - 400 < r['step'] <= L - 100)
print('grad 100-step windows', ['%d-%d %.3f' % w for w in wins], '| latest / previous 300 steps %.3f' % (wins[-1][2] / prev), flush=True)
idx = {r['step']: i for i, r in enumerate(m)}
jumps = [(r['train/loss'] - st.mean(q['train/loss'] for q in m[max(0, idx[r['step']] - 20):idx[r['step']]]), r['step']) for r in post]
print('max jump over previous-200 mean %.4f at %d' % max(jumps), flush=True)
for s in list(range(11230, L + 1, 200)) + [L]:
    xx = [r['train/loss'] for r in m if s - 100 < r['step'] <= s]
    if len(xx) == 10:
        print('loss mean100 at %d %.4f' % (s, st.mean(xx)), flush=True)
ex = ';'.join('%d %.4f %.4f %.3f %.3f %.4f' % (r['step'], r['train/loss'], r['train/grad_norm'], r['lr/scale'], r['tokens_seen'] / 1e9, r['train/clip_threshold']) for r in post)
print('EXPORT_SHA', hashlib.sha256(ex.encode()).hexdigest()[:16], 'rows', len(post), flush=True)
print('EXPORT', ex, flush=True)
