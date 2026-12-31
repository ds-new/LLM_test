"""2026-12-29 stage-1 end check: validation rules at step 22889, N kept at 22889 (the anneal that follows has its own schedule, so the stage-1 fit gives no lines for a later step) (registered fits, steps in thousands).
Mean: 1000-step rule normal <= v_prev - d + 0.0016, alarm >= v_prev - d + 0.0026; 2000-step rule normal <= v_prev2 - d2 +
2*sqrt(2)*0.0008, alarm >= v_prev2 - d2 + 3.25*sqrt(2)*0.0008; combined: any alarm -> alarm, both normal -> normal, else
hourly. Domains: single line v_prev - d + 0.0023, English extra v_prev - d + 0.0013; residual = actual 1000-step drop -
predicted drop; two in a row < -0.0014 is recorded (no domain was below -0.0014 at 22000). Values are compared unrounded
(code's 19000 line 0.940725 sits on a five-decimal rounding boundary, so six decimals are printed)."""
import json
import math

FIT = {'mean': (0.9163, 0.2443, 0.5872), 'en_web': (0.8336, 0.2120, 0.7694), 'zh_web': (0.9902, 0.2754, 0.4541),
       'code': (0.9140, 0.2043, 0.6918), 'math': (0.7263, 0.2231, 0.6459), 'wiki': (1.0895, 0.3380, 0.4543)}
KEY = {'mean': 'val/mean_bpb', 'en_web': 'val/en_web/bpb', 'zh_web': 'val/zh_web/bpb', 'code': 'val/code/bpb',
       'math': 'val/math/bpb', 'wiki': 'val/wiki/bpb'}
f = lambda k, s: FIT[k][0] + FIT[k][1] * (s / 1000.0) ** (-FIT[k][2])
rows = [json.loads(l) for l in open('/root/autodl-tmp/runs/a800x2_s1/metrics.jsonl')]
val = {r['step']: r for r in rows if 'val/mean_bpb' in r}
S, P, P2 = 22889, 22000, 21000
for s in (P2, P, S):
    print(s, ' '.join('%s %.6f' % (k, val[s][KEY[k]]) for k in KEY))
v, vp, vp2 = (val[x][KEY['mean']] for x in (S, P, P2))
d = f('mean', P) - f('mean', S)
d2 = f('mean', P2) - f('mean', S)
sd = 0.0008
n1, a1 = vp - d + 0.0016, vp - d + 0.0026
n2, a2 = vp2 - d2 + 2 * math.sqrt(2) * sd, vp2 - d2 + 3.25 * math.sqrt(2) * sd
r1 = 'normal' if v <= n1 else ('alarm' if v >= a1 else 'hourly')
r2 = 'normal' if v <= n2 else ('alarm' if v >= a2 else 'hourly')
comb = 'alarm' if 'alarm' in (r1, r2) else ('normal' if r1 == r2 == 'normal' else 'hourly')
print('mean %.6f | 1000-step drop %.6f vs predicted %.6f -> %s (normal <= %.5f, alarm >= %.5f) | level residual %+.5f'
      % (v, vp - v, d, r1, n1, a1, v - f('mean', S)))
print('2000-step drop %.6f vs predicted %.6f -> %s (normal <= %.5f, alarm >= %.5f) | combined: %s' % (vp2 - v, d2, r2, n2, a2, comb))
for k in ('en_web', 'zh_web', 'code', 'math', 'wiki'):
    x, xp, xp2 = val[S][KEY[k]], val[P][KEY[k]], val[P2][KEY[k]]
    dk = f(k, P) - f(k, S)
    res = (xp - x) - dk
    res_prev = (xp2 - xp) - (f(k, P2) - f(k, P))
    line = xp - dk + 0.0023
    extra = (' | extra line %.6f %s' % (xp - dk + 0.0013, 'OVER' if x > xp - dk + 0.0013 else 'ok')) if k == 'en_web' else ''
    two = ' | two in a row < -0.0014: %s (%+.5f, %+.5f)' % ('YES, record' if (res < -0.0014 and res_prev < -0.0014) else 'no', res_prev, res)
    print('%-6s %.6f drop %.6f predicted %.6f residual %+.5f | line %.6f %s%s%s' % (
        k, x, xp - x, dk, res, line, 'OVER' if x > line else 'ok', extra, two))
N = 22889
dn, dn2 = f('mean', S) - f('mean', N), f('mean', P) - f('mean', N)
print('lines for %d: 1000-step predicted drop %.5f normal <= %.5f alarm >= %.5f | 2000-step predicted %.5f normal <= %.5f alarm >= %.5f'
      % (N, dn, v - dn + 0.0016, v - dn + 0.0026, dn2, vp - dn2 + 2 * math.sqrt(2) * sd, vp - dn2 + 3.25 * math.sqrt(2) * sd))
print('predicted level at %d %.5f' % (N, f('mean', N)))
for k in ('en_web', 'zh_web', 'code', 'math', 'wiki'):
    x = val[S][KEY[k]]
    dk = f(k, S) - f(k, N)
    print('%-6s predicted drop %.5f line %.6f%s | residual < -0.0014 at %d if above %.6f' % (
        k, dk, x - dk + 0.0023, (' extra %.6f' % (x - dk + 0.0013)) if k == 'en_web' else '', N, x - dk + 0.0014))
