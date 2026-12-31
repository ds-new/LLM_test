import json, torch
# Outside layer 0 at 14000 (07:05 decision item 3): (i) g < -5 share >= its 7671 value + 0.05; (ii) A up at three
# consecutive checkpoints with >= 5% in total (11000 was deleted by the 14000 save, so the checkpoints are 10000, 12000,
# 13000, 14000 and the first interval spans 2000 steps); (iii) floored share up >= 0.03 at two consecutive checkpoints.
D = '/root/autodl-tmp/lm05b_agents/'
FS = (7671, 11000, 12000, 13000, 14000)
F = {s: json.load(open(D + 'floor_all_%d.json' % s)) for s in FS}
print('below_minus5_share present at', [s for s in FS if 'below_minus5_share' in F[s]])
C = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'
AS = (10000, 12000, 13000, 14000)
A = {}
for s in AS:
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    for l in range(1, 24):
        k = 'blocks.%d.mixer.A_log' % l
        if k in sd:
            A[(s, l)] = sd[k].float().exp().tolist()
    del sd
sh = lambda s, l, h: F[s]['floored_share'].get(str(l), [0.0] * 16)[h]
def b5(s, l, h):
    v = F[s].get('below_minus5_share', {}).get(str(l))
    return None if v is None else v[h]
fmt = lambda x: 'n/a' if x is None else '%.4f' % x
layers = sorted({l for (s, l) in A})
allheads = [(l, h) for l in layers for h in range(16)]
heads = sorted({(l, h) for (l, h) in allheads if any(sh(s, l, h) > 0 for s in FS)}, key=lambda t: -sh(14000, *t))
print('heads outside layer 0 with any floored token at 7671-14000:', len(heads), '| at 14000:', sum(1 for t in heads if sh(14000, *t) > 0))
flags = []
for l, h in allheads:
    s = [sh(x, l, h) for x in FS]
    a = [A[(x, l)][h] for x in AS]
    g0, g1 = b5(7671, l, h), b5(14000, l, h)
    f1 = g0 is not None and g1 is not None and g1 >= g0 + 0.05
    f2 = a[1] > a[0] and a[2] > a[1] and a[3] > a[2] and a[3] / a[0] - 1 >= 0.05
    f3 = (s[3] - s[2] >= 0.03) and (s[4] - s[3] >= 0.03)
    if f1 or f2 or f3:
        flags.append((l, h, [n for n, f in (('g<-5 share +5 points vs 7671', f1), ('A up three times, >= 5% in total', f2), ('share +3 points twice', f3)) if f]))
    if ((l, h) in heads and (s[4] >= 0.001 or s[0] >= 0.005)) or f1 or f2 or f3:
        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f | g<-5 7671 %s 13000 %s 14000 %s | A 10000/12000/13000/14000 %s (%+.1f%%)%s' % (l, h, *s, fmt(g0), fmt(b5(13000, l, h)), fmt(g1), ' '.join('%.1f' % x for x in a), (a[3] / a[0] - 1) * 100, ' FLAG' if (f1 or f2 or f3) else ''))
print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in heads if sh(14000, l, h) > sh(7671, l, h) + 0.05], '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in heads if sh(7671, l, h) < 0.01 and sh(14000, l, h) > 0.01])
print('measurement-only flags (07:05 item 3):', flags)
print('largest A outside layer 0 at 14000:', sorted(((A[(14000, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4])
