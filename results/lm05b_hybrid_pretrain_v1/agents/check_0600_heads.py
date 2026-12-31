import json, torch
# Outside layer 0: every (layer, head) with floored tokens on the 20 sequences, its floored share at 7671/11000/12000/13000,
# its g < -5 share at 13000 and its A = exp(A_log) at 10000-13000; flags per the 03:10 decision, item 3.
D = '/root/autodl-tmp/lm05b_agents/'
F = {s: json.load(open(D + 'floor_all_%d.json' % s)) for s in (7671, 11000, 12000, 13000)}
C = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'
A = {}
for s in (10000, 11000, 12000, 13000):
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    for l in range(1, 24):
        k = 'blocks.%d.mixer.A_log' % l
        if k in sd:
            A[(s, l)] = sd[k].float().exp().tolist()
    del sd
sh = lambda s, l, h: F[s]['floored_share'].get(str(l), [0.0] * 16)[h]
heads = sorted({(int(l), h) for s in F for l, v in F[s]['floored_share'].items() for h, x in enumerate(v) if int(l) > 0 and x > 0}, key=lambda t: -sh(13000, *t))
print('heads outside layer 0 with any floored token at 7671/11000/12000/13000:', len(heads), '| at 13000:', sum(1 for t in heads if sh(13000, *t) > 0))
flags = []
for l, h in heads:
    s = [sh(x, l, h) for x in (7671, 11000, 12000, 13000)]
    b5 = F[13000]['below_minus5_share'].get(str(l), [0.0] * 16)[h]
    a = [A[(x, l)][h] for x in (10000, 11000, 12000, 13000)]
    f1 = (s[2] - s[1] >= 0.03) and (s[3] - s[2] >= 0.03)
    f2 = a[1] > a[0] and a[2] > a[1] and a[3] > a[2]
    if f1 or f2:
        flags.append((l, h, 'share +3 points twice' if f1 else '', 'A up three times' if f2 else ''))
    if s[3] >= 0.001 or s[0] >= 0.005:
        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f | g<-5 13000 %.4f | A 10000-13000 %s%s' % (l, h, *s, b5, ' '.join('%.1f' % x for x in a), ' FLAG' if (f1 or f2) else ''))
print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in heads if sh(13000, l, h) > sh(7671, l, h) + 0.05], '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in heads if sh(7671, l, h) < 0.01 and sh(13000, l, h) > 0.01])
print('measurement-only flags (item 3):', flags)
print('largest A outside layer 0 at 13000:', sorted(((A[(13000, l)][h], l, h) for l in range(1, 24) if (13000, l) in A for h in range(16)), reverse=True)[:4])
