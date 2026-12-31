import torch, sys
# Every QK gain component (rotary pairs i/i+32 as max(1+wq)*max(1+wk); non-rotary channels as (1+wq)*(1+wk))
# at three checkpoints; flags components that rose > 5% in both 1000-step intervals (03:10 decision, item 4).
C = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'
STEPS = [int(x) for x in sys.argv[1:]]
ROT = 64; HALF = ROT // 2
val = {}
for s in STEPS:
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    for l in (3, 7, 11, 15, 19, 23):
        q = 1 + sd['blocks.%d.mixer.q_norm.weight' % l].float(); k = 1 + sd['blocks.%d.mixer.k_norm.weight' % l].float()
        pr = torch.maximum(q[:HALF], q[HALF:ROT]) * torch.maximum(k[:HALF], k[HALF:ROT])
        pn = q[ROT:] * k[ROT:]
        val[(s, l)] = torch.cat([pr, pn]).numpy()
    del sd
a, b, c = STEPS
for l in (3, 7, 11, 15, 19, 23):
    va, vb, vc = val[(a, l)], val[(b, l)], val[(c, l)]
    top = vc.max()
    r1 = vb / va - 1; r2 = vc / vb - 1
    idx = [i for i in range(len(vc)) if r1[i] > 0.05 and r2[i] > 0.05]
    name = lambda i: ('pair %d/%d' % (i, i + HALF)) if i < HALF else ('ch %d' % (ROT + i - HALF))
    big = [i for i in idx if vc[i] >= 0.5 * top]
    print('L%02d bound %.3f | components rising >5%% twice: %d (of %d), of which >= 50%% of the bound: %d' % (l, top, len(idx), len(vc), len(big)), flush=True)
    for i in sorted(idx, key=lambda i: -vc[i])[:8]:
        print('   %s %.3f -> %.3f -> %.3f (%+.1f%%, %+.1f%%) share of bound %.2f' % (name(i), va[i], vb[i], vc[i], 100 * r1[i], 100 * r2[i], vc[i] / top), flush=True)
