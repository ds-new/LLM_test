# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_2155_qkchan2.py (sha256 57a9ac3e0e177e11).
# Changed lines: the checkpoint path literal wrapped by the path map; every other line is the source's.
# >>> checkpoint path map (mk_anneal.py)
# Steps <= 22889 are stage 1 (runs/a800x2_s1), later steps the anneal (runs/a800x2_anneal, same model config and
# checkpoint format); '%' on the wrapped path literal picks the directory by the step it formats.
class _CkptPath(str):
    def __mod__(self, arg):
        path = str.__mod__(self, arg)
        step = int(arg[0] if isinstance(arg, tuple) else arg)
        if step <= 22889:
            return path
        assert path.count('/runs/a800x2_s1/') == 1, path
        return path.replace('/runs/a800x2_s1/', '/runs/a800x2_anneal/')
# <<< checkpoint path map
import torch, sys
C = _CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt')
STEPS = [int(x) for x in sys.argv[1:]]
ROT = 64; HALF = ROT // 2
res = {}
for s in STEPS:
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    for l in (3, 7, 11, 15, 19, 23):
        q = 1 + sd['blocks.%d.mixer.q_norm.weight' % l].float(); k = 1 + sd['blocks.%d.mixer.k_norm.weight' % l].float()
        pr = torch.maximum(q[:HALF], q[HALF:ROT]) * torch.maximum(k[:HALF], k[HALF:ROT])
        pn = q[ROT:] * k[ROT:]
        a, b = float(pr.max()), float(pn.max())
        ia, ib = int(pr.argmax()), ROT + int(pn.argmax())
        res[(s, l)] = (max(a, b), ('pair %d/%d' % (ia, ia + HALF)) if a >= b else ('ch %d' % ib))
        print(s, 'L%02d rotary pair bound %.3f (pair %d/%d) | non-rotary max %.3f (ch %d)' % (l, a, ia, ia + HALF, b, ib), flush=True)
    del sd
a0, a1 = STEPS[0], STEPS[-1]
for l in (3, 7, 11, 15, 19, 23):
    x, y = res[(a0, l)], res[(a1, l)]
    print('L%02d gain bound %d -> %d: %.3f -> %.3f (%+.1f%%), %s -> %s' % (l, a0, a1, x[0], y[0], 100 * (y[0] / x[0] - 1), x[1], y[1]), flush=True)
