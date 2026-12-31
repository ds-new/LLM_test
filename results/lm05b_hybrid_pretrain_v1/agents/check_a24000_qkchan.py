# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_2155_qkchan.py (sha256 65bc6c8c2123860b).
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
sys.path.insert(0, '/root/autodl-tmp/lm05b')
C = _CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt')
STEPS = [int(x) for x in sys.argv[1:]]
res = {}
for s in STEPS:
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    for l in (3, 7, 11, 15, 19, 23):
        q = 1 + sd['blocks.%d.mixer.q_norm.weight' % l].float(); k = 1 + sd['blocks.%d.mixer.k_norm.weight' % l].float()
        p = q * k; top = torch.topk(p, 3)
        res[(s, l)] = (float(p.max()), int(top.indices[0]))
        print(s, 'L%02d' % l, 'q mean %.3f max %.3f | k mean %.3f max %.3f | max(q*k) %.3f at ch %d | top3 ch %s | max(q)*max(k) %.3f' % (q.mean(), q.max(), k.mean(), k.max(), p.max(), int(top.indices[0]), top.indices.tolist(), q.max() * k.max()), flush=True)
    w = 1 + sd['blocks.23.pre_mlp_norm.weight'].float(); f = 1 + sd['final_norm.weight'].float()
    print(s, 'blocks.23.pre_mlp_norm gain mean %.4f min %.4f max %.4f | final_norm gain mean %.4f' % (w.mean(), w.min(), w.max(), f.mean()), flush=True)
    del sd
a0, a1 = STEPS[0], STEPS[-1]
for l in (3, 7, 11, 15, 19, 23):
    a, b = res[(a0, l)], res[(a1, l)]
    print('L%02d per-channel max(q*k) %d -> %d: %.3f -> %.3f (%+.1f%%), channel %d -> %d' % (l, a0, a1, a[0], b[0], 100 * (b[0] / a[0] - 1), a[1], b[1]), flush=True)
