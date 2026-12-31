import torch, sys
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
attrs = {k: getattr(cfg, k) for k in dir(cfg) if ('rope' in k or 'rot' in k or 'head_dim' in k) and not k.startswith('_')}
print('config:', attrs, flush=True)
C = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'
res = {}
for s in (9000, 10000):
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    for l in (3, 7, 11, 15, 19, 23):
        q = 1 + sd['blocks.%d.mixer.q_norm.weight' % l].float(); k = 1 + sd['blocks.%d.mixer.k_norm.weight' % l].float()
        p = q * k; top = torch.topk(p, 3)
        res[(s, l)] = (float(p.max()), int(top.indices[0]))
        print(s, 'L%02d' % l, 'dims %d | q mean %.3f max %.3f | k mean %.3f max %.3f | max(q*k) %.3f at ch %s | top3 ch %s | max(q)*max(k) %.3f' % (q.numel(), q.mean(), q.max(), k.mean(), k.max(), p.max(), int(top.indices[0]), top.indices.tolist(), q.max() * k.max()), flush=True)
    w = 1 + sd['blocks.23.pre_mlp_norm.weight'].float(); f = 1 + sd['final_norm.weight'].float()
    print(s, 'blocks.23.pre_mlp_norm gain mean %.4f min %.4f max %.4f | final_norm gain mean %.4f' % (w.mean(), w.min(), w.max(), f.mean()), flush=True)
    del sd
for l in (3, 7, 11, 15, 19, 23):
    a, b = res[(9000, l)], res[(10000, l)]
    print('L%02d per-channel max(q*k) 9000 -> 10000: %.3f -> %.3f (%+.1f%%), channel %d -> %d' % (l, a[0], b[0], 100 * (b[0] / a[0] - 1), a[1], b[1]), flush=True)
