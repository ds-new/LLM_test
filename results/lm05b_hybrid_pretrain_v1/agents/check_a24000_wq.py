# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_1750_wq.py (sha256 85ca435a40a121bd).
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
for s in [int(x) for x in sys.argv[1:]]:
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    w = sd['final_norm.weight'].float(); E = sd['embed.weight'].float(); n = E.norm(dim=1)
    print(s, 'final_norm gain (1+w) mean %.4f min %.4f max %.4f | embed row norm mean %.4f p99 %.3f max %.3f | norm of mean row %.4f' % ((1+w).mean(), (1+w).min(), (1+w).max(), n.mean(), n.quantile(0.99), n.max(), E.mean(0).norm()), flush=True)
    out = []
    for l in (7, 11, 15, 19):
        q = sd['blocks.%d.mixer.q_norm.weight' % l].float(); k = sd['blocks.%d.mixer.k_norm.weight' % l].float()
        out.append('L%02d q(1+w) mean %.3f max %.3f | k mean %.3f max %.3f' % (l, (1+q).mean(), (1+q).max(), (1+k).mean(), (1+k).max()))
    print(s, ' || '.join(out), flush=True)
    a = sd['blocks.0.mixer.in_proj_a.weight'].float()
    print(s, 'layer-0 in_proj_a row norms by head:', [round(float(x), 1) for x in a.norm(dim=1)], flush=True)
    del sd, E, n, w
