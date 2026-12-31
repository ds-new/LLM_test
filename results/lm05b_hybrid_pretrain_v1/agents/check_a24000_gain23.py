# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_2240_gain23.py (sha256 dd785a87ade84b1a).
# Changed lines: the checkpoint path literal wrapped by the path map; the two steps (P, N); every other line is the source's.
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
import torch
for s in (23000, 24000):
    sd = torch.load(_CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt') % s, map_location='cpu', weights_only=True, mmap=True)
    g = 1.0 + sd['blocks.23.pre_mlp_norm.weight'].float()
    print(s, 'L23 pre_mlp_norm gain (1+w) mean %.4f min %.4f max %.4f' % (g.mean(), g.min(), g.max()))
    del sd

