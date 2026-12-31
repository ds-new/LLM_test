# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_2155_diag3.py (sha256 8f327b96c6680623).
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
import sys, json, torch, numpy as np
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
import lm05b.model.gdn as G
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
FL = -float(cfg.gdn_g_floor) + 1e-4; NW = 4
ST = {'layer': None}; REC = {}; REC5 = {}
orig_core = G.gdn_core
def core(q, k, v, g, beta, scale, backend=None):
    if ST['layer'] is not None:
        REC.setdefault(ST['layer'], []).append((g <= FL).float().mean(dim=(0, 1)))
        REC5.setdefault(ST['layer'], []).append((g < -5.0).float().mean(dim=(0, 1)))
    return orig_core(q, k, v, g, beta, scale, backend)
G.gdn_core = core
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = []
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    for w in range(NW):
        seqs.append(torch.as_tensor(np.asarray(src.window(w))[:1024].astype(np.int64)).view(1, -1))
for step in [int(s) for s in sys.argv[1:]]:
    m = LM(cfg)
    m.load_state_dict(torch.load(_CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True), strict=True)
    m = m.float().eval()
    gdn = []
    for i, blk in enumerate(m.blocks):
        if blk.mixer.__class__.__name__ == 'GatedDeltaNet':
            gdn.append(i)
            blk.mixer.register_forward_pre_hook(lambda mod, inp, i=i: ST.__setitem__('layer', i))
            blk.mixer.register_forward_hook(lambda mod, inp, out: ST.__setitem__('layer', None))
    REC.clear(); REC5.clear()
    for x in seqs:
        with torch.no_grad():
            m(x)
    fs = {l: torch.stack(REC[l]).mean(0).tolist() for l in gdn}
    f5 = {l: torch.stack(REC5[l]).mean(0).tolist() for l in gdn}
    json.dump({'step': step, 'sequences': len(seqs), 'floored_share': fs, 'below_minus5_share': f5}, open('/root/autodl-tmp/lm05b_agents/floor_all_%d.json' % step, 'w'))
    top = sorted(((v, l, h) for l in gdn if l != 0 for h, v in enumerate(fs[l])), reverse=True)[:6]
    print(step, 'top floored shares outside layer 0 (share, layer, head):', [(round(v, 4), l, h) for v, l, h in top], flush=True)
    print(step, 'number of (layer, head) outside layer 0 above 1%%: %d; with any floored token: %d' % (sum(1 for l in gdn if l != 0 for v in fs[l] if v > 0.01), sum(1 for l in gdn if l != 0 for v in fs[l] if v > 0)), flush=True)
    print(step, 'layer 0 floored share per head:', [round(v, 3) for v in fs[0]], '| g < -5 share per head:', [round(v, 3) for v in f5[0]], flush=True)
    del m
