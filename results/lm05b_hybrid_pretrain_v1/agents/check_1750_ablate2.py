import sys, time, torch, numpy as np
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
import lm05b.model.gdn as G
F = torch.nn.functional
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
step = int(sys.argv[1]); HEADS = [int(x) for x in sys.argv[2].split(',')]; VARS = sys.argv[3].split(',')
MODE = {'v': None, 'on': False}
orig_core = G.gdn_core
def core(q, k, v, g, beta, scale, backend=None):
    if MODE['on'] and MODE['v'] == 'keep':
        g = g.clone(); g[..., HEADS] = 0.0
    o = orig_core(q, k, v, g, beta, scale, backend)
    if MODE['on'] and MODE['v'] == 'zero':
        o = o.clone(); o[:, :, HEADS] = 0.0
    return o
G.gdn_core = core
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = []
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    for w in (0, 1):
        x = torch.as_tensor(np.asarray(src.window(w))[:1025].astype(np.int64)).view(1, -1)
        seqs.append((name, w, x))
m = LM(cfg)
m.load_state_dict(torch.load('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt' % step, map_location='cpu', weights_only=True), strict=True)
m = m.float().eval()
mix = m.blocks[0].mixer
mix.register_forward_pre_hook(lambda mod, inp: MODE.__setitem__('on', True))
mix.register_forward_hook(lambda mod, inp, out: MODE.__setitem__('on', False))
print('ablation of layer-0 GDN heads %s at step %d; same 10 windows as check_1750_ablate.py; variants %s' % (HEADS, step, VARS), flush=True)
for v in VARS:
    MODE['v'] = None if v == 'base' else v
    t0 = time.time(); res = {}
    for name, w, x in seqs:
        with torch.no_grad():
            lg = m(x[:, :1024])
        res[(name, w)] = F.cross_entropy(lg[0], x[0, 1:]).item()
    per = {name: round(float(np.mean([res[(name, w)] for w in (0, 1)])), 4) for name, _ in P}
    print(step, v, 'NLL per domain (mean of 2 windows)', per, '| overall %.4f | %.0fs' % (float(np.mean(list(per.values()))), time.time() - t0), flush=True)
