# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_1010_flip.py (sha256 880ca767e438d621).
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
import sys, torch, numpy as np
from collections import Counter
torch.set_num_threads(3)
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
import lm05b.model.gdn as G
from tokenizers import Tokenizer
# Flip analysis for heads outside layer 0 flagged by the 07:05 rule (item 3): on the same 20 sequences as diag3,
# which positions moved onto / off the -20 floor between two checkpoints, what their g was before, and (new at 10:10)
# which positions moved into / out of g < -5.
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
FL = -float(cfg.gdn_g_floor) + 1e-4; NW = 4
HEADS = [tuple(int(y) for y in x.split(':')) for x in sys.argv[1].split(',')]
STEPS = [int(s) for s in sys.argv[2:]]
LAYERS = sorted({l for l, h in HEADS}); LAST = max(LAYERS)
ST = {'layer': None}; CAP = {}
orig = G.gdn_core
class Stop(Exception):
    pass
def core(q, k, v, g, beta, scale, backend=None):
    if ST['layer'] in LAYERS:
        CAP[ST['layer']] = g[0].detach().float().clone()
    return orig(q, k, v, g, beta, scale, backend)
G.gdn_core = core
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = []
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    for w in range(NW):
        seqs.append(torch.as_tensor(np.asarray(src.window(w))[:1024].astype(np.int64)).view(1, -1))
tk = Tokenizer.from_file('/root/autodl-tmp/tokenizer/tokenizer.json')
res = {}
for step in STEPS:
    m = LM(cfg)
    m.load_state_dict(torch.load(_CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True), strict=True)
    m = m.float().eval()
    for i, blk in enumerate(m.blocks):
        if blk.mixer.__class__.__name__ == 'GatedDeltaNet':
            blk.mixer.register_forward_pre_hook(lambda mod, inp, i=i: ST.__setitem__('layer', i))
            def post(mod, inp, out, i=i):
                ST['layer'] = None
                if i == LAST:
                    raise Stop()
            blk.mixer.register_forward_hook(post)
    acc = {l: [] for l in LAYERS}
    for x in seqs:
        CAP.clear()
        try:
            with torch.no_grad():
                m(x)
        except Stop:
            pass
        for l in LAYERS:
            acc[l].append(CAP[l])
    res[step] = {l: torch.stack(acc[l]) for l in LAYERS}
    del m
a, b = STEPS
toks = torch.cat([x.view(-1) for x in seqs])
pos = torch.arange(1024).repeat(len(seqs))
for l, h in HEADS:
    ga = res[a][l][:, :, h].reshape(-1); gb = res[b][l][:, :, h].reshape(-1)
    fa, fb = ga <= FL, gb <= FL
    new, out = fb & ~fa, fa & ~fb
    n = ga.numel()
    q = lambda t: [round(float(x), 2) for x in torch.quantile(t, torch.tensor([0.05, 0.5, 0.95]))] if t.numel() else []
    print('L%d h%d | floored %d %.4f -> %d %.4f | onto floor %.4f of positions, off floor %.4f | g at %d of the new ones: < -5 %.2f, quantiles 5/50/95%% %s | g at %d of the ones that left: quantiles %s' % (
        l, h, a, fa.float().mean(), b, fb.float().mean(), new.float().mean(), out.float().mean(), a, float((ga[new] < -5).float().mean()) if new.any() else float('nan'), q(ga[new]), b, q(gb[out])), flush=True)
    c = Counter(toks[new].tolist()).most_common(8)
    print('   most common tokens at new floor positions:', [(t, tk.decode([t]), k) for t, k in c], '| share at a separator (id 0): %.3f | mean position %.0f' % (float((toks[new] == 0).float().mean()) if new.any() else float('nan'), float(pos[new].float().mean()) if new.any() else float('nan')), flush=True)
    print('   g at %d for all positions: < -5 %.4f, quantiles %s; at %d: < -5 %.4f, quantiles %s' % (a, float((ga < -5).float().mean()), q(ga), b, float((gb < -5).float().mean()), q(gb)), flush=True)
    i5, o5 = (gb < -5) & ~(ga < -5), (ga < -5) & ~(gb < -5)
    print('   g < -5 in/out between %d and %d: into %.4f of positions, out of %.4f (net %+.4f)' % (a, b, float(i5.float().mean()), float(o5.float().mean()), float(i5.float().mean() - o5.float().mean())), flush=True)
