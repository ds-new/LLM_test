# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_0200_swap.py (sha256 45865e0ca417d259).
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
import sys, numpy as np, torch, torch.nn.functional as F, yaml
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.data.loader import TokenSource
torch.set_num_threads(3)
R = '/root/autodl-tmp'
dcfg = yaml.safe_load(open(R + '/lm05b/configs/data/stage1_mix_en55.yaml'))
V = 65536
freq = np.zeros(V); wsum = sum(float(s['weight']) for s in dcfg['sources'])
for s in dcfg['sources']:
    src = TokenSource(s['name'], s['path'], 4096)
    c = np.zeros(V); n = 0
    for w in range(min(src.n_windows, 256)):
        t = np.asarray(src.window(w), dtype=np.int64); c += np.bincount(t, minlength=V)[:V]; n += len(t)
    freq += float(s['weight']) / wsum * c / n
fr = torch.tensor(freq, dtype=torch.float64)
K = ['embed.weight', 'blocks.0.input_norm.weight', 'blocks.0.mixer.in_proj_a.weight', 'blocks.0.mixer.dt_bias', 'blocks.0.mixer.A_log']
def load(step):
    sd = torch.load(R + _CkptPath('/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True, mmap=True)
    out = {k: sd[k].double().clone() for k in K}
    del sd
    return out
S = [int(x) for x in sys.argv[1:]]
P = {s: load(s) for s in S}
def hin(p):
    E = p['embed.weight']
    return E * torch.rsqrt(E.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + p['blocks.0.input_norm.weight'])
H = {s: hin(P[s]) for s in S}
heads = [0, 4, 5, 11, 14]
print('swap experiment: layer-0 input side (embed, blocks.0.input_norm) from one checkpoint, gate side (in_proj_a, dt_bias, A_log; A capped at 620) from another; floored share weighted by stage-1 token frequency (as check_0940_floor.py)', flush=True)
for si in S:
    for sg in S:
        p = P[sg]
        u = H[si] @ p['blocks.0.mixer.in_proj_a.weight'].T + p['blocks.0.mixer.dt_bias']
        g = -p['blocks.0.mixer.A_log'].exp().clamp(max=620.0) * F.softplus(u)
        share = (fr[:, None] * (g <= -20.0).double()).sum(0)
        print('input %d x gate %d floored share:' % (si, sg), {h: round(float(share[h]), 4) for h in heads}, flush=True)
for si in S:
    hbar = (fr[:, None] * H[si]).sum(0)
    for sg in S:
        w = P[sg]['blocks.0.mixer.in_proj_a.weight']
        db = P[sg]['blocks.0.mixer.dt_bias']
        print('input %d x gate %d: |hbar| %.4f; per head w.hbar / cos(w, hbar) / dt_bias:' % (si, sg, float(hbar.norm())), {h: (round(float(w[h] @ hbar), 3), round(float((w[h] @ hbar) / (w[h].norm() * hbar.norm())), 4), round(float(db[h]), 3)) for h in heads}, flush=True)
a, b = S[0], S[-1]
for h in heads:
    pb = P[b]; pa = P[a]
    ub = H[b] @ pb['blocks.0.mixer.in_proj_a.weight'][h] + pb['blocks.0.mixer.dt_bias'][h]
    ua_in = H[a] @ pb['blocks.0.mixer.in_proj_a.weight'][h] + pb['blocks.0.mixer.dt_bias'][h]
    ua = H[a] @ pa['blocks.0.mixer.in_proj_a.weight'][h] + pa['blocks.0.mixer.dt_bias'][h]
    d_in = float((fr * (ub - ua_in)).sum()); d_gate = float((fr * (ua_in - ua)).sum())
    print('head %d: frequency-weighted mean u %d %.3f -> %d %.3f; change from the input side %.3f, from the gate side %.3f' % (h, a, float((fr * ua).sum()), b, float((fr * ub).sum()), d_in, d_gate), flush=True)

