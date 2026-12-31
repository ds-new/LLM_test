import sys, numpy as np, torch, torch.nn.functional as F, yaml
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.data.loader import TokenSource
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
    print('source', s['name'], 'weight', s['weight'], 'tokens sampled', n, flush=True)
fr = torch.tensor(freq, dtype=torch.float64)
for step in sys.argv[1:]:
    sd = torch.load(R + '/runs/a800x2_s1/ckpt/step_%08d/model.pt' % int(step), map_location='cpu', weights_only=True, mmap=True)
    E = sd['embed.weight'].float()
    h = E * torch.rsqrt(E.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + sd['blocks.0.input_norm.weight'].float())
    a = h @ sd['blocks.0.mixer.in_proj_a.weight'].float().T
    u = a + sd['blocks.0.mixer.dt_bias'].float()
    A = sd['blocks.0.mixer.A_log'].float().exp()
    g = -A.clamp(max=620.0) * F.softplus(u)
    sat = (g <= -20.0).double()
    frac = (fr[:, None] * sat).sum(0)
    gm = (fr[:, None] * g.clamp(min=-20.0).double()).sum(0)
    print('step', step, 'layer-0 share of tokens (by stage-1 frequency) at the -20 floor, per head:', [round(float(x), 3) for x in frac], flush=True)
    print('step', step, 'mean floored log-decay per head:', [round(float(x), 2) for x in gm], flush=True)
    def wq(x, qs):
        o = np.argsort(x); c = np.cumsum(freq[o]); c /= c[-1]
        return [round(float(x[o][np.searchsorted(c, q)]), 2) for q in qs]
    print('step', step, 'a_proj(x) frequency-weighted 5/50/95% quantiles, heads 0 4 5 11 14:', [wq(a[:, hh].numpy(), [0.05, 0.5, 0.95]) for hh in (0, 4, 5, 11, 14)], flush=True)
    del sd
