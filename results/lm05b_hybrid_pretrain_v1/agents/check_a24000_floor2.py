# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_0200_floor2.py (sha256 2cbbb13eb0683de4).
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
import sys, json, numpy as np, torch, torch.nn.functional as F, yaml
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.data.loader import TokenSource
from tokenizers import Tokenizer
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
seen = freq > 0
tk = Tokenizer.from_file(R + '/tokenizer/tokenizer.json')
def gate(step):
    sd = torch.load(R + _CkptPath('/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True, mmap=True)
    E = sd['embed.weight'].float()
    h = E * torch.rsqrt(E.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + sd['blocks.0.input_norm.weight'].float())
    u = h @ sd['blocks.0.mixer.in_proj_a.weight'].float().T + sd['blocks.0.mixer.dt_bias'].float()
    g = (-sd['blocks.0.mixer.A_log'].float().exp().clamp(max=620.0) * F.softplus(u)).double().numpy()
    del sd
    return g
steps = [int(x) for x in sys.argv[1:]]
ref, prev, cur = steps[0], steps[-2], steps[-1]
G = {s: gate(s) for s in steps}
print('layer-0 gate per token id (it depends only on the token); token frequency = stage-1 mix, 256 windows per source as in check_0940_floor.py; %d of %d ids seen in the sample; floored = g <= -20 before the clamp' % (int(seen.sum()), V), flush=True)
out = {'steps': steps, 'heads': {}}
for hh in range(G[cur].shape[1]):
    fl = {s: (G[s][:, hh] <= -20.0) for s in steps}
    if not any(bool((fl[s] & seen).any()) for s in steps):
        continue
    share = {s: float((freq * fl[s]).sum()) for s in steps}
    b5 = {s: float((freq * (G[s][:, hh] < -5.0)).sum()) for s in steps}
    into = fl[cur] & ~fl[prev] & seen; outof = fl[prev] & ~fl[cur] & seen
    since = fl[cur] & ~fl[ref] & seen
    ws = float(freq[since].sum())
    closed = float((freq[since] * (G[ref][since, hh] < -5.0)).sum() / ws) if ws > 0 else float('nan')
    gq = np.percentile(G[ref][since, hh], [5, 50, 95]).round(1).tolist() if since.any() else []
    top = np.flatnonzero(into); top = top[np.argsort(-freq[top])][:10]
    toks = [(int(i), tk.decode([int(i)]), round(float(freq[i]) * 1e6, 1)) for i in top]
    rec = {'share': share, 'below_minus5': b5, 'into_n': int(into.sum()), 'into_w': float(freq[into].sum()), 'out_n': int(outof.sum()), 'out_w': float(freq[outof].sum()), 'since_ref_n': int(since.sum()), 'since_ref_w': ws, 'since_ref_closed_w': closed, 'since_ref_g_q05_50_95': gq, 'top_into': toks}
    out['heads'][hh] = rec
    print('head %d | floored share %s | g<-5 share %s' % (hh, {s: round(v, 4) for s, v in share.items()}, {s: round(v, 4) for s, v in b5.items()}), flush=True)
    print('   flips %d->%d: into floor %d ids (%.4f of tokens), out of floor %d ids (%.4f) | floored at %d but not at %d: %d ids (%.4f of tokens); of these, g at %d < -5 for %.3f by frequency; g at %d quantiles 5/50/95%% %s' % (prev, cur, rec['into_n'], rec['into_w'], rec['out_n'], rec['out_w'], cur, ref, rec['since_ref_n'], ws, ref, closed, ref, gq), flush=True)
    print('   top-10 by frequency newly floored %d->%d (id, text, per million): %s' % (prev, cur, toks), flush=True)
json.dump(out, open(R + '/lm05b_agents/floor2_%d.json' % cur, 'w'), ensure_ascii=False)

