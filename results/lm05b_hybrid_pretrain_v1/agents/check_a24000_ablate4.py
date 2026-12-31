# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_1415_ablate4.py (sha256 59549304472ffcaa).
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
import sys, time, json, torch, numpy as np
# check_0200_ablate4.py with the 11:15 rule 2: the positive control pos replaces this run's cf fraction of floored pairs
# (not a fixed 20.6%), and each variant also reports its mean cost per replaced (token, head) pair.
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
import lm05b.model.gdn as G
F = torch.nn.functional
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
step = int(sys.argv[1]); VARS = sys.argv[2].split(','); NW = int(sys.argv[3]) if len(sys.argv) > 3 else 8
REF = 7671
P_POS = None   # 11:15 decision, rule 2: pos uses this run's counterfactual fraction (cf runs first and sets it)
FL = -float(cfg.gdn_g_floor) + 1e-4
C = _CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt')
ST = {'v': None, 'on': False, 'cap': None, 'gref': None, 'gen': None, 'nnew': 0, 'nfl': 0}
class Stop(Exception):
    pass
orig_core = G.gdn_core
def core(q, k, v, g, beta, scale, backend=None):
    if not ST['on']:
        return orig_core(q, k, v, g, beta, scale, backend)
    if ST['cap'] is not None:
        ST['cap'].append(g.detach().clone())
        raise Stop()
    if ST['v'] == 'cf':
        gr = ST['gref']
        newly = (g <= FL) & (gr > FL)
        ST['nnew'] += int(newly.sum()); ST['nfl'] += int((g <= FL).sum())
        g = torch.where(newly, gr, g)
    elif ST['v'] in ('pos', 'posall'):
        fl = g <= FL
        sel = fl & (torch.rand(g.shape, generator=ST['gen']) < P_POS) if ST['v'] == 'pos' else fl
        ST['nnew'] += int(sel.sum()); ST['nfl'] += int(fl.sum())
        g = torch.where(sel, torch.zeros_like(g), g)
    return orig_core(q, k, v, g, beta, scale, backend)
G.gdn_core = core
def load(s):
    m = LM(cfg)
    m.load_state_dict(torch.load(C % s, map_location='cpu', weights_only=True), strict=True)
    m = m.float().eval()
    mix = m.blocks[0].mixer
    mix.register_forward_pre_hook(lambda mod, inp: ST.__setitem__('on', True))
    mix.register_forward_hook(lambda mod, inp, out: ST.__setitem__('on', False))
    return m
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = []
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    for w in range(NW):
        x = torch.as_tensor(np.asarray(src.window(w))[:1025].astype(np.int64)).view(1, -1)
        seqs.append((name, w, x))
m = load(step)
mref = load(REF) if 'cf' in VARS else None
base = json.load(open('/root/autodl-tmp/lm05b_agents/ablate3_%d.json' % step))['res']['base']
VARS = sorted(VARS, key=lambda v: v != 'cf')   # cf first, so pos can take its fraction
print('step %d, variants %s, %d windows x 1024 tokens per domain; pos = a random share of floored layer-0 (token, head) pairs set to g = 0 (seeded per window), the share being this run\'s cf fraction; posall = every floored layer-0 (token, head) pair set to g = 0; paired against base from ablate3_%d.json' % (step, VARS, NW, step), flush=True)
out = {'step': step, 'nw': NW, 'res': {'base': base}, 'replaced': {}}
for v in VARS:
    t0 = time.time(); res = {}
    ST['nnew'] = 0; ST['nfl'] = 0
    if v == 'pos' and P_POS is None:
        raise SystemExit('pos needs cf in the same run (its fraction sets pos)')
    for i, (name, w, x) in enumerate(seqs):
        with torch.no_grad():
            if v == 'cf':
                ST['cap'] = []
                try:
                    mref(x[:, :1024])
                except Stop:
                    pass
                ST['on'] = False
                ST['gref'] = ST['cap'][0]; ST['cap'] = None
            if v == 'pos':
                ST['gen'] = torch.Generator().manual_seed(20261228 + i)
            ST['v'] = v
            lg = m(x[:, :1024])
            ST['v'] = None
        res['%s_%d' % (name, w)] = F.cross_entropy(lg[0], x[0, 1:]).item()
    out['res'][v] = res
    out['replaced'][v] = [ST['nnew'], ST['nfl']]
    if v == 'cf':
        P_POS = ST['nnew'] / ST['nfl']; out['p_pos'] = P_POS
        print(step, 'cf fraction %.4f (%d of %d floored pairs) -> pos uses it' % (P_POS, ST['nnew'], ST['nfl']), flush=True)
    per = {name: round(float(np.mean([res['%s_%d' % (name, w)] for w in range(NW)])), 4) for name, _ in P}
    print(step, v, 'NLL per domain (mean of %d windows)' % NW, per, '| overall %.4f | %.0fs | replaced %d of %d floored (token, head) pairs' % (float(np.mean(list(per.values()))), time.time() - t0, ST['nnew'], ST['nfl']), flush=True)
    json.dump(out, open('/root/autodl-tmp/lm05b_agents/ablate4v2_%d_%s.json' % (step, '-'.join(VARS)), 'w'))
b = base
for v in VARS:
    r = out['res'][v]
    for name, _ in P:
        dd = [r['%s_%d' % (name, w)] - b['%s_%d' % (name, w)] for w in range(NW)]
        print(step, v, name, 'paired diff mean %.4f se %.4f' % (np.mean(dd), np.std(dd, ddof=1) / np.sqrt(NW)), flush=True)
    dd = [np.mean([r['%s_%d' % (name, w)] - b['%s_%d' % (name, w)] for name, _ in P]) for w in range(NW)]
    print(step, v, 'overall paired diff mean %.4f se %.4f' % (np.mean(dd), np.std(dd, ddof=1) / np.sqrt(NW)), flush=True)

    tot = sum((r['%s_%d' % (name, w)] - b['%s_%d' % (name, w)]) * 1024 for name, _ in P for w in range(NW))
    print(step, v, 'mean cost per replaced (token, head) pair %.3e nats (%.4f nats summed over %d predicted tokens / %d replaced pairs)' % (tot / max(out['replaced'][v][0], 1), tot, 1024 * NW * len(P), out['replaced'][v][0]), flush=True)
