# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_0850_logit6.py (sha256 c6fc93d37bcfd3a1).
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
# Six attention layers on the 20 sequences (first 1024 tokens of 4 val windows per domain, causal + document mask):
# per-head max logit, its mean over sequences and heads, exact p99.9 of all masked logits (mean over sequences)
# and the global max with its position. 12-28 07:05 decision item (4): extra measurements are triggered by these
# (head-max mean or p99.9 > +3% per 1000 steps, or global max > +1.5); options are recommended only above +5%.
# Usage: python check_0850_logit6.py STEP [STEP ...]; with two or more steps the last two are compared.
import sys, json, torch, numpy as np
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
import lm05b.model.layers as LY
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
SEP = int(cfg.sep_token_id); NW = 4
ATT = (3, 7, 11, 15, 19, 23)
STEPS = [int(s) for s in sys.argv[1:]]
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = []
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    for w in range(NW):
        seqs.append((name, w, torch.as_tensor(np.asarray(src.window(w))[:1024].astype(np.int64)).view(1, -1)))
class Stop(Exception):
    pass
res = {}
for step in STEPS:
    m = LM(cfg)
    m.load_state_dict(torch.load(_CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True), strict=True)
    m = m.float().eval()
    CAP = {}
    hooks = []
    for i in ATT:
        mix = m.blocks[i].mixer
        assert hasattr(mix, 'rope') and hasattr(mix, 'q_norm'), i
        def qh(mod, inp, out, i=i):
            CAP[(i, 'q')] = out.detach().float()
        def kh(mod, inp, out, i=i):
            CAP[(i, 'k')] = out.detach().float()
            if i == ATT[-1]:
                raise Stop()
        hooks.append(mix.q_norm.register_forward_hook(qh))
        hooks.append(mix.k_norm.register_forward_hook(kh))
    acc = {i: {'hm': [], 'p999': [], 'best': (-1e9, '')} for i in ATT}
    for name, w, x in seqs:
        CAP.clear()
        try:
            with torch.no_grad():
                m(x)
        except Stop:
            pass
        xs = x[0]; T = xs.numel()
        seg = (xs == SEP).clone(); seg[0] = True
        doc = torch.cumsum(seg.int(), 0) - 1
        mask = torch.ones(T, T, dtype=torch.bool).tril() & (doc[:, None] == doc[None, :])
        for i in ATT:
            mix = m.blocks[i].mixer
            q, k = CAP[(i, 'q')], CAP[(i, 'k')]
            cos, sin = mix.rope.get(T, q.device)
            qr = LY.apply_partial_rope(q, cos, sin)[0].transpose(0, 1)
            kr = LY.apply_partial_rope(k, cos, sin)[0].transpose(0, 1)
            if mix.Hkv != mix.H:
                kr = kr.repeat_interleave(mix.H // mix.Hkv, dim=0)
            logits = (qr @ kr.transpose(-1, -2)) * mix.scale
            L = logits.masked_fill(~mask, float('-inf'))
            acc[i]['hm'].append(L.amax(dim=(-1, -2)))
            acc[i]['p999'].append(torch.quantile(logits[:, mask].flatten(), 0.999).item())
            v, idx = L.flatten().max(0)
            if v.item() > acc[i]['best'][0]:
                h_, rem = divmod(idx.item(), T * T); i_, j_ = divmod(rem, T)
                acc[i]['best'] = (v.item(), '%s_%d head %d (query %d, key %d%s)' % (name, w, h_, i_, j_, ', key is a separator' if int(xs[j_]) == SEP else ''))
    out = {}
    for i in ATT:
        HM = torch.stack(acc[i]['hm'])
        r = {'head_max_mean': HM.mean().item(), 'p999_mean': float(np.mean(acc[i]['p999'])), 'global_max': acc[i]['best'][0],
             'where': acc[i]['best'][1], 'per_head_max': [round(float(v), 3) for v in HM.amax(0)]}
        out['L%02d' % i] = r
        print(step, 'L%02d head-max mean %.3f | p99.9 %.3f | global max %.2f at %s' % (i, r['head_max_mean'], r['p999_mean'], r['global_max'], r['where']), flush=True)
    res[str(step)] = out
    for h in hooks:
        h.remove()
    del m
json.dump(res, open('/root/autodl-tmp/lm05b_agents/logit6_%s.json' % '_'.join(map(str, STEPS)), 'w'), indent=1)
if len(STEPS) >= 2:
    a, b = STEPS[-2], STEPS[-1]
    per = 1000.0 / (b - a)
    for key in res[str(b)]:
        A, B = res[str(a)][key], res[str(b)][key]
        dh = (B['head_max_mean'] / A['head_max_mean'] - 1) * 100 * per
        dp = (B['p999_mean'] / A['p999_mean'] - 1) * 100 * per
        dg = (B['global_max'] - A['global_max']) * per
        flags = []
        if dh > 3 or dp > 3 or dg > 1.5:
            flags.append('extra measurement (07:05 item 4a)')
        if dh > 5 or dp > 5:
            flags.append('adoption line for options (item 4b)')
        print('%d->%d %s head-max mean %+.2f%% | p99.9 %+.2f%% | global max %+.2f per 1000 steps | %s' % (a, b, key, dh, dp, dg, '; '.join(flags) if flags else 'no flag'), flush=True)
