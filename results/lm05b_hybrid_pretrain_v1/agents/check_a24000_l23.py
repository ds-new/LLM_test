# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_0200_l23.py (sha256 849c484ec2fd8f42).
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
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
import lm05b.model.layers as LY
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
SEP = int(cfg.sep_token_id); NW = 4
LAYER = int(sys.argv[1]); CH = int(sys.argv[2]); STEPS = [int(s) for s in sys.argv[3:]]
CH2 = CH + 32 if CH < 32 else (CH - 32 if CH < 64 else CH)
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = []
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    for w in range(NW):
        seqs.append((name, w, torch.as_tensor(np.asarray(src.window(w))[:1024].astype(np.int64)).view(1, -1)))
class Stop(Exception):
    pass
torch.manual_seed(0)
for step in STEPS:
    m = LM(cfg)
    m.load_state_dict(torch.load(_CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True), strict=True)
    m = m.float().eval()
    mix = m.blocks[LAYER].mixer
    CAP = {}
    def qh(mod, inp, out):
        CAP['q'] = out.detach().float()
    def kh(mod, inp, out):
        CAP['k'] = out.detach().float()
        raise Stop()
    mix.q_norm.register_forward_hook(qh); mix.k_norm.register_forward_hook(kh)
    H, Hkv, scale = mix.H, mix.Hkv, mix.scale
    hmax = None; hml = []; p999 = []; best = (-1e9, None); es = []; en = []
    for name, w, x in seqs:
        try:
            with torch.no_grad():
                m(x)
        except Stop:
            pass
        q, k = CAP['q'], CAP['k']
        T = q.shape[1]
        cos, sin = mix.rope.get(T, q.device)
        qr = LY.apply_partial_rope(q, cos, sin)[0].transpose(0, 1)
        kr = LY.apply_partial_rope(k, cos, sin)[0].transpose(0, 1)
        if Hkv != H:
            kr = kr.repeat_interleave(H // Hkv, dim=0)
        logits = (qr @ kr.transpose(-1, -2)) * scale
        xs = x[0]; seg = (xs == SEP).clone(); seg[0] = True
        doc = torch.cumsum(seg.int(), 0) - 1
        mask = torch.ones(T, T, dtype=torch.bool).tril() & (doc[:, None] == doc[None, :])
        L = logits.masked_fill(~mask, float('-inf'))
        hm = L.amax(dim=(-1, -2)); hml.append(hm); hmax = hm if hmax is None else torch.maximum(hmax, hm)
        vals = logits[:, mask].flatten()
        p999.append(torch.quantile(vals[torch.randperm(vals.numel())[:2000000]], 0.999).item())
        v, idx = L.flatten().max(0)
        if v.item() > best[0]:
            h_, rem = divmod(idx.item(), T * T); i_, j_ = divmod(rem, T)
            c = qr[h_, i_] * kr[h_, j_] * scale
            best = (v.item(), '%s_%d head %d (query %d, key %d%s)' % (name, w, h_, i_, j_, ', key is a separator' if int(xs[j_]) == SEP else ''), (c[CH] + (c[CH2] if CH2 != CH else 0)).item(), c.sum().item(), torch.topk(c, 3).indices.tolist())
        e = k[0].pow(2); e = e / e.sum(-1, keepdim=True)
        sp = (xs == SEP)
        if sp.any():
            es.append(e[sp].reshape(-1, e.shape[-1]))
        en.append(e[~sp].reshape(-1, e.shape[-1]))
    HM = torch.stack(hml)
    print(step, 'L%02d (%d heads) per-head max logit over %d sequences, causal + doc mask, 1024 tokens:' % (LAYER, H, len(seqs)), [round(float(v), 1) for v in hmax], '| mean of per-sequence head maxima %.2f | p99.9 (mean over sequences) %.2f' % (HM.mean().item(), float(np.mean(p999))), flush=True)
    print(step, 'L%02d global max %.2f at %s; channel %d (with its rotary partner) contributes %.2f of the %.2f scaled dot product; top3 channels %s' % ((LAYER,) + best[:1] + best[1:2] + (CH,) + best[2:]), flush=True)
    ES = torch.cat(es).mean(0); EN = torch.cat(en).mean(0)
    print(step, 'L%02d k energy share at separators: ch%d %.4f (rank %d of %d), top5 %s | other positions: ch%d %.4f, top5 %s' % (LAYER, CH, ES[CH], int((ES > ES[CH]).sum()) + 1, ES.numel(), torch.topk(ES, 5).indices.tolist(), CH, EN[CH], torch.topk(EN, 5).indices.tolist()), flush=True)
    print(step, 'L%02d pair (%d, %d) k energy share: separators %.4f (ch%d %.4f, ch%d %.4f) | other positions %.4f' % (LAYER, CH, CH2, ES[CH] + (ES[CH2] if CH2 != CH else 0), CH, ES[CH], CH2, ES[CH2], EN[CH] + (EN[CH2] if CH2 != CH else 0)), flush=True)
    del m
