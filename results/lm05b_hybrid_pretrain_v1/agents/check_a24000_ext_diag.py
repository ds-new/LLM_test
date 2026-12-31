# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_1750_ext_diag.py (sha256 0e5c35b5bcfae157).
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
import sys, time, torch, numpy as np
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
import lm05b.model.layers as LY
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
SEP = cfg.sep_token_id
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = {}
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    seqs[name] = torch.as_tensor(np.asarray(src.window(0))[:1024].astype(np.int64)).view(1, -1)
CUR = {}
orig = LY.attention_diagnostics
def patched(q, k, scale, max_tokens=512):
    out = orig(q, k, scale, max_tokens)
    T = min(q.shape[1], max_tokens)
    qs = q[:1, :T].float().transpose(1, 2); ks = k[:1, :T].float().transpose(1, 2)
    if ks.shape[1] != qs.shape[1]:
        ks = ks.repeat_interleave(qs.shape[1] // ks.shape[1], dim=1)
    logits = (qs @ ks.transpose(-1, -2)) * scale
    doc = CUR['doc'][:T]; start = CUR['start'][:T]
    mask = torch.ones(T, T, dtype=torch.bool).tril() & (doc[:, None] == doc[None, :])
    L = logits.masked_fill(~mask, float('-inf'))
    head_max = L.amax(dim=(-1, -2))[0]
    vals = logits[0][:, mask].flatten()
    probs = L.softmax(-1)[0]
    t = torch.arange(T); keep = t > start
    sink_doc = probs[:, t[keep], start[keep]].mean().item() if keep.any() else float('nan')
    out.update(doc_max_logit=head_max.max().item(), doc_head_max_mean=head_max.mean().item(), doc_p999=torch.quantile(vals, 0.999).item(), doc_sink=sink_doc)
    return out
LY.attention_diagnostics = patched
print('extended fixed-sequence diagnostics: first 1024 tokens of val window 0 per domain (en/zh/code same as check_1340_fixed_diag.py); attention stats on the first 512 tokens, plain causal (as in training) and document-masked; CPU fp32, sdpa + torch GDN', flush=True)
for name, ids in seqs.items():
    x = ids[0]
    print('separators (id %d) per 512-token segment' % SEP, name, int((x[:512] == SEP).sum()), int((x[512:1024] == SEP).sum()), flush=True)
for step in [int(s) for s in sys.argv[1:]]:
    m = LM(cfg)
    m.load_state_dict(torch.load(_CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True), strict=True)
    m = m.float().eval()
    for name, ids in seqs.items():
        t0 = time.time()
        x = ids[0]; seg = (x == SEP).clone(); seg[0] = True
        idx = torch.arange(len(x)); CUR['doc'] = torch.cumsum(seg.int(), 0) - 1
        CUR['start'] = torch.cummax(torch.where(seg, idx, torch.zeros_like(idx)), 0).values
        with torch.no_grad():
            m.set_diagnostics(True)
            logits = m.forward(ids)
            lse = torch.logsumexp(logits, -1)
            d = m.collect_diagnostics()
            m.set_diagnostics(False)
        nll = torch.nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:]).item()
        g = lambda suf, r=1: {k.split('/')[1]: round(v, r) for k, v in sorted(d.items()) if k.endswith('/' + suf)}
        print(step, name, 'nll %.4f | logz %.2f | logit max %.1f min %.1f | %.0fs' % (nll, lse.mean().item(), logits.max().item(), logits.min().item(), time.time() - t0), flush=True)
        print(step, name, 'attn max_logit plain', g('max_logit'), '| doc-masked', g('doc_max_logit'), '| head-max mean (doc)', g('doc_head_max_mean'), '| p99.9 (doc)', g('doc_p999'), flush=True)
        print(step, name, 'sink plain', g('sink_share', 3), '| doc-start sink', g('doc_sink', 3), flush=True)
        print(step, name, 'decay_mean', g('decay_mean', 3), flush=True)
    del m
