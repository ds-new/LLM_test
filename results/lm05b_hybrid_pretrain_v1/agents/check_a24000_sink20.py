# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_2240_sink20.py (sha256 c34711642f1ee63d).
# Changed lines: the checkpoint path literal wrapped by the path map; the output name sink20_a24000.json; every other line is the source's.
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
import lm05b.model.layers as LY
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
SEP = cfg.sep_token_id; NW = 4
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = []
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    for w in range(NW):
        seqs.append((name, w, torch.as_tensor(np.asarray(src.window(w))[:1024].astype(np.int64)).view(1, -1)))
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
    probs = L.softmax(-1)[0]
    t = torch.arange(T); keep = t > start
    out.update(doc_sink=probs[:, t[keep], start[keep]].mean().item() if keep.any() else float('nan'), doc_max_logit=L.amax(dim=(-1, -2))[0].max().item())
    return out
LY.attention_diagnostics = patched
print('20 sequences (4 val windows x first 1024 tokens per domain, as check_2155_diag3.py); attention stats on the first 512 tokens: plain causal sink share and document-start sink share; mean over the 20 sequences +- standard error', flush=True)
res = {}
for step in [int(s) for s in sys.argv[1:]]:
    m = LM(cfg)
    m.load_state_dict(torch.load(_CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True), strict=True)
    m = m.float().eval()
    acc = {}
    for name, w, ids in seqs:
        x = ids[0]; seg = (x == SEP).clone(); seg[0] = True
        idx = torch.arange(len(x)); CUR['doc'] = torch.cumsum(seg.int(), 0) - 1
        CUR['start'] = torch.cummax(torch.where(seg, idx, torch.zeros_like(idx)), 0).values
        with torch.no_grad():
            m.set_diagnostics(True); m.forward(ids); d = m.collect_diagnostics(); m.set_diagnostics(False)
        for k, v in d.items():
            for suf in ('sink_share', 'doc_sink', 'max_logit', 'doc_max_logit'):
                if k.endswith('/' + suf):
                    acc.setdefault((k.split('/')[1], suf), []).append(float(v))
    res[step] = {'%s|%s' % kk: v for kk, v in acc.items()}
    layers = sorted({l for l, _ in acc})
    for suf in ('sink_share', 'doc_sink'):
        print(step, suf, {l: '%.3f+-%.3f' % (np.nanmean(acc[(l, suf)]), np.nanstd(acc[(l, suf)], ddof=1) / np.sqrt(np.sum(~np.isnan(acc[(l, suf)])))) for l in layers if (l, suf) in acc}, flush=True)
    for suf in ('max_logit', 'doc_max_logit'):
        print(step, suf, 'max over the 20 sequences', {l: round(max(acc[(l, suf)]), 1) for l in layers if (l, suf) in acc}, flush=True)
    del m
json.dump(res, open('/root/autodl-tmp/lm05b_agents/sink20_a24000.json', 'w'))
if len(res) == 2:
    a, b = [res[s] for s in sorted(res)]
    for key in sorted(a):
        if key.endswith('|sink_share') or key.endswith('|doc_sink'):
            dd = np.array(b[key]) - np.array(a[key])
            print('paired change %s: %.4f +- %.4f' % (key, np.nanmean(dd), np.nanstd(dd, ddof=1) / np.sqrt(np.sum(~np.isnan(dd)))), flush=True)

