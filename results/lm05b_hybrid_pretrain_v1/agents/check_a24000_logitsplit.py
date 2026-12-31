# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_2240_logitsplit.py (sha256 e318f061c6b1706b).
# Changed lines: the checkpoint path literal wrapped by the path map; the output name logitsplit_a24000.json and the usage comment; every other line is the source's.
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
from tokenizers import Tokenizer
# 2026-12-28 22:30 check (18:20 suggestion 3, registered at 20:10): the positive maximum output logit on the five fixed
# sequences (first 1024 tokens of val window 0 per domain, as check_1750_ext_diag.py), split by position and token.
# Read-only, CPU fp32, sdpa attention, torch GDN reference. Usage: python3 check_a24000_logitsplit.py 23000 24000
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
SEP = cfg.sep_token_id
tok = Tokenizer.from_file('/root/autodl-tmp/tokenizer/tokenizer.json')
dec = lambda i: tok.decode([int(i)]).replace('\n', '\\n')[:20]
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = {}
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    seqs[name] = torch.as_tensor(np.asarray(src.window(0))[:1024].astype(np.int64)).view(1, -1)
out = {}
for step in [int(s) for s in sys.argv[1:]]:
    m = LM(cfg)
    m.load_state_dict(torch.load(_CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True), strict=True)
    m = m.float().eval()
    for name, ids in seqs.items():
        x = ids[0]
        with torch.no_grad():
            lg = m.forward(ids)[0].float()
        mx, am = lg.max(-1)
        seg = (x == SEP).clone(); seg[0] = True
        idx = torch.arange(len(x))
        inpos = idx - torch.cummax(torch.where(seg, idx, torch.zeros_like(idx)), 0).values
        rows = []
        for p in torch.argsort(mx, descending=True)[:5].tolist():
            tgt = int(x[p + 1]) if p + 1 < len(x) else -1
            rows.append(dict(pos=p, pos_in_doc=int(inpos[p]), inp=int(x[p]), inp_txt=dec(x[p]), arg=int(am[p]), arg_txt=dec(am[p]),
                             logit=round(float(mx[p]), 2), target=tgt, target_txt=dec(tgt) if tgt >= 0 else '', hit=bool(tgt == int(am[p]))))
        early = inpos < 8
        st = dict(max=round(float(mx.max()), 2), share_gt10=round(float((mx > 10).float().mean()), 4),
                  mean_max_first8_in_doc=round(float(mx[early].mean()), 2), n_first8=int(early.sum()), mean_max_rest=round(float(mx[~early].mean()), 2))
        v, c = torch.unique(am[mx > 8], return_counts=True)
        st['argmax_ids_where_logit_gt8'] = [(int(a), dec(a), int(b)) for b, a in sorted(zip(c.tolist(), v.tolist()), reverse=True)[:5]]
        out.setdefault(str(step), {})[name] = dict(stats=st, top5=rows)
        print(step, name, json.dumps(st, ensure_ascii=False), flush=True)
        for r in rows:
            print('   ', json.dumps(r, ensure_ascii=False), flush=True)
    del m
json.dump(out, open('/root/autodl-tmp/lm05b_agents/logitsplit_a24000.json', 'w'), ensure_ascii=False)
print('done', flush=True)
