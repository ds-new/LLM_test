# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_1340_ckpt.py (sha256 e6b861edfe5c950c).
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
import torch, math, json, sys, torch.nn.functional as F
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config, OptimConfig
from lm05b.model.model import LM, param_specs
S = int(sys.argv[1]); P = int(sys.argv[2]) if len(sys.argv) > 2 else None
C = _CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/')
R = C % S
print('ckpt', R, 'gdn_a_max', json.load(open(R + 'meta.json'))['model_config'].get('gdn_a_max'), flush=True)
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
with torch.device('meta'):
    mm = LM(cfg)
specs = param_specs(mm, OptimConfig().muon_split)
names = {}
for n, p in mm.named_parameters():
    s = specs[n]
    if s.opt != 'muon':
        names.setdefault(s.group, []).append(n)
sd = torch.load(R + 'model.pt', map_location='cpu', weights_only=True, mmap=True)
rows = []
for k, v in sd.items():
    if k.endswith('mixer.A_log'):
        l = int(k.split('.')[1]); A = v.float().exp(); n = A.numel()
        d = F.softplus(sd[k.replace('A_log', 'dt_bias')].float()).view(n, -1).mean(1)
        for h in range(n): rows.append((float(A[h]), l, h, float(d[h])))
rows.sort(reverse=True)
L0 = sorted([r for r in rows if r[1] == 0], key=lambda r: r[2])
print('layer 0 A by head:', [round(a, 1) for a, l, h, dd in L0])
print('layer 0 softplus(dt_bias) by head:', [round(dd, 3) for a, l, h, dd in L0])
print('max over the other 17 layers:', [(round(a, 1), l, h, round(dd, 3)) for a, l, h, dd in rows if l != 0][:2])
if P:
    sp = torch.load((C % P) + 'model.pt', map_location='cpu', weights_only=True, mmap=True)
    a, b = sd['blocks.0.mixer.A_log'][0], sp['blocks.0.mixer.A_log'][0]
    print('head-0 A_log step %d vs %d: bitwise equal %s (%r vs %r, dtype %s)' % (S, P, bool(torch.equal(a, b)), float(a), float(b), a.dtype))
    del sp
E = sd['embed.weight'].float()
print('embedding row-norm mean %.4f | norm of the mean row %.4f' % (float(E.norm(dim=1).mean()), float(E.mean(0).norm())))
w = sd['final_norm.weight'].float()
print('final_norm gain (1+w) mean %.4f min %.4f max %.4f' % (float((1 + w).mean()), float((1 + w).min()), float((1 + w).max())))
del sd, E
o = torch.load(R + 'optim.pt', map_location='cpu', weights_only=False)
for gr in o['adamw']['param_groups']:
    lab = gr.get('label'); nl = names.get(lab, [])
    v = [math.sqrt(float(o['adamw']['state'][i]['exp_avg_sq'].double().sum())) if i in o['adamw']['state'] else 0.0 for i in gr['params']]
    top = sorted(range(len(v)), key=lambda i: -v[i])[:3]
    print(lab, 'sqrt(sum v) total %.3e, top3 %s' % (math.sqrt(sum(x * x for x in v)), [((nl[i] if len(nl) == len(v) else i), '%.3e' % v[i]) for i in top]), flush=True)
