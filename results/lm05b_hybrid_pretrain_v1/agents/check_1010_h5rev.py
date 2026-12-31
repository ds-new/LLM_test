import sys, time, json, torch, numpy as np
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
F = torch.nn.functional
# Red-team item 8 of the 10:10 review: is math's uptick at 14000 tied to layer-0 head 5's decay scalars (A 49.2 -> 41.4)?
# Put the given layer-0 heads' A_log and dt_bias back to checkpoint REF in the STEP model, score the same 8 windows per
# domain as check_2155_ablate3.py, and pair against the base saved in ablate3_STEP.json. Diagnostic only.
# Usage: check_1010_h5rev.py STEP REF HEADS [NW]   e.g. check_1010_h5rev.py 14000 13000 5
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
step, ref = int(sys.argv[1]), int(sys.argv[2]); HEADS = [int(x) for x in sys.argv[3].split(',')]; NW = int(sys.argv[4]) if len(sys.argv) > 4 else 8
C = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'
sd = torch.load(C % step, map_location='cpu', weights_only=True)
sr = torch.load(C % ref, map_location='cpu', weights_only=True, mmap=True)
for k in ('blocks.0.mixer.A_log', 'blocks.0.mixer.dt_bias'):
    before = [round(v, 4) for v in sd[k][HEADS].float().tolist()]
    sd[k][HEADS] = sr[k][HEADS].to(sd[k].dtype)
    print(k, 'heads', HEADS, before, '->', [round(v, 4) for v in sd[k][HEADS].float().tolist()], flush=True)
del sr
m = LM(cfg)
m.load_state_dict(sd, strict=True)
m = m.float().eval()
del sd
P = (('en_web', 'fineweb_edu'), ('zh_web', 'zh_fineweb_edu'), ('code', 'code'), ('math', 'finemath'), ('wiki', 'wiki'))
seqs = []
for name, d in P:
    src = TokenSource('val', '/root/autodl-tmp/data/tok/' + d, 4096, split='val')
    for w in range(NW):
        seqs.append((name, w, torch.as_tensor(np.asarray(src.window(w))[:1025].astype(np.int64)).view(1, -1)))
base = json.load(open('/root/autodl-tmp/lm05b_agents/ablate3_%d.json' % step))['res']['base']
t0 = time.time(); res = {}
for name, w, x in seqs:
    with torch.no_grad():
        lg = m(x[:, :1024])
    res['%s_%d' % (name, w)] = F.cross_entropy(lg[0], x[0, 1:]).item()
per = {name: round(float(np.mean([res['%s_%d' % (name, w)] for w in range(NW)])), 4) for name, _ in P}
print(step, 'heads %s A_log/dt_bias from %d: NLL per domain (mean of %d windows)' % (HEADS, ref, NW), per, '| overall %.4f | %.0fs' % (float(np.mean(list(per.values()))), time.time() - t0), flush=True)
for name, _ in P:
    dd = [res['%s_%d' % (name, w)] - base['%s_%d' % (name, w)] for w in range(NW)]
    print(step, name, 'paired diff vs base mean %.4f se %.4f' % (np.mean(dd), np.std(dd, ddof=1) / np.sqrt(NW)), flush=True)
dd = [np.mean([res['%s_%d' % (name, w)] - base['%s_%d' % (name, w)] for name, _ in P]) for w in range(NW)]
print(step, 'overall paired diff vs base mean %.4f se %.4f' % (np.mean(dd), np.std(dd, ddof=1) / np.sqrt(NW)), flush=True)
json.dump({'step': step, 'ref': ref, 'heads': HEADS, 'nw': NW, 'res': res, 'base': base}, open('/root/autodl-tmp/lm05b_agents/h5rev_%d_%d_%s.json' % (step, ref, '-'.join(map(str, HEADS))), 'w'))
