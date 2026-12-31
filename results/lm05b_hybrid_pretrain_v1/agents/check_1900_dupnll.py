import sys, json, hashlib, time, torch, numpy as np
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
F = torch.nn.functional
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
BASE = '/root/autodl-tmp/data/tok/fineweb_edu'
N = 32; MINLEN = 256; MAXLEN = 1024
m = json.load(open(BASE + '/meta.json')); sep = int(m.get('sep_token_id', 0)); dt = np.dtype(m['dtype'])
def docs_of(a):
    s = np.flatnonzero(a == sep)
    e = np.append(s[1:], len(a)) if len(s) else s
    k = (e - s) >= 32
    return s[k], e[k]
def keys_of(a, s, e):
    L = (e - s).astype(np.uint64)
    t1 = np.zeros(len(s), np.uint64); t2 = np.zeros(len(s), np.uint64)
    ok1 = (s + 1) < e; ok2 = (s + 2) < e
    t1[ok1] = a[s[ok1] + 1]; t2[ok2] = a[s[ok2] + 2]
    return (L << np.uint64(32)) | (t1 << np.uint64(16)) | t2
def h(x):
    return hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).digest()
va = np.asarray(np.memmap(BASE + '/' + m['val'][0]['file'], dtype=dt, mode='r', shape=(int(m['val'][0]['n_tokens']),)))
vs, ve = docs_of(va)
vh = [h(va[i:j]) for i, j in zip(vs.tolist(), ve.tolist())]
vk = np.unique(keys_of(va, vs, ve))
found = set()
for sh in m['train']:
    a = np.memmap(BASE + '/' + sh['file'], dtype=dt, mode='r', shape=(int(sh['n_tokens']),))
    s, e = docs_of(a)
    for i in np.flatnonzero(np.isin(keys_of(a, s, e), vk)).tolist():
        found.add(h(a[s[i]:e[i]]))
    del a
dup = [hh in found for hh in vh]
L = (ve - vs)
sel_d = [i for i in range(len(vs)) if dup[i] and L[i] >= MINLEN][:N]
sel_n = [i for i in range(len(vs)) if (not dup[i]) and L[i] >= MINLEN][:N]
print('en val docs', len(vs), 'duplicated', sum(dup), '| selected', len(sel_d), 'duplicated and', len(sel_n), 'clean docs of >= %d tokens, truncated to %d' % (MINLEN, MAXLEN), flush=True)
out = {'sel_dup': sel_d, 'sel_clean': sel_n, 'res': {}}
for step in [int(x) for x in sys.argv[1:]]:
    t0 = time.time()
    mdl = LM(cfg)
    mdl.load_state_dict(torch.load('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt' % step, map_location='cpu', weights_only=True), strict=True)
    mdl = mdl.float().eval()
    r = {}
    for tag, sel in (('dup', sel_d), ('clean', sel_n)):
        tot = 0.0; cnt = 0; per = []
        for i in sel:
            x = torch.as_tensor(va[vs[i]:min(ve[i], vs[i] + MAXLEN + 1)].astype(np.int64)).view(1, -1)
            with torch.no_grad():
                lg = mdl(x[:, :-1])
            nll = F.cross_entropy(lg[0], x[0, 1:], reduction='sum').item()
            tot += nll; cnt += x.shape[1] - 1; per.append(nll / (x.shape[1] - 1))
        r[tag] = {'nll_per_token': tot / cnt, 'tokens': cnt, 'per_doc': per}
    out['res'][step] = r
    print(step, 'per-token NLL: duplicated %.4f, clean %.4f, gap (dup - clean) %.4f | doc-mean gap %.4f | %.0fs' % (r['dup']['nll_per_token'], r['clean']['nll_per_token'], r['dup']['nll_per_token'] - r['clean']['nll_per_token'], np.mean(r['dup']['per_doc']) - np.mean(r['clean']['per_doc']), time.time() - t0), flush=True)
    json.dump(out, open('/root/autodl-tmp/lm05b_agents/dupnll_1900.json', 'w'))
