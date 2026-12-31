import sys, os, json, hashlib, time, numpy as np
# 201-document duplicate DiD (07:05 decision; 10000 is the baseline before the second English pass, since 11000 was deleted).
# Duplicated set: every English val document (>= 32 tokens) that starts inside the eval range (first 1024*4096+1 tokens of the
# val file) and has an exact copy in any stage-1 source (the same test as check_2155_duprange.py). Clean set: as many clean
# in-range documents, matched one to one on scored length (nearest, without replacement, in document order). Each document is
# scored alone (separator first), truncated to MAXLEN predicted tokens, so a document's score does not depend on its neighbours.
# Usage: check_1010_did201.py --select            (selection only, cached in did201.json; no model)
#        check_1010_did201.py STEP [STEP ...]      (scores each step once, cached; prints the DiD of every cached step vs 10000)
BASE = '/root/autodl-tmp/data/tok/'
EVAL = 1024 * 4096 + 1
MAXLEN = 1024
BASELINE = 10000
OUT = '/root/autodl-tmp/lm05b_agents/did201.json'
SOURCES = ('fineweb_edu', 'code', 'zh_fineweb_edu', 'finemath', 'wiki')


def meta(d):
    return json.load(open(BASE + d + '/meta.json'))


def docs_of(a, sep):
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


m = meta('fineweb_edu'); sep = int(m.get('sep_token_id', 0)); dt = np.dtype(m['dtype'])
va = np.asarray(np.memmap(BASE + 'fineweb_edu/' + m['val'][0]['file'], dtype=dt, mode='r', shape=(int(m['val'][0]['n_tokens']),)))
vs, ve = docs_of(va, sep)
inr = np.flatnonzero(vs < EVAL)
scored = np.minimum(ve - vs, MAXLEN + 1) - 1   # predicted tokens per document when scored alone

state = json.load(open(OUT)) if os.path.exists(OUT) else None
if state is None or state.get('maxlen') != MAXLEN or state.get('eval') != EVAL:
    t0 = time.time()
    vh = {int(i): h(va[vs[i]:ve[i]]) for i in inr.tolist()}
    vk = np.unique(keys_of(va, vs[inr], ve[inr])); found = set()
    for d in SOURCES:
        md = meta(d)
        for sh in md['train']:
            a = np.memmap(BASE + d + '/' + sh['file'], dtype=np.dtype(md['dtype']), mode='r', shape=(int(sh['n_tokens']),))
            s, e = docs_of(a, sep)
            for i in np.flatnonzero(np.isin(keys_of(a, s, e), vk)).tolist():
                found.add(h(a[s[i]:e[i]]))
            del a
    dup = [int(i) for i in inr.tolist() if vh[int(i)] in found]
    clean_pool = [int(i) for i in inr.tolist() if vh[int(i)] not in found]
    used = set(); clean = []
    for i in dup:   # nearest scored length, then nearest document index
        j = min((c for c in clean_pool if c not in used), key=lambda c: (abs(int(scored[c]) - int(scored[i])), abs(c - i)))
        used.add(j); clean.append(j)
    state = {'maxlen': MAXLEN, 'eval': EVAL, 'sel_dup': dup, 'sel_clean': clean, 'res': {}}
    json.dump(state, open(OUT, 'w'))
    print('selection: %d in-range en val docs, %d duplicated, %d clean matched (%.0fs)' % (len(inr), len(dup), len(clean), time.time() - t0), flush=True)
dup, clean = state['sel_dup'], state['sel_clean']
ld, lc = scored[dup], scored[clean]
print('duplicated docs %d (scored tokens %d, median %d) | clean docs %d (scored tokens %d, median %d) | no overlap: %s' % (len(dup), ld.sum(), np.median(ld), len(clean), lc.sum(), np.median(lc), not (set(dup) & set(clean))), flush=True)

args = [a for a in sys.argv[1:] if a != '--select']
if args:
    import torch
    torch.set_num_threads(3)
    sys.path.insert(0, '/root/autodl-tmp/lm05b')
    from lm05b.config import load_model_config
    from lm05b.model.model import LM
    F = torch.nn.functional
    cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
    cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
    for step in [int(x) for x in args]:
        if str(step) in state['res']:
            print(step, 'cached', flush=True); continue
        t0 = time.time()
        mdl = LM(cfg)
        mdl.load_state_dict(torch.load('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt' % step, map_location='cpu', weights_only=True), strict=True)
        mdl = mdl.float().eval()
        r = {}
        for tag, sel in (('dup', dup), ('clean', clean)):
            nll = []; tok = []
            for i in sel:
                x = torch.as_tensor(va[vs[i]:min(ve[i], vs[i] + MAXLEN + 1)].astype(np.int64)).view(1, -1)
                with torch.no_grad():
                    lg = mdl(x[:, :-1])
                nll.append(F.cross_entropy(lg[0].float(), x[0, 1:], reduction='sum').item()); tok.append(int(x.shape[1] - 1))
            r[tag] = {'nll_sum': nll, 'tokens': tok}
        state['res'][str(step)] = r
        json.dump(state, open(OUT, 'w'))
        del mdl
        print(step, 'scored in %.0fs' % (time.time() - t0), flush=True)

R = state['res']
def per_doc(step, tag):
    return np.array(R[str(step)][tag]['nll_sum']) / np.array(R[str(step)][tag]['tokens'])
for s in sorted(int(k) for k in R):
    pd_, pc = per_doc(s, 'dup'), per_doc(s, 'clean')
    tw = lambda t: sum(R[str(s)][t]['nll_sum']) / sum(R[str(s)][t]['tokens'])
    print(s, 'NLL duplicated %.4f clean %.4f | gap token-weighted %.4f | gap per-doc mean %.4f' % (tw('dup'), tw('clean'), tw('dup') - tw('clean'), pd_.mean() - pc.mean()), flush=True)
if str(BASELINE) in R:
    long_ = (ld >= 256)
    for s in sorted(int(k) for k in R if int(k) != BASELINE):
        dd = per_doc(s, 'dup') - per_doc(BASELINE, 'dup'); dc = per_doc(s, 'clean') - per_doc(BASELINE, 'clean')
        se = np.sqrt(dd.var(ddof=1) / len(dd) + dc.var(ddof=1) / len(dc))
        pr = dd - dc
        print('per-doc NLL change %d -> %d: duplicated %.4f (se %.4f), clean %.4f (se %.4f), DiD %.4f (se %.4f, unpaired) | paired by match %.4f (se %.4f) | duplicated docs >= 256 tokens (n %d) DiD %.4f (se %.4f)' % (
            BASELINE, s, dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd)), dc.mean(), dc.std(ddof=1) / np.sqrt(len(dc)), dd.mean() - dc.mean(), se,
            pr.mean(), pr.std(ddof=1) / np.sqrt(len(pr)), int(long_.sum()), pr[long_].mean(), pr[long_].std(ddof=1) / np.sqrt(max(int(long_.sum()), 2))), flush=True)
