import json, hashlib, numpy as np
BASE = '/root/autodl-tmp/data/tok/'
EVAL = 1024 * 4096 + 1
def meta(d):
    return json.load(open(BASE + d + '/meta.json'))
def docs_of(a, sep):
    s = np.flatnonzero(a == sep); e = np.append(s[1:], len(a)) if len(s) else s
    k = (e - s) >= 32
    return s[k], e[k]
def keys_of(a, s, e):
    L = (e - s).astype(np.uint64); t1 = np.zeros(len(s), np.uint64); t2 = np.zeros(len(s), np.uint64)
    ok1 = (s + 1) < e; ok2 = (s + 2) < e
    t1[ok1] = a[s[ok1] + 1]; t2[ok2] = a[s[ok2] + 2]
    return (L << np.uint64(32)) | (t1 << np.uint64(16)) | t2
def h(x):
    return hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).digest()
m = meta('fineweb_edu'); sep = int(m.get('sep_token_id', 0)); dt = np.dtype(m['dtype'])
va = np.asarray(np.memmap(BASE + 'fineweb_edu/' + m['val'][0]['file'], dtype=dt, mode='r', shape=(int(m['val'][0]['n_tokens']),)))
vs, ve = docs_of(va, sep)
vh = [h(va[i:j]) for i, j in zip(vs.tolist(), ve.tolist())]
vk = np.unique(keys_of(va, vs, ve)); found = set()
for d in ('fineweb_edu', 'code', 'zh_fineweb_edu', 'finemath', 'wiki'):
    md = meta(d)
    for sh in md['train']:
        a = np.memmap(BASE + d + '/' + sh['file'], dtype=np.dtype(md['dtype']), mode='r', shape=(int(sh['n_tokens']),))
        s, e = docs_of(a, sep)
        for i in np.flatnonzero(np.isin(keys_of(a, s, e), vk)).tolist():
            found.add(h(a[s[i]:e[i]]))
        del a
dup = np.array([x in found for x in vh])
inr = vs < EVAL
dtok = int(sum(min(e, EVAL) - s for s, e, d, r in zip(vs, ve, dup, inr) if d and r))
print('en val: %d docs, %d duplicated in stage-1 sources; eval range (first %d tokens): %d docs, %d duplicated, duplicated tokens %d = %.2f%% of the eval range' % (len(vs), int(dup.sum()), EVAL, int(inr.sum()), int((dup & inr).sum()), dtok, 100.0 * dtok / EVAL), flush=True)
r = json.load(open('/root/autodl-tmp/lm05b_agents/dupnll_2155.json'))['res']
a, b = r['10000'], r['11000']
dd = np.array(b['dup']['per_doc']) - np.array(a['dup']['per_doc']); dc = np.array(b['clean']['per_doc']) - np.array(a['clean']['per_doc'])
print('per-doc NLL change 10000 -> 11000: duplicated %.4f (se %.4f), clean %.4f (se %.4f), difference-in-differences %.4f (se %.4f)' % (dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd)), dc.mean(), dc.std(ddof=1) / np.sqrt(len(dc)), dd.mean() - dc.mean(), np.sqrt(dd.var(ddof=1) / len(dd) + dc.var(ddof=1) / len(dc))), flush=True)
