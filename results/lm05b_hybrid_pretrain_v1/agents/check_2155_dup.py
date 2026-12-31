import sys, os, json, time, hashlib
import numpy as np
BASE = '/root/autodl-tmp/data/tok'
VAL = ['fineweb_edu', 'zh_fineweb_edu', 'code', 'finemath', 'wiki']
TRAIN = VAL + ['fineweb_edu_score4', 'zh_fineweb_edu_score4', 'code_anneal', 'finemath4', 'finephrase']
MINLEN = 32
OUT = '/root/autodl-tmp/lm05b_agents/dup_2155.json'
def meta(d):
    return json.load(open(os.path.join(BASE, d, 'meta.json')))
def docs_of(a, sep):
    s = np.flatnonzero(a == sep)
    e = np.append(s[1:], len(a)) if len(s) else s
    return s, e
def keys_of(a, s, e):
    L = (e - s).astype(np.uint64)
    t1 = np.zeros(len(s), np.uint64); t2 = np.zeros(len(s), np.uint64)
    ok1 = (s + 1) < e; ok2 = (s + 2) < e
    t1[ok1] = a[s[ok1] + 1]; t2[ok2] = a[s[ok2] + 2]
    return (L << np.uint64(32)) | (t1 << np.uint64(16)) | t2
def h(x):
    return hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).digest()
t0 = time.time()
vdocs = {}
vkeys = []
vstat = {}
for d in VAL:
    m = meta(d); sep = int(m.get('sep_token_id', 0)); dt = np.dtype(m['dtype'])
    nd = 0; nt = 0
    for sh in m['val']:
        a = np.asarray(np.memmap(os.path.join(BASE, d, sh['file']), dtype=dt, mode='r', shape=(int(sh['n_tokens']),)))
        s, e = docs_of(a, sep)
        keep = (e - s) >= MINLEN
        s, e = s[keep], e[keep]
        vkeys.append(keys_of(a, s, e))
        for i, j in zip(s.tolist(), e.tolist()):
            vdocs.setdefault(h(a[i:j]), []).append((d, j - i))
        nd += len(s); nt += int((e - s).sum())
    vstat[d] = {'docs': nd, 'tokens': nt}
    print('val', d, nd, 'docs of >= %d tokens,' % MINLEN, nt, 'tokens', flush=True)
vkeys = np.unique(np.concatenate(vkeys))
print('distinct val keys', len(vkeys), 'distinct val docs', len(vdocs), '%.0fs' % (time.time() - t0), flush=True)
found = {}
def report(tag):
    res = {}
    for d in VAL:
        dd = 0; dtok = 0; src = {}
        for hh, lst in vdocs.items():
            for (v, L) in lst:
                if v == d and hh in found:
                    dd += 1; dtok += L
                    for t in found[hh]:
                        src[t] = src.get(t, 0) + 1
        res[d] = dict(vstat[d], dup_docs=dd, dup_tokens=dtok, dup_token_share=round(dtok / max(1, vstat[d]['tokens']), 6), by_train_source=src)
        print('RESULT', tag, d, res[d], flush=True)
    json.dump({'tag': tag, 'minlen': MINLEN, 'res': res}, open(OUT, 'w'), indent=1)
for k, d in enumerate(TRAIN):
    m = meta(d); sep = int(m.get('sep_token_id', 0)); dt = np.dtype(m['dtype'])
    cand = 0; hit = 0; ndoc = 0; t1 = time.time()
    for sh in m['train']:
        a = np.memmap(os.path.join(BASE, d, sh['file']), dtype=dt, mode='r', shape=(int(sh['n_tokens']),))
        s, e = docs_of(a, sep)
        keep = (e - s) >= MINLEN
        s, e = s[keep], e[keep]
        ndoc += len(s)
        idx = np.flatnonzero(np.isin(keys_of(a, s, e), vkeys))
        cand += len(idx)
        for i in idx.tolist():
            hh = h(a[s[i]:e[i]])
            if hh in vdocs:
                hit += 1
                found.setdefault(hh, set()).add(d)
        del a
    print('train', d, 'docs', ndoc, 'candidates', cand, 'exact hits', hit, '%.0fs' % (time.time() - t1), flush=True)
    if k == len(VAL) - 1:
        report('stage1_sources')
report('all_sources')
print('done %.0fs' % (time.time() - t0), flush=True)
