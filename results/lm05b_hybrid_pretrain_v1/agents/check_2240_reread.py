import sys, json, hashlib, time
# 2026-12-29 stage-1 end check (step 22889): the splits use 15000-22889; the cursors of 16000-19000 come from meta_cache as below (all equal to the originals); the last interval (22000, 22889] is 889 steps.
# 2026-12-29 19:00 check (step 22000): the splits use 15000-22000; checkpoints 16000, 17000, 18000 and 19000 were deleted by the 19000, 20000, 21000 and 22000 saves, so their cursors come from meta_cache (16000 copied 02:58, sha ab868ecbb1908f11; 17000 copied 06:50, sha d70a306a6efeb3d3; 18000 copied 10:52, sha b4ee095beb8a2226; 19000 copied 15:03, sha 7afa25d010aebc03; all equal to the originals).
# 2026-12-29 14:50 check (step 21000): the splits use 15000-21000; checkpoints 16000, 17000 and 18000 were deleted by the 19000, 20000 and 21000 saves, so their cursors come from meta_cache (16000 copied 02:58, sha ab868ecbb1908f11; 17000 copied 06:50, sha d70a306a6efeb3d3; 18000 copied 10:52, sha b4ee095beb8a2226; all equal to the originals).
# 2026-12-29 10:45 check (step 20000): the splits use 15000-20000; checkpoints 16000 and 17000 were deleted by the 19000 and 20000 saves, so their cursors come from meta_cache (16000 copied 02:58, sha ab868ecbb1908f11; 17000 copied 06:50, sha d70a306a6efeb3d3; both equal to the originals).
# 2026-12-29 06:40 check (step 19000): the splits use 15000-19000; checkpoint 16000 was deleted by the 19000 save, so its cursors come from meta_cache/step_00016000.meta.json (copied 02:58, sha ab868ecbb1908f11 = original).
# 2026-12-29 02:35 check (step 18000): the splits use 15000, 16000, 17000 and 18000.
# 2026-12-28 22:30 check (step 17000): checkpoint 14000 and its meta.json were deleted by the 17000 save, so the splits use 15000, 16000 and 17000 here; the 14000 values are in reread_1820.log.
import numpy as np
# 201-document DiD side analysis registered at 11:15 (rule 5): split the duplicated English val documents by whether a
# training copy was read between the baseline (10000) and the scored checkpoint (14000, 15000), and compare the DiD of
# the two groups (paired by the length match of did201.json). Positions come from the loader itself: every source's windows
# follow a permutation seeded by (seed, source index, epoch) and a cursor (lm05b/data/loader.py), and every checkpoint's
# meta.json stores the cursors, so the windows read between two checkpoints are exactly known. A copy counts as read when
# a window that covers any of its tokens is read (the tail of a shard shorter than a window is never read).
sys.path.insert(0, '/root/autodl-tmp/lm05b')
import yaml
from lm05b.data.loader import TokenSource
BASE = '/root/autodl-tmp/data/tok/'
T = 4096
SEED = 1234
MIX = yaml.safe_load(open('/root/autodl-tmp/lm05b/configs/data/stage1_mix_en55.yaml'))
NAMES = [s['name'] for s in MIX['sources']]
PATHS = [s['path'] for s in MIX['sources']]
CK = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/meta.json'
MC = {16000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00016000.meta.json', 17000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00017000.meta.json', 18000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00018000.meta.json', 19000: '/root/autodl-tmp/lm05b_agents/meta_cache/step_00019000.meta.json'}
ST = json.load(open('/root/autodl-tmp/lm05b_agents/did201.json'))
t0 = time.time()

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

m = json.load(open(BASE + 'fineweb_edu/meta.json')); sep = int(m.get('sep_token_id', 0))
va = np.asarray(np.memmap(BASE + 'fineweb_edu/' + m['val'][0]['file'], dtype=np.dtype(m['dtype']), mode='r', shape=(int(m['val'][0]['n_tokens']),)))
vs, ve = docs_of(va, sep)
dup = ST['sel_dup']
vh = {h(va[vs[i]:ve[i]]): i for i in dup}
vk = np.unique(keys_of(va, vs[dup], ve[dup]))
copies = {i: [] for i in dup}   # val doc -> [(source index, window lo, window hi)]
for si, path in enumerate(PATHS):
    src = TokenSource(NAMES[si], path, T)
    md = src.meta
    for k, (fname, n) in enumerate(src.shards):
        a = np.memmap(fname, dtype=src.dtype, mode='r', shape=(n,))
        s, e = docs_of(a, sep)
        for j in np.flatnonzero(np.isin(keys_of(a, s, e), vk)).tolist():
            i = vh.get(h(a[s[j]:e[j]]))
            if i is not None:
                lo = int(src.cum[k]) + int(s[j]) // T
                hi = int(src.cum[k]) + min((int(e[j]) - 1) // T, int(src.win_per_shard[k]) - 1)
                if lo <= int(src.cum[k]) + int(src.win_per_shard[k]) - 1:
                    copies[i].append((si, lo, hi))
        del a
print('copies found: %d of %d duplicated docs have a readable copy; copies per doc %s; sources %s (%.0fs)' % (
    sum(1 for v in copies.values() if v), len(dup), np.bincount([len(v) for v in copies.values()]).tolist(),
    {NAMES[si]: sum(1 for v in copies.values() for c in v if c[0] == si) for si in range(len(NAMES))}, time.time() - t0), flush=True)

state = {s: json.load(open(MC.get(s, CK % s)))['loader']['sources'] for s in (10000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 22889)}
for s, v in state.items():
    print(s, 'loader cursors', {k: (v[k]['epoch'], v[k]['cursor']) for k in NAMES}, flush=True)
nwin = [TokenSource(NAMES[si], PATHS[si], T).n_windows for si in range(len(NAMES))]
inv = {}
def position(si, ep):  # window -> position in the permutation of epoch ep
    key = (si, ep)
    if key not in inv:
        p = np.random.default_rng([SEED, si, ep]).permutation(nwin[si]).astype(np.int64)
        q = np.empty_like(p); q[p] = np.arange(len(p)); inv[key] = q
    return inv[key]

def reads_between(si, w, a, b, epochs=None):  # how many times window w of source si is read after state a, up to state b
    ea, ca = a[NAMES[si]]['epoch'], a[NAMES[si]]['cursor']
    eb, cb = b[NAMES[si]]['epoch'], b[NAMES[si]]['cursor']
    n = 0
    for ep in range(ea, eb + 1):
        if epochs is not None and ep not in epochs:
            continue
        pos = int(position(si, ep)[w])
        lo = ca if ep == ea else 0
        hi = cb if ep == eb else nwin[si]
        n += lo <= pos < hi
    return n

ZERO = {k: {'epoch': 0, 'cursor': 0} for k in NAMES}

R = ST['res']
def pdoc(step, tag):
    return np.array(R[str(step)][tag]['nll_sum']) / np.array(R[str(step)][tag]['tokens'])
for s in (15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 22889):
    if str(s) not in R:
        print(s, 'not scored yet', flush=True); continue
    read = np.array([any(reads_between(si, w, state[10000], state[s]) > 0 for si, lo, hi in copies[i] for w in range(lo, hi + 1)) for i in dup])
    pr = (pdoc(s, 'dup') - pdoc(10000, 'dup')) - (pdoc(s, 'clean') - pdoc(10000, 'clean'))
    out = []
    for lab, mk in (('copy read in (10000, %d]' % s, read), ('no copy read in (10000, %d]' % s, ~read)):
        x = pr[mk]
        out.append('%s: n %d, paired DiD %.4f (se %.4f)' % (lab, len(x), x.mean(), x.std(ddof=1) / np.sqrt(max(len(x), 2))))
    d = pr[read].mean() - pr[~read].mean()
    se = np.sqrt(pr[read].var(ddof=1) / read.sum() + pr[~read].var(ddof=1) / (~read).sum())
    print(s, ' | '.join(out), '| read minus not read %.4f (se %.4f)' % (d, se), flush=True)
    # finer split: was any copy read before 10000 (from the start of training), and was the read in (10000, s] in epoch 0 or 1
    before = np.array([any(reads_between(si, w, ZERO, state[10000]) > 0 for si, lo, hi in copies[i] for w in range(lo, hi + 1)) for i in dup])
    grp = np.where(~read, np.where(before, 'not read since, read before 10000', 'never read by %d' % s),
                   np.where(before, 'read again in (10000, %d]' % s, 'first read in (10000, %d]' % s))
    parts = []
    for g in sorted(set(grp.tolist())):
        x = pr[grp == g]
        parts.append('%s: n %d, %.4f (se %.4f)' % (g, len(x), x.mean(), x.std(ddof=1) / np.sqrt(max(len(x), 2)) if len(x) > 1 else float('nan')))
    print(s, 'split', ' | '.join(parts), flush=True)
# interval splits between two scored checkpoints (recency): change from a to b, by whether a copy was read in (a, b]
for a_, b_ in ((15000, 16000), (16000, 17000), (17000, 18000), (18000, 19000), (19000, 20000), (20000, 21000), (21000, 22000), (22000, 22889)):
    if str(a_) in R and str(b_) in R:
        rd = np.array([any(reads_between(si, w, state[a_], state[b_]) > 0 for si, lo, hi in copies[i] for w in range(lo, hi + 1)) for i in dup])
        pr = (pdoc(b_, 'dup') - pdoc(a_, 'dup')) - (pdoc(b_, 'clean') - pdoc(a_, 'clean'))
        parts = []
        for lab, mk in (('copy read in (%d, %d]' % (a_, b_), rd), ('not read in (%d, %d]' % (a_, b_), ~rd)):
            x = pr[mk]
            parts.append('%s: n %d, paired DiD %.4f (se %.4f)' % (lab, len(x), x.mean(), x.std(ddof=1) / np.sqrt(max(len(x), 2))))
        print('%d -> %d' % (a_, b_), ' | '.join(parts), flush=True)
print('done (%.0fs)' % (time.time() - t0), flush=True)
