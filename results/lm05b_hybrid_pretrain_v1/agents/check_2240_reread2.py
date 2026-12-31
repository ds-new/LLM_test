import sys, os, glob, json, hashlib, time
import numpy as np
# 2026-12-29 stage-1 end check (step 22889): check_1900_reread2.py with two changes registered at the 19:00 check before any step-22889 score existed: (a) runs over consecutive scored checkpoints (x, y) with y - x <= 1000 instead of (x, x + 1000), so that the last pair (22000, 22889), 889 steps, is the registered primary test when y == S (the 1000-step pairs before it are unchanged); the exploratory interval split uses the previous scored checkpoint instead of S - 1000 (the same for 1000-step spacing). Cache name reread2_cache_2240.json.
# 2026-12-29 10:45 check (step 20000): check_0640_reread2.py with the 06:40 red-team changes (record rt_check_0640.md, important 1-2,
# minor 7): the last bin of 'steps since the last read' runs to S - 10000 and every read document must fall in a bin (the old
# bin ended at 9000); HC3 standard errors and the slope without documents read <= 500 steps before S are added; the loader
# state is checked strictly (meta['loader']['step'] at every checkpoint used, 10000 included); meta.json copies in meta_cache/
# are used wherever they exist; and the tests registered at the 12-29 06:40 check before any step-20000 score existed are
# printed: (a) the after-read change: documents read in loader steps [a - 500, a) and not read again in [a, b), their
# change DiD(b) - DiD(a), minus the same change of documents not read in [a - 2000, b) (Welch se); for the as-of checkpoint
# S the pair (S - 1000, S) is the registered primary test of 'falling back after a read', earlier pairs are descriptive;
# (b) the cross-section at S: documents read <= 500 steps before S against read documents > 2000 steps before S and
# against documents not read in (10000, S]; (c) the slope and bins as a descriptive summary; (d) the registered (10000, S]
# split alongside. Optionally the fixed membership of the 19000 cutoff is followed on (minor 7).
# 2026-12-29 06:40 check: the improved re-read analysis registered at 12-28 16:00 (to be used from step 20000; test-run on
# 18000 and 19000, red-team reviewed before use). Same 201 duplicated / 201 clean English val documents and scores as
# check_1010_did201.py (did201.json; each document scored alone, its first MAXLEN + 1 = 1025 tokens, 1024 predicted).
# Changes against check_0640_reread.py:
#  (1) "read" counts only windows whose targets include a scored token of the copy (tokens 1..1024 after the copy's
#      separator, i.e. the copy's first 1025 tokens); the old rule counted a window covering any token of the copy;
#  (2) exact read steps from a replay of the loader (lm05b/data/loader.py: per step, rng([seed, 7919, step]).multinomial(
#      global_seqs, weights) windows per source, taken in the per-epoch permutation order from the cursor), started from the
#      cursors in checkpoint 10000's meta.json and checked against every later meta.json used (15000-19000; 16000 from
#      meta_cache); a window read by loader step t is trained at optimizer step t + 1, so at checkpoint S the steps since
#      the last read are S - t (>= 1);
#  (3) fixed-membership groups: membership is set once at the as-of checkpoint S (read / not read in (10000, S]) and the
#      same documents' values are shown at every scored checkpoint <= S, with paired changes between adjacent ones;
#  (4) a regression of the per-document paired DiD at S on log10(steps since the last read), read documents only (OLS
#      with HC1 standard errors; also with the number of reads in (10000, S] as a second covariate), and binned means;
#  (5) robustness: documents with exactly one readable copy whose scored range lies inside a single window.
# Read-only on the data and checkpoints; writes reread2_cache_2240.json (per document: copies, scored windows, read steps).
# Usage: python3 check_1045_reread2.py 20000 19000      (as-of checkpoints; each must be scored in did201.json)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
import yaml
from lm05b.data.loader import TokenSource
BASE = '/root/autodl-tmp/data/tok/'
D = '/root/autodl-tmp/lm05b_agents/'
T, SEED, GLOBAL, MAXLEN, B0 = 4096, 1234, 256, 1024, 10000
ASOF = sorted(int(x) for x in sys.argv[1:])
MIX = yaml.safe_load(open('/root/autodl-tmp/lm05b/configs/data/stage1_mix_en55.yaml'))
NAMES = [s['name'] for s in MIX['sources']]
PATHS = [s['path'] for s in MIX['sources']]
WTS = np.array([float(s['weight']) for s in MIX['sources']]); WTS = WTS / WTS.sum()
CK = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/meta.json'
MC = {int(os.path.basename(f)[5:13]): f for f in glob.glob(D + 'meta_cache/step_*.meta.json')}   # cached copies (sha checked when cached)
FIXCUT = 19000   # minor 7: also follow the groups fixed at the 19000 cutoff
ST = json.load(open(D + 'did201.json'))
R = ST['res']
t0 = time.time()
for s in ASOF:
    assert str(s) in R, 'step %d not scored in did201.json' % s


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


# ---- copies of the duplicated val documents in the stage-1 sources (same test as check_0640_reread.py)
m = json.load(open(BASE + 'fineweb_edu/meta.json')); sep = int(m.get('sep_token_id', 0))
va = np.asarray(np.memmap(BASE + 'fineweb_edu/' + m['val'][0]['file'], dtype=np.dtype(m['dtype']), mode='r', shape=(int(m['val'][0]['n_tokens']),)))
vs, ve = docs_of(va, sep)
dup = ST['sel_dup']
vh = {h(va[vs[i]:ve[i]]): i for i in dup}
vk = np.unique(keys_of(va, vs[dup], ve[dup]))
SRC = [TokenSource(NAMES[si], PATHS[si], T) for si in range(len(NAMES))]
nwin = [src.n_windows for src in SRC]
cop = {i: [] for i in dup}   # val doc -> [(si, shard, start, end)]
for si, src in enumerate(SRC):
    for k, (fname, n) in enumerate(src.shards):
        a = np.memmap(fname, dtype=src.dtype, mode='r', shape=(n,))
        s, e = docs_of(a, sep)
        for j in np.flatnonzero(np.isin(keys_of(a, s, e), vk)).tolist():
            i = vh.get(h(a[s[j]:e[j]]))
            if i is not None:
                cop[i].append((si, k, int(s[j]), int(e[j])))
        del a


def wins(si, k, s, e, scored):
    """Global window indices of source si whose targets include tokens of the copy (all tokens, or the scored ones only)."""
    src = SRC[si]; wps = int(src.win_per_shard[k]); base = int(src.cum[k])
    if scored:
        nsc = min(e - s, MAXLEN + 1) - 1          # predicted tokens when the document is scored alone
        lo, hi = s // T, (s + nsc - 1) // T       # target p is in window (p - 1) // T
    else:
        lo, hi = s // T, (e - 1) // T             # the old rule (check_*_reread.py)
    hi = min(hi, wps - 1)
    return [base + w for w in range(lo, hi + 1)] if lo <= wps - 1 else []


old_w = {i: sorted({(si, w) for si, k, s, e in cop[i] for w in wins(si, k, s, e, False)}) for i in dup}
new_w = {i: sorted({(si, w) for si, k, s, e in cop[i] for w in wins(si, k, s, e, True)}) for i in dup}
readable = {i: [c for c in cop[i] if wins(c[0], c[1], c[2], c[3], True)] for i in dup}
single = np.array([len(readable[i]) == 1 and len(new_w[i]) == 1 for i in dup])
print('copies: %d of %d duplicated docs have a copy, %d with a readable scored range; copies per doc %s; sources %s; all scored windows of the doc = 1 for %d docs, single readable copy for %d, both (robustness subset) %d (%.0fs)' % (
    sum(1 for i in dup if cop[i]), len(dup), sum(1 for i in dup if new_w[i]), np.bincount([len(cop[i]) for i in dup]).tolist(),
    {NAMES[si]: sum(1 for i in dup for c in cop[i] if c[0] == si) for si in range(len(NAMES))},
    sum(1 for i in dup if len(new_w[i]) == 1), sum(1 for i in dup if len(readable[i]) == 1), int(single.sum()), time.time() - t0), flush=True)

# ---- exact replay of the loader from checkpoint 10000
meta = lambda s: json.load(open(MC.get(s, CK % s)))
st0 = meta(B0)['loader']
assert int(st0['step']) == B0, ('loader step at 10000', st0['step'])
G0 = np.array([st0['sources'][n]['epoch'] * nwin[si] + st0['sources'][n]['cursor'] for si, n in enumerate(NAMES)], np.int64)
SMAX = max(ASOF)
G = np.zeros((SMAX - B0 + 1, len(NAMES)), np.int64); G[0] = G0
for t in range(B0, SMAX):
    G[t - B0 + 1] = G[t - B0] + np.random.default_rng([SEED, 7919, t]).multinomial(GLOBAL, WTS)
ok = True
for s in sorted({15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000} | set(ASOF)):
    if s > SMAX or not (s in MC or os.path.exists(CK % s)):
        continue
    ms = meta(s)['loader']
    gm = np.array([ms['sources'][n]['epoch'] * nwin[si] + ms['sources'][n]['cursor'] for si, n in enumerate(NAMES)], np.int64)
    same = bool((gm == G[s - B0]).all()) and int(ms['step']) == s
    ok &= same
    print('replay vs meta.json at %d: %s%s' % (s, 'identical' if same else 'DIFFERENT', '' if same else ' %s vs %s' % (gm.tolist(), G[s - B0].tolist())), flush=True)
if not ok:
    print('replay does not match the checkpoints; stopping', flush=True); sys.exit(1)
inv = {}


def pos(si, ep):
    if (si, ep) not in inv:
        p = np.random.default_rng([SEED, si, ep]).permutation(nwin[si]).astype(np.int64)
        q = np.empty_like(p); q[p] = np.arange(len(p)); inv[(si, ep)] = q
    return inv[(si, ep)]


def read_steps(si, w):
    """Loader steps t in [B0, SMAX) at which window w of source si was read."""
    out = []
    for ep in range(int(G[0, si] // nwin[si]), int(G[-1, si] // nwin[si]) + 1):
        g = ep * nwin[si] + int(pos(si, ep)[w])
        if G[0, si] <= g < G[-1, si]:
            out.append(B0 + int(np.searchsorted(G[:, si], g, side='right')) - 1)
    return out


def read_before(si, w):   # read before checkpoint 10000 (position in epoch-0..e permutations below the 10000 cursor)
    e0, c0 = int(G0[si] // nwin[si]), int(G0[si] % nwin[si])
    return e0 > 0 or int(pos(si, 0)[w]) < c0


RS = {i: sorted({t for si, w in new_w[i] for t in read_steps(si, w)}) for i in dup}
RS_old = {i: sorted({t for si, w in old_w[i] for t in read_steps(si, w)}) for i in dup}
BEF = np.array([any(read_before(si, w) for si, w in new_w[i]) for i in dup])
json.dump({'asof': ASOF, 'b0': B0, 'docs': [{'val_doc': i, 'copies': cop[i], 'scored_windows': new_w[i], 'read_steps': RS[i], 'read_steps_any_token': RS_old[i], 'read_before_10000': bool(b)} for i, b in zip(dup, BEF)]},
          open(D + 'reread2_cache_2240.json', 'w'))
print('replay and read steps done (%.0fs); scored range read before 10000 for %d of %d docs' % (time.time() - t0, int(BEF.sum()), len(dup)), flush=True)

pdoc = lambda s, tag: np.array(R[str(s)][tag]['nll_sum']) / np.array(R[str(s)][tag]['tokens'])
did = lambda s: (pdoc(s, 'dup') - pdoc(B0, 'dup')) - (pdoc(s, 'clean') - pdoc(B0, 'clean'))
SCORED = sorted(int(x) for x in R if int(x) > B0)
ms_ = lambda x: (x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float('nan'))
fmt = lambda x: 'n %d, %+.4f (se %.4f)' % ((len(x),) + ms_(x)) if len(x) else 'n 0'


def diff(x, y):
    return x.mean() - y.mean(), np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))


def ols(y, X, hc3=False):   # OLS with HC1 (default) or HC3 standard errors
    X = np.column_stack([np.ones(len(y))] + list(X)); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    n, k = X.shape; XtXi = np.linalg.inv(X.T @ X)
    if hc3:
        hdiag = np.einsum('ij,jk,ik->i', X, XtXi, X); w = e ** 2 / (1 - hdiag) ** 2
        V = XtXi @ (X.T * w) @ X @ XtXi
    else:
        V = XtXi @ (X.T * e ** 2) @ X @ XtXi * n / (n - k)
    return b, np.sqrt(np.diag(V))


for S in ASOF:
    pr = did(S)
    rd = np.array([any(B0 <= t < S for t in RS[i]) for i in dup])
    rd_old = np.array([any(B0 <= t < S for t in RS_old[i]) for i in dup])
    print('==== as of %d (did201 scores at %s)' % (S, [s for s in SCORED if s <= S]), flush=True)
    print('labels: read in (10000, %d] by the scored range %d docs, by any token (old rule) %d; label differs for %d docs' % (S, rd.sum(), rd_old.sum(), int((rd != rd_old).sum())), flush=True)
    for lab, r_ in (('scored-range rule', rd), ('old any-token rule', rd_old)):
        d_, se_ = diff(pr[r_], pr[~r_])
        print('registered split, %s: read %s | not read %s | read minus not read %+.4f (se %.4f)' % (lab, fmt(pr[r_]), fmt(pr[~r_]), d_, se_), flush=True)
    rd_fix = np.array([any(B0 <= t < FIXCUT for t in RS[i]) for i in dup])
    for lab, mk, cut, rr in (('all docs', np.ones(len(dup), bool), S, rd), ('single-window single-copy docs', single, S, rd)) + ((('all docs, groups of the 19000 cutoff', np.ones(len(dup), bool), FIXCUT, rd_fix),) if S > FIXCUT else ()):
        g_r, g_n = rr & mk, (~rr) & mk
        steps = [s for s in SCORED if s <= S]
        print('fixed membership (%s; set by reads in (10000, %d]): %d read, %d not read' % (lab, cut, g_r.sum(), g_n.sum()), flush=True)
        for gl, g in (('read', g_r), ('not read', g_n)):
            vals = ['%d %+.4f' % (s, did(s)[g].mean()) for s in steps]
            ch = []
            for a_, b_ in zip(steps, steps[1:]):
                x = did(b_)[g] - did(a_)[g]
                ch.append('%d->%d %+.4f (se %.4f)' % ((a_, b_) + ms_(x)))
            print('   %-8s values %s | changes %s' % (gl, ', '.join(vals), ', '.join(ch)), flush=True)
        for a_, b_ in zip(steps, steps[1:]):
            x = (did(b_) - did(a_))
            d_, se_ = diff(x[g_r], x[g_n])
            print('   change %d->%d read minus not read %+.4f (se %.4f)' % (a_, b_, d_, se_), flush=True)
        if mk.all() and cut == S:
            continue
        d_, se_ = diff(pr[g_r], pr[g_n])
        print('   at %d: read %s | not read %s | read minus not read %+.4f (se %.4f)' % (S, fmt(pr[g_r]), fmt(pr[g_n]), d_, se_), flush=True)
    last = np.array([max([t for t in RS[i] if B0 <= t < S], default=-1) for i in dup])
    nrd = np.array([sum(1 for t in RS[i] if B0 <= t < S) for i in dup])
    dl = np.where(last >= 0, S - last, -1)
    for lab, mk in (('all docs', np.ones(len(dup), bool)), ('single-window single-copy docs', single)):
        k = rd & mk
        if k.sum() < 5:
            print('regression (%s): %d read docs, skipped' % (lab, k.sum()), flush=True); continue
        x = np.log10(dl[k].astype(float)); y = pr[k]
        b, se = ols(y, [x])
        _, se3 = ols(y, [x], hc3=True)
        k5 = k & (dl > 500)
        if k5.sum() >= 5:
            b5, se5 = ols(pr[k5], [np.log10(dl[k5].astype(float))])
            wo = 'without docs read <= 500 steps before %d (%d docs): slope %+.4f (se %.4f)' % (S, k5.sum(), b5[1], se5[1])
        else:
            wo = 'without docs read <= 500 steps: too few docs'
        if nrd[k].min() < nrd[k].max():
            b2, se2 = ols(y, [x, nrd[k].astype(float)])
            two = 'slope %+.4f (se %.4f), per extra read %+.4f (se %.4f)' % (b2[1], se2[1], b2[2], se2[2])
        else:
            two = 'no variation in the number of reads'
        print('regression (%s, %d read docs; descriptive): DiD at %d = %+.4f %+.4f x log10(steps since the last read) (slope se %.4f HC1, %.4f HC3) | %s | with reads in (10000, %d] (%d-%d): %s' % (
            lab, k.sum(), S, b[0], b[1], se[1], se3[1], wo, S, nrd[k].min(), nrd[k].max(), two), flush=True)
        bins = [(1, 500), (501, 1000), (1001, 2000), (2001, 4000), (4001, S - B0)]
        nb = sum(int((k & (dl >= lo) & (dl <= hi)).sum()) for lo, hi in bins)
        assert nb == int(k.sum()), ('documents missing from the bins', nb, int(k.sum()))
        print('   by steps since the last read: ' + ' | '.join('%d-%d %s' % (lo, hi, fmt(pr[k & (dl >= lo) & (dl <= hi)])) for lo, hi in bins)
              + ' | not read since 10000 %s' % fmt(pr[mk & ~rd]), flush=True)
    # (a) after-read change (registered at 06:40 for the pair (S - 1000, S); earlier pairs descriptive)
    for a2, b2 in [(x, y) for x, y in zip(SCORED, SCORED[1:]) if y - x <= 1000 and y <= S and x - 500 >= B0]:
        rr_ = np.array([any(a2 - 500 <= t < a2 for t in RS[i]) and not any(a2 <= t < b2 for t in RS[i]) for i in dup])
        nn_ = np.array([not any(a2 - 2000 <= t < b2 for t in RS[i]) for i in dup])
        x = did(b2) - did(a2)
        if rr_.sum() >= 2 and nn_.sum() >= 2:
            d_, se_ = diff(x[rr_], x[nn_])
            print('(a) after-read change %d -> %d%s: read in [%d, %d) and not again in [%d, %d) %s | not read in [%d, %d) %s | difference %+.4f (se %.4f, Welch; %.1f se)' % (
                a2, b2, ' (registered primary test)' if b2 == S else ' (descriptive)', a2 - 500, a2, a2, b2, fmt(x[rr_]), a2 - 2000, b2, fmt(x[nn_]), d_, se_, d_ / se_), flush=True)
    # (b) cross-section at S (registered at 06:40): read <= 500 steps before S against read > 2000 steps before S, and against not read in (10000, S]
    k1, k2 = rd & (dl >= 1) & (dl <= 500), rd & (dl > 2000)
    if k1.sum() >= 2 and k2.sum() >= 2:
        d1, s1 = diff(pr[k1], pr[k2]); d2, s2 = diff(pr[k1], pr[~rd])
        print('(b) cross-section at %d: read <= 500 steps before %s | read > 2000 steps before %s | not read in (10000, %d] %s | first minus second %+.4f (se %.4f), first minus third %+.4f (se %.4f)' % (
            S, fmt(pr[k1]), fmt(pr[k2]), S, fmt(pr[~rd]), d1, s1, d2, s2), flush=True)
    a_ = max([x for x in SCORED if x < S], default=None)
    if a_ is not None and str(a_) in R:
        ri = np.array([any(a_ <= t < S for t in RS[i]) for i in dup])
        x = did(S) - did(a_)
        d_, se_ = diff(x[ri], x[~ri])
        print('interval %d -> %d (scored-range rule, exploratory): read in the interval %s | not read %s | difference %+.4f (se %.4f)' % (a_, S, fmt(x[ri]), fmt(x[~ri]), d_, se_), flush=True)
print('done (%.0fs)' % (time.time() - t0), flush=True)
