"""2026-12-29, red-team item 3 of the 22:30 check (redteam/rt_check_2230.md): run eval_dedup_en.py's own --ckpt/--out path
once on a real checkpoint before the relay depends on it, on the CPU, without touching the selection cache.

It calls eval_dedup_en.main() with the relay's arguments (--cache dedup_en_sel_1820.npz --require-cache) plus --device cpu.
The only change: get_selection() is wrapped so that, after the real one has loaded the valid cache (with --require-cache it
exits 3 instead of building one), the selection is cut to the 32 clean documents of did201.json and the first 32 exact
duplicates. That keeps CPU scoring to a few minutes; loading, packing, scoring, the subsets, the 32-document part and the
atomic JSON write all run unchanged. The 32-document bits/byte is then compared with check_2230_clean32.py's value for
the same step, which comes from did201.json's per-document cache (check_1010_did201.py's own scoring of those documents).
    CUDA_VISIBLE_DEVICES= python3 check_2230_dedupsmoke.py STEP OUT.json [CLEAN32_REFERENCE]
Nothing else is written; the cache file is only read.
"""
import json
import os
import resource
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''                 # the GPUs belong to stage 1
AG = '/root/autodl-tmp/lm05b_agents'
sys.path.insert(0, AG)
import numpy as np                                      # noqa: E402
import eval_dedup_en as E                               # noqa: E402

step = int(sys.argv[1])
out = sys.argv[2]
ref = float(sys.argv[3]) if len(sys.argv) > 3 else None
ck = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d' % step
cache = os.path.join(AG, 'dedup_en_sel_1820.npz')
st0 = os.stat(cache)
orig = E.get_selection


def trimmed(a, need_ngram):
    sel, how = orig(a, need_ngram)
    with open(a.clean32) as f:
        want_idx = [int(i) for i in json.load(f)['sel_clean'][:32]]
    vm, vsh = E.val_shards(a)
    arr = [x for x in vsh if x[0] == 0][0][2]
    vs, _ = E.docs_of(arr, int(vm.get('sep_token_id', 0)), 32)
    want = {(0, int(vs[i])) for i in want_idx}
    keys = list(zip(sel['shard'].tolist(), sel['start'].tolist()))
    keep = np.array([k in want for k in keys])
    n_clean = int(keep.sum())
    dup_idx = np.flatnonzero(sel['dup_mask'] != 0)[:32]
    keep[dup_idx] = True
    cut = dict(sel)
    for k in ('shard', 'start', 'end', 'dup_mask', 'frac'):
        cut[k] = sel[k][keep]
    print('selection %s: %d documents; kept %d (%d of the 32 clean ones, %d exact duplicates)' % (
        how, len(keys), int(keep.sum()), n_clean, len(dup_idx)), flush=True)
    return cut, how + ', cut to the 32 clean documents and 32 exact duplicates for this smoke test'


E.get_selection = trimmed
t0 = time.time()
rc = E.main(['--ckpt', ck, '--out', out, '--cache', cache, '--require-cache', '--device', 'cpu', '--threads', '3'])
secs = time.time() - t0
st1 = os.stat(cache)
print('rc', rc, 'seconds %.0f' % secs, 'peak RSS %.2f GiB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
      'cache unchanged' if (st0.st_mtime_ns, st0.st_size) == (st1.st_mtime_ns, st1.st_size) else 'CACHE CHANGED', flush=True)
if rc == 0:
    with open(out) as f:
        o = json.load(f)
    print(json.dumps({k: o[k] for k in ('step', 'finite', 'en_dedup_bpb', 'n_docs', 'clean32_missing', 'scoring')}))
    print(json.dumps({k: {kk: v[kk] for kk in ('docs', 'tokens', 'bpb')} for k, v in o['subsets'].items()}))
    c = o.get('clean32')
    if c:
        print('clean32: %d documents, %d bytes, %d tokens, bpb %.5f' % (c['docs'], c['bytes_text'], c['tokens'], c['bpb']))
        if ref is not None:
            print('clean32 minus check_2230_clean32.py (%.4f): %+.5f' % (ref, c['bpb'] - ref))
sys.exit(rc)
