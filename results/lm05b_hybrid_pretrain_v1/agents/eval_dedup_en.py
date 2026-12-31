#!/usr/bin/env python3
"""English dedup-subset score of one checkpoint (anneal A/B v2, 12-28 16:00 decision R6 / D2; read by relay_v2/ab_decide_v2.py).

Document set (a pure function of the data, cached): the English val documents (fineweb_edu val split, >= 32 tokens) that
start inside the standard eval range (the first eval_tokens // seq_len windows, 1024 x 4096 + 1 tokens), as in
check_1010_did201.py. A document is an exact duplicate when a document with the same token sequence (separator first)
is in the train split of any stage-1 or anneal source: blake2b-8 of the tokens, prefiltered on (length, first two
tokens), as check_1010_did201.py does. The dedup subset is the in-range documents without one; the same cache gives the
same subset to every arm (doc_set_sha256). Sensitivity: the share of a document's 13-grams (its scored tokens, separator
excluded) that occur anywhere in the same train splits; subsets without documents at or above 0.5, 0.2, 0.05, and with
no shared 13-gram at all.
Scoring: every in-range document alone, separator first, its first 1024 predicted tokens, packed into 4096-token rows.
The model restarts attention and the GDN state at every separator and its positions count from the document start, so
a packed document scores as it does alone; the token after a document's end and the padding are not targets.
BPB = sum NLL / (ln 2 * sum UTF-8 bytes of the targets), special-token targets excluded, as
lm05b.train_utils.evaluate_bpb. On a GPU (bf16 autocast, as the training eval) when there is one, else CPU (fp32, sdpa
attention, the torch GDN reference).
Also reported, descriptive only (never part of the A/B rule): bits/byte on the 32 clean English documents of the 14:15
reference comparison, did201.json's sel_clean[:32], with the bytes of their decoded scored tokens as check_1415_ddconv.py
counts them (so the number sits next to the registered stage-1 and reference values; this scoring is bf16 on a GPU).
The JSON goes to --out only (written atomically): the model prints to stdout, so stdout is a log. The script puts --code
(/root/autodl-tmp/lm05b) first on sys.path itself.
    python eval_dedup_en.py --select-only                      # build the selection cache (CPU, numpy; once)
    python eval_dedup_en.py --ckpt /root/autodl-tmp/runs/a800x2_ab_A/ckpt/step_00023289 --out relay_v2/ab_A_dedup.json
Exit status: 0 done; 1 failed (no output written); 2 bad arguments or inputs; 3 --require-cache and no valid cache.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

ROOT = '/root/autodl-tmp'
SOURCES = ('fineweb_edu', 'zh_fineweb_edu', 'code', 'finemath', 'wiki',               # stage 1
           'fineweb_edu_score4', 'zh_fineweb_edu_score4', 'code_anneal', 'finemath4')  # anneal (A, B, A_rep)
THRESHOLDS = (0.5, 0.2, 0.05)
P64 = np.uint64(0x9E3779B97F4A7C15)
CACHE_VERSION = 1


def log(*a):
    print('[eval_dedup_en]', *a, file=sys.stderr, flush=True)


def sha16_file(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def meta_of(d):
    with open(os.path.join(d, 'meta.json')) as f:
        return json.load(f)


# --------------------------------------------------------------------------- documents and hashes (check_1010_did201.py)
def docs_of(a, sep, minlen):
    s = np.flatnonzero(a == sep)
    e = np.append(s[1:], len(a)) if len(s) else s
    k = (e - s) >= minlen
    return s[k], e[k]


def keys_of(a, s, e):
    L = (e - s).astype(np.uint64)
    t1 = np.zeros(len(s), np.uint64)
    t2 = np.zeros(len(s), np.uint64)
    ok1 = (s + 1) < e
    ok2 = (s + 2) < e
    t1[ok1] = a[s[ok1] + 1]
    t2[ok2] = a[s[ok2] + 2]
    return (L << np.uint64(32)) | (t1 << np.uint64(16)) | t2


def make_h8(canon):
    if canon is None:      # every source has the val dtype: hash the native bytes, exactly as check_1010_did201.py
        return lambda x: hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).digest()
    return lambda x: hashlib.blake2b(np.ascontiguousarray(x, dtype=canon).tobytes(), digest_size=8).digest()


def mix64(x):
    x = x ^ (x >> np.uint64(30))
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def member(x, sorted_vals):
    """x[i] in sorted_vals (sorted, unique), without re-sorting sorted_vals as np.isin would on every call."""
    if len(sorted_vals) == 0 or len(x) == 0:
        return np.zeros(len(x), bool)
    i = np.searchsorted(sorted_vals, x)
    i[i == len(sorted_vals)] = 0
    return sorted_vals[i] == x


def ngram_hashes(t, n):
    """Mixed polynomial hash (mod 2^64) of every n-gram of t, one per start position."""
    t = np.asarray(t, dtype=np.uint64)
    m = len(t) - n + 1
    if m <= 0:
        return np.zeros(0, np.uint64)
    h = np.zeros(m, np.uint64)
    for k in range(n):
        np.multiply(h, P64, out=h)
        np.add(h, t[k:k + m], out=h)
    return mix64(h)


# --------------------------------------------------------------------------- inputs
def val_shards(a):
    d = os.path.join(a.data_root, a.val_src)
    m = meta_of(d)
    dt, T = np.dtype(m['dtype']), a.seq_len
    left = max(1, a.eval_tokens // T)
    out = []
    for k, sh in enumerate(m['val']):      # the windows of lm05b.data.loader.val_windows, shard by shard
        n = int(sh['n_tokens'])
        if n < T + 1:
            continue
        use = min((n - 1) // T, left)
        left -= use
        arr = np.asarray(np.memmap(os.path.join(d, sh['file']), dtype=dt, mode='r', shape=(n,)))
        out.append((k, sh['file'], arr, use * T + 1 if use > 0 else 0))
    return m, out


def fingerprint(a):
    def shard_list(d, entries):
        return [[e['file'], int(e['n_tokens']), os.path.getsize(os.path.join(d, e['file']))] for e in entries]
    vd = os.path.join(a.data_root, a.val_src)
    vm = meta_of(vd)
    fp = {'val': {'dir': a.val_src, 'meta_sha16': sha16_file(os.path.join(vd, 'meta.json')),
                  'shards': shard_list(vd, vm['val'])},
          'sources': {}, 'eval_tokens': a.eval_tokens, 'seq_len': a.seq_len, 'minlen': a.minlen, 'maxlen': a.maxlen}
    for s in a.sources:
        d = os.path.join(a.data_root, s)
        fp['sources'][s] = {'meta_sha16': sha16_file(os.path.join(d, 'meta.json')),
                            'shards': shard_list(d, meta_of(d)['train'])}
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:16], fp


# --------------------------------------------------------------------------- selection
def build_selection(a, fp, ngram):
    t0 = time.time()
    vm, vsh = val_shards(a)
    sep, vdt = int(vm.get('sep_token_id', 0)), np.dtype(vm['dtype'])
    dts = {s: np.dtype(meta_of(os.path.join(a.data_root, s))['dtype']) for s in a.sources}
    seps = {s: int(meta_of(os.path.join(a.data_root, s)).get('sep_token_id', 0)) for s in a.sources}
    if any(v != sep for v in seps.values()):
        raise SystemExit('separator ids differ between sources: %s' % seps)
    canon = None if all(v == vdt for v in dts.values()) else '<u4'
    h8 = make_h8(canon)
    arrays = {k: arr for k, _, arr, _ in vsh}
    shard_k, starts, ends = [], [], []
    for k, _, arr, cov in vsh:
        s, e = docs_of(arr, sep, a.minlen)
        keep = s < cov
        shard_k += [k] * int(keep.sum())
        starts += s[keep].tolist()
        ends += e[keep].tolist()
    n = len(starts)
    if n == 0:
        raise SystemExit('no in-range English val document')
    vh = {}
    for i in range(n):
        vh.setdefault(h8(arrays[shard_k[i]][starts[i]:ends[i]]), []).append(i)
    vk = np.unique(np.concatenate([keys_of(arrays[k], np.array([s]), np.array([e]))
                                   for k, s, e in zip(shard_k, starts, ends)]))
    dup_mask = np.zeros(n, np.uint32)
    log('%d in-range val documents (%d distinct); scanning %d sources%s' % (
        n, len(vh), len(a.sources), ', %d-grams too' % ngram if ngram else ''))
    if ngram:
        doc_ng, npos = [], np.zeros(n, np.int64)
        for i in range(n):
            arr, s, e = arrays[shard_k[i]], starts[i], ends[i]
            L = min(e - s - 1, a.maxlen)
            x = ngram_hashes(arr[s + 1:s + 1 + L], ngram)
            doc_ng.append(x)
            npos[i] = len(x)
        vals = np.unique(np.concatenate(doc_ng)) if n else np.zeros(0, np.uint64)
        bits = a.bits
        bitmap = np.zeros(1 << (bits - 3), np.uint8)
        idx = (vals >> np.uint64(64 - bits)).astype(np.int64)
        np.bitwise_or.at(bitmap, idx >> 3, (1 << (idx & 7)).astype(np.uint8))
        found_parts, found_n = [], 0
    stats = {}
    for si, src in enumerate(a.sources):
        d = os.path.join(a.data_root, src)
        m = meta_of(d)
        t1, cand_n, hit_n, docs_n, tok_n = time.time(), 0, 0, 0, 0
        for sh in m['train']:
            arr = np.memmap(os.path.join(d, sh['file']), dtype=dts[src], mode='r', shape=(int(sh['n_tokens']),))
            s, e = docs_of(arr, sep, a.minlen)
            docs_n += len(s)
            tok_n += len(arr)
            if len(s):
                cand = np.flatnonzero(np.isin(keys_of(arr, s, e), vk))
                cand_n += len(cand)
                for i in cand.tolist():
                    for j in vh.get(h8(arr[s[i]:e[i]]), ()):
                        dup_mask[j] |= np.uint32(1 << si)
                        hit_n += 1
            if ngram and len(vals):
                shift = np.uint64(64 - bits)
                for lo in range(0, max(0, len(arr) - ngram + 1), a.chunk):
                    hs = ngram_hashes(arr[lo:min(len(arr), lo + a.chunk + ngram - 1)], ngram)
                    ix = (hs >> shift).astype(np.int64)
                    hit = ((bitmap[ix >> 3] >> (ix & 7).astype(np.uint8)) & 1).astype(bool)
                    c = hs[hit]
                    if c.size:
                        c = c[member(c, vals)]
                        if c.size:
                            found_parts.append(np.unique(c))
                            found_n += c.size
                    if found_n > 20_000_000:
                        found_parts, found_n = [np.unique(np.concatenate(found_parts))], 0
            del arr
        stats[src] = {'docs': docs_n, 'tokens': tok_n, 'candidates': cand_n, 'exact_copies': hit_n,
                      'seconds': round(time.time() - t1, 1)}
        log('%-22s %d docs, %.3fB tokens, %d candidates, %d exact copies (%.0fs)' % (
            src, docs_n, tok_n / 1e9, cand_n, hit_n, time.time() - t1))
    frac = np.full(n, np.nan)
    if ngram:
        found = np.unique(np.concatenate(found_parts)) if found_parts else np.zeros(0, np.uint64)
        for i, x in enumerate(doc_ng):
            if len(x):
                frac[i] = float(member(x, found).mean())
    header = {'version': CACHE_VERSION, 'fp_data': fp, 'ngram': ngram, 'bits': a.bits if ngram else 0,
              'sources': list(a.sources), 'val_src': a.val_src, 'eval_tokens': a.eval_tokens, 'seq_len': a.seq_len,
              'minlen': a.minlen, 'maxlen': a.maxlen, 'hash_dtype': canon or str(vdt), 'source_stats': stats,
              'built': time.strftime('%F %T'), 'build_seconds': round(time.time() - t0, 1)}
    return {'header': header, 'shard': np.array(shard_k, np.int32), 'start': np.array(starts, np.int64),
            'end': np.array(ends, np.int64), 'dup_mask': dup_mask, 'frac': frac}


def save_cache(path, sel):
    tmp = '%s.tmp%d' % (path, os.getpid())
    with open(tmp, 'wb') as f:          # a file object: np.savez appends no suffix
        np.savez(f, header=np.array(json.dumps(sel['header'])), shard=sel['shard'], start=sel['start'],
                 end=sel['end'], dup_mask=sel['dup_mask'], frac=sel['frac'])
    os.replace(tmp, path)


def load_cache(path):
    try:
        z = np.load(path, allow_pickle=False)
        sel = {'header': json.loads(str(z['header'])), **{k: z[k] for k in ('shard', 'start', 'end', 'dup_mask', 'frac')}}
    except (OSError, ValueError, KeyError):
        return None
    return sel if sel['header'].get('version') == CACHE_VERSION else None


def get_selection(a, need_ngram):
    """A valid cache, or a newly built one (an exclusive lock serialises concurrent builders)."""
    fp, _ = fingerprint(a)
    ok = lambda s: s is not None and s['header']['fp_data'] == fp and (not need_ngram or s['header']['ngram'] == a.ngram)
    sel = load_cache(a.cache) if os.path.exists(a.cache) else None
    if ok(sel):
        return sel, 'cache'
    if a.require_cache:
        log('no valid selection cache at %s' % a.cache)
        sys.exit(3)
    with open(a.cache + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        sel = load_cache(a.cache) if os.path.exists(a.cache) else None
        if ok(sel):
            return sel, 'cache (built by another process)'
        sel = build_selection(a, fp, a.ngram if need_ngram else 0)
        save_cache(a.cache, sel)
    return sel, 'built'


def doc_set_sha(sel, mask):
    pairs = sorted(zip(sel['shard'][mask].tolist(), sel['start'][mask].tolist()))
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


# --------------------------------------------------------------------------- scoring
def pack(lengths, T):
    rows, cur, used = [], [], 0
    for i, n in enumerate(lengths):
        if used + n > T:
            rows.append(cur)
            cur, used = [], 0
        cur.append(i)
        used += n
    if cur:
        rows.append(cur)
    return rows


def score(a, sel):
    import torch
    sys.path.insert(0, os.path.abspath(a.code))
    from lm05b.config import load_model_config
    from lm05b.data.loader import token_byte_lengths
    from lm05b.model.model import LM
    ck = a.ckpt
    for f in ('DONE', 'model.pt', 'meta.json'):
        if not os.path.exists(os.path.join(ck, f)):
            raise SystemExit('%s is not a complete checkpoint (no %s)' % (ck, f))
    with open(os.path.join(ck, 'meta.json')) as f:
        cmeta = json.load(f)
    cfg = load_model_config(cmeta['model_config'])
    if a.device == 'auto':
        dev = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
    else:
        dev = torch.device(a.device)
    if dev.type == 'cpu':
        cfg.attn_backend, cfg.gdn_backend = 'sdpa', 'torch'
        torch.set_num_threads(a.threads)
    vm, vsh = val_shards(a)
    if int(vm.get('sep_token_id', 0)) != cfg.sep_token_id or int(vm['vocab_size']) > cfg.vocab_size:
        raise SystemExit('data/model mismatch: sep %s vocab %s vs model sep %s vocab %s' % (
            vm.get('sep_token_id'), vm['vocab_size'], cfg.sep_token_id, cfg.vocab_size))
    model = LM(cfg)
    model.load_state_dict(torch.load(os.path.join(ck, 'model.pt'), map_location='cpu', weights_only=True), strict=True)
    model = model.to(dev).eval()
    tb = token_byte_lengths(a.tokenizer, cfg.vocab_size).to(dev)
    arrays = {k: arr for k, _, arr, _ in vsh}
    n = len(sel['start'])
    pieces = [np.asarray(arrays[int(k)][int(s):min(int(e), int(s) + a.maxlen + 1)], dtype=np.int64)
              for k, s, e in zip(sel['shard'], sel['start'], sel['end'])]
    T = a.pack_len
    rows = pack([len(p) for p in pieces], T)
    pad = (cfg.sep_token_id + 1) % cfg.vocab_size       # a non-separator: padding stays inside the row's last document
    nll, nby, ntok = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
    amp = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda')
    t0 = time.time()
    for b in range(0, len(rows), a.batch):
        chunk = rows[b:b + a.batch]
        x = np.full((len(chunk), T), pad, np.int64)
        y = np.full((len(chunk), T), -100, np.int64)
        d = np.full((len(chunk), T), -1, np.int64)
        for r, row in enumerate(chunk):
            p = 0
            for i in row:
                q = pieces[i]
                x[r, p:p + len(q)] = q
                y[r, p:p + len(q) - 1] = q[1:]
                d[r, p:p + len(q) - 1] = i
                p += len(q)
        xt, yt = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        with torch.no_grad(), amp:
            out = model.token_nll(xt, yt)
        nb = tb[yt.clamp_min(0)] * (yt >= 0)
        keep = (yt >= 0) & (nb > 0)
        keep_c, d_c = keep.cpu().numpy(), d
        m = keep_c & (d_c >= 0)
        np.add.at(nll, d_c[m], out.float().cpu().numpy()[m])
        np.add.at(nby, d_c[m], nb.cpu().numpy()[m])
        np.add.at(ntok, d_c[m], 1)
    secs = time.time() - t0
    return cmeta, dev, len(rows), secs, nll, nby, ntok


def summarize(mask, nll, nby, ntok):
    by = float(nby[mask].sum())
    nl = float(nll[mask].sum())
    tk = int(ntok[mask].sum())
    return {'docs': int(mask.sum()), 'tokens': tk, 'bytes': int(by), 'nll_nats': nl,
            'bpb': nl / (math.log(2) * by) if by > 0 else float('nan'), 'nats_per_token': nl / tk if tk else float('nan')}


def clean32(a, sel, nll, ntok):
    """did201.json's sel_clean[:32] (indices into the >= 32-token documents of the first val shard), scored by this run,
    bytes of the decoded scored tokens (check_1415_ddconv.py). Descriptive only. None and a reason when not available."""
    if not a.clean32 or not os.path.exists(a.clean32):
        return None, 'no %s' % a.clean32
    with open(a.clean32) as f:
        st = json.load(f)
    if st.get('maxlen') != a.maxlen:
        return None, '%s has maxlen %r, this run %d' % (a.clean32, st.get('maxlen'), a.maxlen)
    vm, vsh = val_shards(a)
    first = [x for x in vsh if x[0] == 0]
    if not first:
        return None, 'no first val shard'
    arr = first[0][2]
    vs, ve = docs_of(arr, int(vm.get('sep_token_id', 0)), 32)
    want = [int(i) for i in st.get('sel_clean', [])[:32]]
    if len(want) < 32 or max(want) >= len(vs):
        return None, 'sel_clean has %d entries / out of range' % len(want)
    pos = {(int(k), int(s0)): j for j, (k, s0) in enumerate(zip(sel['shard'], sel['start']))}
    idx = [pos.get((0, int(vs[i]))) for i in want]
    if any(j is None for j in idx):
        return None, 'a sel_clean document is not among the in-range documents'
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.tokenizer, 'tokenizer.json'))
    nbytes = []
    for i in want:
        toks = np.asarray(arr[vs[i]:min(ve[i], vs[i] + a.maxlen + 1)]).astype(np.int64)
        nbytes.append(len(tok.decode(toks[1:].tolist(), skip_special_tokens=False).encode('utf-8')))
    nl = float(sum(nll[j] for j in idx))
    nb = int(sum(nbytes))
    return {'docs': 32, 'bytes_text': nb, 'nll_nats': nl, 'tokens': int(sum(ntok[j] for j in idx)),
            'bpb': nl / (math.log(2) * nb), 'source': '%s sel_clean[:32]' % a.clean32,
            'use': 'descriptive only: not part of the A/B decision rule'}, ''


def main(argv=None):
    ap = argparse.ArgumentParser(description='English dedup-subset BPB of a checkpoint (JSON to --out)')
    ap.add_argument('--ckpt', help='checkpoint directory (model.pt, meta.json, DONE)')
    ap.add_argument('--out', help='output JSON (required unless --select-only)')
    ap.add_argument('--select-only', action='store_true', help='build or check the selection cache, then stop')
    ap.add_argument('--require-cache', action='store_true', help='exit 3 instead of building a missing cache')
    ap.add_argument('--cache', default=os.path.join(ROOT, 'lm05b_agents', 'dedup_en_sel_1820.npz'))
    ap.add_argument('--code', default=os.path.join(ROOT, 'lm05b'))
    ap.add_argument('--data-root', default=os.path.join(ROOT, 'data', 'tok'))
    ap.add_argument('--tokenizer', default=os.path.join(ROOT, 'tokenizer'))
    ap.add_argument('--val-src', default='fineweb_edu')
    ap.add_argument('--sources', default=','.join(SOURCES))
    ap.add_argument('--eval-tokens', type=int, default=4194304, help='eval_tokens_per_domain of the train configs')
    ap.add_argument('--seq-len', type=int, default=4096)
    ap.add_argument('--minlen', type=int, default=32)
    ap.add_argument('--maxlen', type=int, default=1024, help='predicted tokens per document')
    ap.add_argument('--ngram', type=int, default=13, help='0: no n-gram sensitivity')
    ap.add_argument('--bits', type=int, default=30, help='n-gram prefilter bitmap: 2^bits bits')
    ap.add_argument('--chunk', type=int, default=1 << 24, help='tokens per n-gram scan chunk')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=3, help='CPU threads (CPU scoring)')
    ap.add_argument('--pack-len', type=int, default=4096)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--clean32', default=os.path.join(ROOT, 'lm05b_agents', 'did201.json'),
                    help="did201.json: its sel_clean[:32] are the 14:15 comparison documents ('' to skip)")
    a = ap.parse_args(argv)
    a.sources = [s for s in a.sources.split(',') if s]
    if not a.select_only and not (a.ckpt and a.out):
        ap.error('--ckpt and --out are required unless --select-only')
    if a.pack_len < a.maxlen + 1:
        ap.error('--pack-len must hold one document (maxlen + 1 tokens)')
    t0 = time.time()
    try:
        sel, how = get_selection(a, need_ngram=a.select_only and a.ngram > 0)
    except (OSError, KeyError, ValueError) as e:
        log('selection failed: %r' % (e,))
        return 2
    h = sel['header']
    dup = sel['dup_mask'] != 0
    log('selection (%s): %d in-range documents, %d exact duplicates, n-gram %s' % (
        how, len(dup), int(dup.sum()), h['ngram'] or 'not built'))
    if a.select_only:
        print(json.dumps({'cache': a.cache, 'how': how, 'docs': int(len(dup)), 'dup_exact': int(dup.sum()),
                          'ngram': h['ngram'], 'doc_set_sha256': doc_set_sha(sel, ~dup), 'fp_data': h['fp_data']}))
        return 0
    try:
        cmeta, dev, nrows, secs, nll, nby, ntok = score(a, sel)
    except (OSError, KeyError, ValueError, RuntimeError) as e:
        log('scoring failed: %r' % (e,))
        return 1
    subsets = {'in_range_all': np.ones(len(dup), bool), 'dedup_exact': ~dup, 'dup_exact': dup}
    frac = sel['frac']
    ng = int(h['ngram'])
    if ng:
        for t in THRESHOLDS:
            subsets['dedup_ngram%d_below%g' % (ng, t)] = ~dup & (frac < t)
        subsets['dedup_ngram%d_none' % ng] = ~dup & (frac == 0)
        subsets['near_dup_ngram%d_ge0.5' % ng] = ~dup & (frac >= 0.5)
    res = {k: summarize(m, nll, nby, ntok) for k, m in subsets.items()}
    try:
        c32, c32_why = clean32(a, sel, nll, ntok)
    except (OSError, KeyError, ValueError, ImportError) as e:
        c32, c32_why = None, repr(e)
    names = h['sources']
    by_src = {s: int(((sel['dup_mask'] >> np.uint32(i)) & 1).sum()) for i, s in enumerate(names)}
    stage1 = sum(1 << i for i, s in enumerate(names) if s in SOURCES[:5])
    out = {'en_dedup_bpb': res['dedup_exact']['bpb'], 'finite': math.isfinite(res['dedup_exact']['bpb']),
           'ckpt': os.path.abspath(a.ckpt), 'step': cmeta.get('step'), 'doc_set_sha256': doc_set_sha(sel, ~dup),
           'n_docs': {'in_range': int(len(dup)), 'dup_exact': int(dup.sum()), 'dedup_exact': int((~dup).sum()),
                      'dup_in_stage1_sources': int(((sel['dup_mask'] & np.uint32(stage1)) != 0).sum()),
                      'dup_by_source': by_src},
           'subsets': res,
           'clean32': c32, 'clean32_missing': c32_why or None,
           'ngram': {'n': ng, 'available': bool(ng), 'thresholds': list(THRESHOLDS),
                     'exact_dups_with_frac_below_1': int((dup & (frac < 1.0)).sum()) if ng else None},
           'selection': {'cache': os.path.abspath(a.cache), 'how': how, 'fp_data': h['fp_data'], 'sources': names,
                         'val_src': h['val_src'], 'eval_tokens': h['eval_tokens'], 'seq_len': h['seq_len'],
                         'minlen': h['minlen'], 'maxlen': h['maxlen'], 'hash_dtype': h['hash_dtype'], 'built': h['built']},
           'scoring': {'device': str(dev), 'autocast': 'bf16' if dev.type == 'cuda' else 'none (fp32)',
                       'rows': nrows, 'pack_len': a.pack_len, 'batch': a.batch, 'seconds': round(secs, 1)},
           'script_sha256_16': sha16_file(os.path.abspath(__file__)), 'time': time.strftime('%F %T'),
           'total_seconds': round(time.time() - t0, 1),
           'per_doc': {'shard': sel['shard'].tolist(), 'start': sel['start'].tolist(), 'tokens': ntok.tolist(),
                       'bytes': nby.astype(np.int64).tolist(), 'nll_nats': nll.tolist(), 'dup': dup.tolist(),
                       'ngram_frac': [None if not math.isfinite(x) else round(float(x), 6) for x in frac]}}
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f)
    os.replace(tmp, a.out)
    log('%s step %s: en_dedup_bpb %.5f over %d documents (%d exact duplicates left out); all in-range %.5f; %s; '
        '32 clean documents (descriptive) %s' % (
            a.ckpt, out['step'], out['en_dedup_bpb'], out['n_docs']['dedup_exact'], out['n_docs']['dup_exact'],
            res['in_range_all']['bpb'], ', '.join('%s %.5f' % (k, v['bpb']) for k, v in res.items() if 'ngram' in k),
            '%.4f bits/byte' % c32['bpb'] if c32 else 'not reported (%s)' % c32_why))
    return 0


if __name__ == '__main__':
    sys.exit(main())
