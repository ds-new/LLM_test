#!/usr/bin/env python3
"""Document-level overlap of the anneal's English HQ slice (fineweb_edu_score4, train split) with stage-1 English
(fineweb_edu, train split), 12-28 16:00 decision. At file level, 7 of the slice's 9 input files are also stage-1 inputs.
Same document hashing as eval_dedup_en.py and check_1010_did201.py: a document is a separator plus the tokens up to the
next separator, >= 32 tokens; two documents are the same when their token sequences are (blake2b-8 of the token ids,
prefiltered on (length, first two tokens)). Shorter documents are counted apart. Reported: the share of the slice's
documents and tokens with a copy in stage-1 English (overall and per shard: a shard holds one group of input files),
the share of stage-1 English with a copy in the slice, repeats inside the slice, and the same overlap for the A_rep
subset (meta_rep_sub.json, documents wholly inside its shard prefixes) if that file exists.
    python overlap_score4_1820.py [--hq DIR] [--s1 DIR] [--out JSON] [--subset-meta FILE] [--minlen 32]
Writes the JSON (atomically) and prints one summary line. CPU and numpy only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = '/root/autodl-tmp'


def meta_of(d):
    with open(os.path.join(d, 'meta.json')) as f:
        return json.load(f)


def docs_all(a, sep):
    s = np.flatnonzero(a == sep)
    e = np.append(s[1:], len(a)) if len(s) else s
    return s, e


def keys_of(a, s, e):
    L = (e - s).astype(np.uint64)
    t1 = np.zeros(len(s), np.uint64)
    t2 = np.zeros(len(s), np.uint64)
    ok1 = (s + 1) < e
    ok2 = (s + 2) < e
    t1[ok1] = a[s[ok1] + 1]
    t2[ok2] = a[s[ok2] + 2]
    return (L << np.uint64(32)) | (t1 << np.uint64(16)) | t2


def h8(x, canon):
    b = np.ascontiguousarray(x if canon is None else np.asarray(x, dtype=canon)).tobytes()
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), 'little')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--hq', default=os.path.join(ROOT, 'data', 'tok', 'fineweb_edu_score4'))
    ap.add_argument('--s1', default=os.path.join(ROOT, 'data', 'tok', 'fineweb_edu'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'lm05b_agents', 'overlap_score4_1820.json'))
    ap.add_argument('--subset-meta', default=None, help='default: HQ/meta_rep_sub.json when it exists')
    ap.add_argument('--minlen', type=int, default=32)
    a = ap.parse_args(argv)
    t0 = time.time()
    mh, ms = meta_of(a.hq), meta_of(a.s1)
    sep = int(mh.get('sep_token_id', 0))
    if int(ms.get('sep_token_id', 0)) != sep:
        raise SystemExit('separator ids differ')
    dth, dts = np.dtype(mh['dtype']), np.dtype(ms['dtype'])
    canon = None if dth == dts else '<u4'
    # 1. every document of the slice: key, hash, shard, start, length
    H = {'key': [], 'hash': [], 'shard': [], 'start': [], 'len': []}
    short = {'hq_docs': 0, 'hq_tokens': 0, 's1_docs': 0, 's1_tokens': 0}
    hq_tok_total = 0
    for k, sh in enumerate(mh['train']):
        arr = np.memmap(os.path.join(a.hq, sh['file']), dtype=dth, mode='r', shape=(int(sh['n_tokens']),))
        s, e = docs_all(arr, sep)
        hq_tok_total += len(arr)
        lk = (e - s) >= a.minlen
        short['hq_docs'] += int((~lk).sum())
        short['hq_tokens'] += int((e - s)[~lk].sum())
        s, e = s[lk], e[lk]
        H['key'].append(keys_of(arr, s, e))
        H['hash'].append(np.array([h8(arr[i:j], canon) for i, j in zip(s.tolist(), e.tolist())], np.uint64))
        H['shard'].append(np.full(len(s), k, np.int32))
        H['start'].append(s.astype(np.int64))
        H['len'].append((e - s).astype(np.int64))
        del arr
    H = {k: np.concatenate(v) if v else np.zeros(0) for k, v in H.items()}
    hkeys = np.unique(H['key'])
    hset = np.unique(H['hash'])
    t1 = time.time()
    # 2. stage-1 English: hash only the documents whose key occurs in the slice
    s1_hashes, s1_lens = [], []
    s1_docs = s1_tok = s1_cand = 0
    for sh in ms['train']:
        arr = np.memmap(os.path.join(a.s1, sh['file']), dtype=dts, mode='r', shape=(int(sh['n_tokens']),))
        s, e = docs_all(arr, sep)
        lk = (e - s) >= a.minlen
        short['s1_docs'] += int((~lk).sum())
        short['s1_tokens'] += int((e - s)[~lk].sum())
        s, e = s[lk], e[lk]
        s1_docs += len(s)
        s1_tok += int((e - s).sum())
        c = np.flatnonzero(np.isin(keys_of(arr, s, e), hkeys))
        s1_cand += len(c)
        s1_hashes.append(np.array([h8(arr[s[i]:e[i]], canon) for i in c.tolist()], np.uint64))
        s1_lens.append((e - s)[c].astype(np.int64))
        del arr
    s1h = np.concatenate(s1_hashes) if s1_hashes else np.zeros(0, np.uint64)
    s1l = np.concatenate(s1_lens) if s1_lens else np.zeros(0, np.int64)
    s1set = np.unique(s1h)
    dup = np.isin(H['hash'], s1set)
    s1_in_hq = np.isin(s1h, hset)
    # repeats inside the slice
    _, inv, cnt = np.unique(H['hash'], return_inverse=True, return_counts=True)
    rep_docs = int((cnt[inv] > 1).sum())
    n, T = len(H['hash']), int(H['len'].sum())
    per_shard = []
    for k, sh in enumerate(mh['train']):
        m = H['shard'] == k
        nd, nt = int(m.sum()), int(H['len'][m].sum())
        per_shard.append({'file': sh['file'], 'docs': nd, 'tokens': nt, 'dup_docs': int((m & dup).sum()),
                          'dup_tokens': int(H['len'][m & dup].sum()),
                          'dup_doc_share': round(int((m & dup).sum()) / nd, 6) if nd else None})
    out = {'hq': os.path.abspath(a.hq), 's1': os.path.abspath(a.s1), 'minlen': a.minlen,
           'hash': 'blake2b-8 of the token ids (%s), separator included; prefilter (length, first two tokens)'
                   % (canon or str(dth)),
           'hq_docs': n, 'hq_tokens_in_docs': T, 'hq_train_tokens': hq_tok_total,
           'hq_docs_with_copy_in_s1': int(dup.sum()), 'hq_tokens_with_copy_in_s1': int(H['len'][dup].sum()),
           'hq_doc_share': round(int(dup.sum()) / n, 6) if n else None,
           'hq_token_share': round(int(H['len'][dup].sum()) / T, 6) if T else None,
           's1_docs': s1_docs, 's1_tokens_in_docs': s1_tok, 's1_candidates': s1_cand,
           's1_docs_with_copy_in_hq': int(s1_in_hq.sum()), 's1_tokens_with_copy_in_hq': int(s1l[s1_in_hq].sum()),
           's1_doc_share': round(int(s1_in_hq.sum()) / s1_docs, 6) if s1_docs else None,
           's1_token_share': round(int(s1l[s1_in_hq].sum()) / s1_tok, 6) if s1_tok else None,
           'hq_docs_repeated_inside_hq': rep_docs, 'hq_distinct_docs': int(len(hset)),
           'short_docs': short, 'per_shard': per_shard,
           'shards_ge_99pct': sum(1 for r in per_shard if r['dup_doc_share'] is not None and r['dup_doc_share'] >= 0.99),
           'shards_le_1pct': sum(1 for r in per_shard if r['dup_doc_share'] is not None and r['dup_doc_share'] <= 0.01),
           'inputs_in_meta': mh.get('inputs'), 'seconds': round(time.time() - t0, 1)}
    sub = a.subset_meta or os.path.join(a.hq, 'meta_rep_sub.json')
    if os.path.exists(sub):
        with open(sub) as f:
            sm = json.load(f)
        pref = {e['file']: int(e['n_tokens']) for e in sm['train']}
        files = [sh['file'] for sh in mh['train']]
        inside = np.array([files[k] in pref and st + ln <= pref[files[k]]
                           for k, st, ln in zip(H['shard'].tolist(), H['start'].tolist(), H['len'].tolist())], bool)
        nd, nt = int(inside.sum()), int(H['len'][inside].sum())
        out['subset'] = {'meta': os.path.abspath(sub), 'train_tokens': sm.get('train_tokens'), 'docs_inside': nd,
                         'tokens_in_docs_inside': nt, 'dup_docs': int((inside & dup).sum()),
                         'dup_doc_share': round(int((inside & dup).sum()) / nd, 6) if nd else None,
                         'dup_token_share': round(int(H['len'][inside & dup].sum()) / nt, 6) if nt else None}
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, a.out)
    line = ('overlap_score4_1820: %s train %d docs (>= %d tokens; %.3fB tokens in them): %.2f%% of docs, %.2f%% of tokens '
            'have an exact copy in stage-1 %s train; shards: %d of %d >= 99%%, %d <= 1%%; stage-1 docs with a copy in the '
            'slice %.2f%% (%.2f%% of tokens); %d slice docs repeated inside it'
            % (os.path.basename(a.hq.rstrip('/')), n, a.minlen, T / 1e9, 100 * (out['hq_doc_share'] or 0),
               100 * (out['hq_token_share'] or 0), os.path.basename(a.s1.rstrip('/')), out['shards_ge_99pct'],
               len(per_shard), out['shards_le_1pct'], 100 * (out['s1_doc_share'] or 0), 100 * (out['s1_token_share'] or 0),
               rep_docs))
    if 'subset' in out:
        line += '; A_rep subset %d docs, %.2f%% with a copy' % (out['subset']['docs_inside'],
                                                               100 * (out['subset']['dup_doc_share'] or 0))
    print(line + ' (%.0fs, %s)' % (time.time() - t0, a.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
