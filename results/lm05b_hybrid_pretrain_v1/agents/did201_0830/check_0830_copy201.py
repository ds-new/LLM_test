#!/usr/bin/env python3
"""2026-12-31 08:30: exact copies of did201's 201 clean English val documents in every train source, the anneal ones
included (12-30 14:25 decision item (4); 12-31 08:15 item (5), its first step). CPU and numpy only; reads, and writes
copy201_0830.json only (refuses to overwrite it).

Definitions (the same on both sides; this script checks each one):
- did201.json (check_1010_did201.py): the documents of a token file are the runs that start at a separator (token 0) and
  end before the next separator or at the end of the file, kept when at least 32 tokens long (separator included).
  sel_clean / sel_dup are indices into that list for the first fineweb_edu val file, data/tok/fineweb_edu/meta.json
  val[0] (part_0000/val_00000.bin); in range means start < 1024 x 4096 + 1 (did201's eval). sel_dup: in-range documents
  with an exact copy in one of the five stage-1 sources; sel_clean: as many in-range documents without one, matched on
  scored length. A document's offset is the token position of its separator in that file.
- dedup_0720_28612.json (eval_dedup_en.py 0b0997c0cbaf23e0, the relay's command, 12-31 08:05) lists in per_doc the
  in-range documents of every val shard as (shard, start): shard is the index into meta.json's val list, start the token
  offset in that file, in range meaning start < min((n - 1) // 4096, 1024) x 4096 + 1 for shard 0 (eval_tokens 4194304 /
  seq_len 4096 windows); with one val file of at least 4,194,305 tokens this is did201's range and per_doc[i] is did201's
  document i. Its dup flag is "an exact copy in any of the nine sources of the selection" (stage 1 and anneal). The
  per-source bits of the same documents, in the same order, are in the selection cache that the run used
  (selection.cache, dedup_en_sel_1820.npz: dup_mask, bit k = header sources[k]). Both use check_1010_did201.py's test:
  blake2b-8 of the document's tokens (native bytes, separator first) against the train documents (same definition, every
  shard in each source's meta.json train list) that have the same (length, first two tokens).
Steps:
  1. recompute the val documents as check_1010_did201.py does; check that the cache and per_doc list the same
     documents with the same dup flags, that the cache's data fingerprint is that of the current data files
     (eval_dedup_en.py's own fingerprint(), its sha256 checked) and its other settings (any failure: no document is
     placed); then look each of the 201 up by (shard 0, start) in per_doc and place it when found with the same end in
     the cache; also reported: per_doc's range for shard 0 equals did201's and per_doc is exactly the in-range list;
  2. read each placed document's dup flag and source bits;
  3. check the stage-1 bits against did201: no sel_clean document has one and the documents with one are exactly sel_dup;
  4. run check_1010_did201.py's test directly against the train shards of the four anneal sources for every document
     that step 1 did not place, or for all 201 with --scan (then the two answers are compared);
  5. write per document j (sel_clean order): doc, shard, start, end, scored tokens, copy, sources, 13-gram share
     (descriptive, the cache's frac), and the subset without copies; main result: the 201 when none has a copy, else the
     subset without them (14:25 item (4)).
Usage (CPU only; a second or two, about 1-6 min more with --scan, peak RSS about 1-2 GiB):
  cd /root/autodl-tmp/lm05b_agents && CUDA_VISIBLE_DEVICES= nice -n 19 /root/autodl-tmp/envs/lm05b_eval/bin/python -I \\
    check_0830_copy201.py [--scan] > copy201_0830.log 2>&1
Exit status: 0 written; 2 refused (an input missing or not the registered file, the output exists, a selection does not
match); 1 an unexpected error (nothing written).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

ROOT = '/root/autodl-tmp'
AG = ROOT + '/lm05b_agents'
BASE = ROOT + '/data/tok/'
DID = AG + '/did201.json'
DEDUP = AG + '/dedup_0720_28612.json'
CACHE = AG + '/dedup_en_sel_1820.npz'
EVD = AG + '/eval_dedup_en.py'
OUT = AG + '/copy201_0830.json'
SHA = {DID: 'b2b71f084d1494ba', DEDUP: '4526c0a86899a569', CACHE: 'e1d6116cfedf80de', EVD: '0b0997c0cbaf23e0'}
EVAL = 1024 * 4096 + 1
MAXLEN = 1024
STAGE1 = ('fineweb_edu', 'code', 'zh_fineweb_edu', 'finemath', 'wiki')       # check_1010_did201.py SOURCES
ANNEAL = ('fineweb_edu_score4', 'zh_fineweb_edu_score4', 'code_anneal', 'finemath4')


def refuse(msg):
    print('refused: ' + msg, flush=True)
    sys.exit(2)


def sha16(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:16]


def docs_of(a, sep):                       # check_1010_did201.py
    s = np.flatnonzero(a == sep)
    e = np.append(s[1:], len(a)) if len(s) else s
    k = (e - s) >= 32
    return s[k], e[k]


def keys_of(a, s, e):                      # check_1010_did201.py
    L = (e - s).astype(np.uint64)
    t1 = np.zeros(len(s), np.uint64); t2 = np.zeros(len(s), np.uint64)
    ok1 = (s + 1) < e; ok2 = (s + 2) < e
    t1[ok1] = a[s[ok1] + 1]; t2[ok2] = a[s[ok2] + 2]
    return (L << np.uint64(32)) | (t1 << np.uint64(16)) | t2


def h(x):                                  # check_1010_did201.py
    return hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).digest()


def main():
    ap = argparse.ArgumentParser(description="exact copies of did201's 201 clean documents in all train sources")
    ap.add_argument('--scan', action='store_true', help='also test all 201 directly against the anneal sources')
    a = ap.parse_args()
    t0 = time.time()
    if os.path.exists(OUT):
        refuse('output exists: ' + OUT)
    inputs = {}
    for p, want in SHA.items():
        if not os.path.exists(p):
            refuse('missing ' + p)
        inputs[p] = sha16(p)
        if inputs[p] != want:
            refuse('%s has sha256 %s, expected %s' % (p, inputs[p], want))

    st = json.load(open(DID))
    if st.get('maxlen') != MAXLEN or st.get('eval') != EVAL:
        refuse('did201.json maxlen %r eval %r' % (st.get('maxlen'), st.get('eval')))
    SC = [int(i) for i in st['sel_clean']]
    SD = [int(i) for i in st['sel_dup']]
    if len(SC) != 201 or len(set(SC)) != 201 or len(set(SD)) != len(SD) or set(SC) & set(SD):
        refuse('did201.json sel_clean/sel_dup are not 201 distinct, disjoint documents')

    # the val documents, as check_1010_did201.py
    m = json.load(open(BASE + 'fineweb_edu/meta.json'))
    sep, dt = int(m.get('sep_token_id', 0)), np.dtype(m['dtype'])
    vfile, vn = BASE + 'fineweb_edu/' + m['val'][0]['file'], int(m['val'][0]['n_tokens'])
    va = np.asarray(np.memmap(vfile, dtype=dt, mode='r', shape=(vn,)))
    vs, ve = docs_of(va, sep)
    N = int((vs < EVAL).sum())             # vs increases, so the in-range documents are the first N
    if max(SC + SD) >= N:
        refuse('a did201 document is not in range')
    print('val file %s: %d tokens, %d documents >= 32 tokens, %d in range (start < %d)' % (vfile, vn, len(vs), N, EVAL),
          flush=True)

    # step 1: can dedup_0720_28612.json and its cache place the 201?
    X = json.load(open(DEDUP))
    S, P = X['selection'], X['per_doc']
    T = int(S['seq_len'])
    use0 = min((vn - 1) // T, int(S['eval_tokens']) // T) if vn >= T + 1 else 0
    cov0 = use0 * T + 1 if use0 > 0 else 0
    left = int(S['eval_tokens']) // T - use0
    z = np.load(CACHE, allow_pickle=False)
    H = json.loads(str(z['header']))
    names = list(H['sources'])
    zs, ze, zk, zm = z['start'], z['end'], z['shard'], z['dup_mask'].astype(np.int64)
    zf = z['frac']
    pd_start = np.array(P['start'], np.int64)
    gchecks = {                            # needed before the cache's flags are used for any document
        'per_doc_from_this_cache': os.path.abspath(S['cache']) == os.path.abspath(CACHE),
        'val_src_fineweb_edu': S['val_src'] == 'fineweb_edu' and H['val_src'] == 'fineweb_edu',
        'minlen_32_maxlen_1024': int(S['minlen']) == 32 and int(S['maxlen']) == MAXLEN,
        'native_dtype_hash': S['hash_dtype'] == str(dt) == H['hash_dtype'],
        'sources_cover_stage1_and_anneal': set(STAGE1) | set(ANNEAL) <= set(S['sources']),
        'cache_sources_equal_selection': names == list(S['sources']),
        'cache_fp_equal_selection': H['fp_data'] == S['fp_data'],
        'cache_and_per_doc_same_documents': len(zs) == len(P['start']) and all(len(v) == len(zs) for v in P.values())
                                            and [int(x) for x in zk] == [int(x) for x in P['shard']]
                                            and [int(x) for x in zs] == [int(x) for x in P['start']],
        'cache_dup_equals_per_doc_dup': len(zm) == len(P['dup']) and [bool(x) for x in (zm != 0)] == [bool(x) for x in P['dup']],
    }
    try:                                   # the cache key of the current data files, by eval_dedup_en.py's own code
        spec = importlib.util.spec_from_file_location('eval_dedup_en_0830', EVD)
        evd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evd)
        ns = argparse.Namespace(data_root=BASE.rstrip('/'), val_src='fineweb_edu', sources=list(H['sources']),
                                eval_tokens=int(H['eval_tokens']), seq_len=int(H['seq_len']), minlen=int(H['minlen']),
                                maxlen=int(H['maxlen']))
        fp_now, _ = evd.fingerprint(ns)
        gchecks['cache_fp_equals_current_data'] = fp_now == H['fp_data']
    except (OSError, KeyError, ValueError) as e:
        fp_now = repr(e)
        gchecks['cache_fp_equals_current_data'] = False
    ok_all = all(gchecks.values())
    # the same documents on both sides (descriptive once the per-document lookup below is done)
    ichecks = {'range_shard0_equals_did201': cov0 == EVAL,
               'no_other_val_shard_in_range': left == 0 or len(m['val']) == 1,
               'per_doc_shard_all_0': all(int(k) == 0 for k in P['shard']),
               'per_doc_count_equals_in_range': len(P['start']) == N,
               'per_doc_start_equals_val_documents': len(P['start']) == N and bool((pd_start == vs[:N]).all()),
               'cache_end_equals_val_documents': len(ze) == N and bool((ze == ve[:N]).all())}
    for k, v in list(gchecks.items()) + list(ichecks.items()):
        print('check %-36s %s' % (k, 'ok' if v else 'FAILED'), flush=True)
    # per document: (shard 0, start) looked up in per_doc; placed when found with the same end in the cache
    at = {(int(k), int(s0)): q for q, (k, s0) in enumerate(zip(P['shard'], P['start']))} if ok_all else {}
    def place(i):
        q = at.get((0, int(vs[i])))
        return q if (q is not None and int(ze[q]) == int(ve[i])) else None
    qc = {i: place(i) for i in SC}
    qd = {i: place(i) for i in SD}
    nplaced = sum(1 for q in qc.values() if q is not None)
    print('cache fingerprint %s, current %s; per_doc and the cache place %d of the 201 documents by (shard, start)' % (
        H['fp_data'], fp_now, nplaced), flush=True)

    # steps 2 and 3
    s1bits = sum(1 << k for k, n in enumerate(names) if n in STAGE1)
    anbits = sum(1 << k for k, n in enumerate(names) if n in ANNEAL)
    bits = lambda x: [n for k, n in enumerate(names) if (int(x) >> k) & 1]
    consist = None
    if ok_all and all(q is not None for q in qd.values()):
        s1_q = set(int(q) for q in np.flatnonzero((zm & s1bits) != 0))
        anneal_only = [int(q) for q in np.flatnonzero(((zm & anbits) != 0) & ((zm & s1bits) == 0))]
        rev = {q: i for i, q in list(qc.items()) + list(qd.items()) if q is not None}
        consist = {'sel_clean_with_stage1_copy': [j for j, i in enumerate(SC) if qc[i] is not None and zm[qc[i]] & s1bits],
                   'stage1_copy_docs_equal_sel_dup': s1_q == set(qd.values()),
                   'stage1_copy_docs': len(s1_q),
                   'in_range_docs_with_anneal_copy_only': [{'per_doc_index': q, 'start': int(zs[q]), 'sources': bits(zm[q]),
                                                            'in_sel_clean': rev.get(q) in set(SC),
                                                            'in_sel_dup': rev.get(q) in set(SD)} for q in anneal_only],
                   'sel_dup_with_anneal_copy_too': sum(1 for q in qd.values() if zm[q] & anbits)}
        print('stage-1 bits: %d documents, equal to sel_dup: %s; sel_clean with a stage-1 bit: %d; in-range documents with '
              'an anneal copy only: %d (%d in sel_clean)' % (
                  len(s1_q), consist['stage1_copy_docs_equal_sel_dup'], len(consist['sel_clean_with_stage1_copy']),
                  len(anneal_only), sum(1 for x in consist['in_range_docs_with_anneal_copy_only'] if x['in_sel_clean'])),
              flush=True)

    # step 4: check_1010_did201.py's test against the anneal sources
    targets = [j for j, i in enumerate(SC) if a.scan or qc[i] is None]
    scan, found = None, {}
    if targets:
        docs = [SC[j] for j in targets]
        th = {}
        for i in docs:
            th.setdefault(h(va[vs[i]:ve[i]]), []).append(i)
        vk = np.unique(keys_of(va, vs[docs], ve[docs]))
        found = {i: [] for i in docs}
        scan = {}
        for d in ANNEAL:
            md = json.load(open(BASE + d + '/meta.json'))
            if int(md.get('sep_token_id', 0)) != sep or np.dtype(md['dtype']) != dt:
                refuse('%s: separator %s / dtype %s differ from the val file (%d / %s): check_1010_did201.py hashes native '
                       'bytes' % (d, md.get('sep_token_id'), md['dtype'], sep, dt))
            t1, nd, nc, nh, ntok = time.time(), 0, 0, 0, 0
            for sh in md['train']:
                arr = np.memmap(BASE + d + '/' + sh['file'], dtype=np.dtype(md['dtype']), mode='r',
                                shape=(int(sh['n_tokens']),))
                s, e = docs_of(arr, sep)
                nd += len(s); ntok += len(arr)
                cand = np.flatnonzero(np.isin(keys_of(arr, s, e), vk)) if len(s) else []
                nc += len(cand)
                for c in list(cand):
                    for i in th.get(h(arr[s[c]:e[c]]), ()):
                        found[i].append([d, sh['file'], int(s[c])])
                        nh += 1
                del arr
            scan[d] = {'shards': len(md['train']), 'tokens': ntok, 'docs': nd, 'candidates': nc, 'exact_copies': nh,
                       'seconds': round(time.time() - t1, 1)}
            print('scan %-22s %d shards, %.3fB tokens, %d documents, %d candidates, %d exact copies of the %d targets '
                  '(%.0fs)' % (d, len(md['train']), ntok / 1e9, nd, nc, nh, len(docs), time.time() - t1), flush=True)

    # step 5
    rows = []
    for j, i in enumerate(SC):
        r = {'j': j, 'doc': i, 'shard': 0, 'start': int(vs[i]), 'end': int(ve[i]),
             'tokens_scored': int(min(ve[i] - vs[i], MAXLEN + 1) - 1)}
        q = qc[i]
        if q is not None:
            src = bits(zm[q])
            r.update({'via': 'cache', 'per_doc_index': q, 'copy': bool(zm[q] != 0), 'sources': src,
                      'ngram13_frac': None if not np.isfinite(zf[q]) else round(float(zf[q]), 6)})
            if i in found:
                sc_src = sorted(set(x[0] for x in found[i]))
                r['scan_sources'] = sc_src
                r['scan_locations'] = found[i]
                r['scan_agrees'] = sc_src == sorted(x for x in src if x in ANNEAL)
        else:
            sc_src = sorted(set(x[0] for x in found[i]))
            r.update({'via': 'scan (anneal sources; stage-1 sources as did201)', 'copy': bool(sc_src), 'sources': sc_src,
                      'scan_locations': found[i], 'ngram13_frac': None})
        rows.append(r)
    copies = [r for r in rows if r['copy']]
    by_src = {}
    for r in copies:
        for s_ in r['sources']:
            by_src[s_] = by_src.get(s_, 0) + 1
    subset = [r['j'] for r in rows if not r['copy']]
    disagree = [r['j'] for r in rows if r.get('scan_agrees') is False]
    fr = [r['ngram13_frac'] for r in rows if r['ngram13_frac'] is not None]
    out = {
        'what': "exact copies of did201.json's 201 sel_clean documents in all train sources (stage 1 and anneal)",
        'n_docs': 201, 'n_copy': len(copies), 'n_copy_by_source': by_src,
        'n_copy_anneal': sum(1 for r in copies if any(s_ in ANNEAL for s_ in r['sources'])),
        'subset_without_copies': subset, 'n_subset': len(subset),
        'main_result': 'all_201' if not copies else 'subset_without_copies',
        'main_result_rule': '12-30 14:25 item (4): copies found -> the subset without them is the main result and the 201 '
                            'are descriptive; none found -> the 201 (the subset is the same documents)',
        'placed_by_cache': nplaced, 'checks': gchecks, 'checks_same_documents': ichecks, 'stage1_consistency': consist,
        'scan': scan, 'scanned_docs_j': targets, 'scan_disagrees_with_cache': disagree if any('scan_agrees' in r for r in rows) else None,
        'ngram13_frac_summary': None if not fr else {
            'docs': len(fr), 'ge_0.5': sum(1 for x in fr if x >= 0.5), 'ge_0.2': sum(1 for x in fr if x >= 0.2),
            'ge_0.05': sum(1 for x in fr if x >= 0.05), 'zero': sum(1 for x in fr if x == 0),
            'use': 'descriptive only: share of a document\'s first-1024-token 13-grams seen anywhere in the nine train '
                   'splits (the cache\'s frac); not part of any subset'},
        'definitions': {
            'did201': 'sel_clean[j] = index into the >= 32-token documents (separator first, to the next separator or the '
                      'file end) of %s; start = token offset of its separator; in range: start < %d' % (vfile, EVAL),
            'per_doc': 'dedup_0720_28612.json per_doc (shard = index into meta val list, start = token offset in that '
                       'file); shard 0 is the same file; range of shard 0 = min((n - 1) // %d, %d) x %d + 1 = %d' % (
                           T, int(S['eval_tokens']) // T, T, cov0),
            'copy': "blake2b-8 of the document's tokens (native %s bytes, separator first) equal to a train document's, "
                    "among those with the same (length, first two tokens); train documents defined as above, every shard of "
                    "each source's meta.json train list" % dt,
            'sources_order': names},
        'inputs': {os.path.basename(p): v for p, v in inputs.items()},
        'val': {'file': vfile, 'n_tokens': vn, 'docs_ge32': int(len(vs)), 'in_range': N, 'sep': sep, 'dtype': str(dt)},
        'cache': {'path': CACHE, 'fp_data': H['fp_data'], 'fp_now': fp_now, 'built': H.get('built'),
                  'source_stats': H.get('source_stats')},
        'docs': rows,
        'script_sha256_16': sha16(os.path.abspath(__file__)), 'time': time.strftime('%F %T'),
        'seconds': round(time.time() - t0, 1)}
    with open(OUT, 'x') as f:
        json.dump(out, f)
    print('201 documents: %d with an exact copy (%s); main result: %s (%d documents)%s' % (
        len(copies), ', '.join('%s %d' % kv for kv in by_src.items()) or 'none in any source', out['main_result'],
        len(subset) if copies else 201,
        '' if not any('scan_agrees' in r for r in rows) else '; the direct scan agrees with the cache on %d of %d' % (
            sum(1 for r in rows if r.get('scan_agrees')), sum(1 for r in rows if 'scan_agrees' in r))),
        flush=True)
    if fr:
        print('13-gram share (descriptive): %(ge_0.5)d of the 201 at >= 0.5, %(ge_0.2)d at >= 0.2, %(zero)d at 0' %
              out['ngram13_frac_summary'], flush=True)
    print('wrote %s (%.1fs)' % (OUT, time.time() - t0), flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:                 # nothing is written on an error
        print('error: %r' % (e,), flush=True)
        sys.exit(1)
