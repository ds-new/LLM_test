#!/usr/bin/env python3
"""Cloze contamination check (12-28 08:41 item 5; registered 12-31 before any cloze result of 28612 or DataDecide-300M;
rt_check_0830 important 6). CPU and numpy only. Descriptive: it does not change the registered verdict; the verdict is
also computed on the items without a hit (bootstrap_0900.py --exclude) and reported beside it, and where the two
verdicts differ the result is called sensitive to contamination.

Items: every request string of every item of the 9 tasks as one lm-eval run scored them (its samples files: context +
continuation of each request; for a multiple-choice item that covers the question and every answer option), tokenized
with our tokenizer (add_special_tokens=False). An item's 13-grams: the union over its requests of every 13 consecutive
tokens. Training data: every train shard (data/tok/<source>/meta.json 'train') of the nine sources that step 28612 was
trained on (stage 1: fineweb_edu, zh_fineweb_edu, code, finemath, wiki; anneal B: fineweb_edu_score4,
zh_fineweb_edu_score4, code_anneal, finemath4; wiki is in both), read whole: a superset of the tokens actually drawn.
Hashing: eval_dedup_en.py's ngram_hashes and member (0b0997c0cbaf23e0, imported by path after a hash check); a 2^32-bit
prefilter on the hashes' top bits; chunks of 2^24 tokens that overlap by 12.
An item is a hit when at least one of its 13-grams occurs in a train shard. Also reported: per item the share of its
13-grams found; per task the hits, the items with at least half of their 13-grams found, and the hits per source.
An item whose requests all have fewer than 13 tokens cannot be checked: counted as too short, not as a hit.
Controls (v3, 10:10, rt_check_0930 important 4): 50 training documents (the first 50 of at least 64 tokens in
fineweb_edu's first train shard, at most 256 tokens each, decoded and tokenized again like the items) must all be
hits, and of 50 strings of 64 random tokens (seed 0, decoded and tokenized again) at most 1 may be; otherwise the scan
is not trusted (written with controls_ok false, exit 1). A run made with a limit is refused.
Output OUT_JSON (written once): per task counts, and {"tasks": {task: [doc_id of each hit]}} for bootstrap_0900.py.

    cd /root/autodl-tmp/lm05b_agents/cloze_0900 && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 nice -n 19 \
        /root/autodl-tmp/envs/lm05b_eval/bin/python -I check_0900_contam.py RUN_DIR OUT_JSON

Exit 0 written; 1 written but a control failed; 2 refused.
"""
import glob
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

ROOT = '/root/autodl-tmp'
EVD = ROOT + '/lm05b_agents/eval_dedup_en.py'
EVD_SHA16 = '0b0997c0cbaf23e0'
TOKENIZER = ROOT + '/tokenizer'
DATA = ROOT + '/data/tok'
SOURCES = ('fineweb_edu', 'zh_fineweb_edu', 'code', 'finemath', 'wiki',
           'fineweb_edu_score4', 'zh_fineweb_edu_score4', 'code_anneal', 'finemath4')
TASKS = ('lambada_openai', 'piqa', 'hellaswag', 'winogrande', 'arc_easy', 'arc_challenge', 'social_iqa', 'boolq',
         'openbookqa')
N, BITS, CHUNK = 13, 32, 1 << 24


def refuse(msg):
    print('refused: ' + msg, flush=True)
    sys.exit(2)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def log(*a):
    print(time.strftime('%T'), *a, flush=True)


def requests(r):
    args = r['arguments']
    vals = [args[k] for k in sorted(args, key=lambda s: int(s.rsplit('_', 1)[-1]))] if isinstance(args, dict) else args
    out = []
    for v in vals:
        if isinstance(v, dict):
            out.append(str(v.get('arg_0', '')) + str(v.get('arg_1', '')))
        else:
            out.append(str(v[0]) + str(v[1]))
    return out


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    run, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        refuse('%s exists' % out)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        refuse('run with CUDA_VISIBLE_DEVICES= (CPU only)')
    if sha256_file(EVD)[:16] != EVD_SHA16:
        refuse('%s hash differs from %s' % (EVD, EVD_SHA16))
    spec = importlib.util.spec_from_file_location('eval_dedup_en_0900', EVD)
    evd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evd)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    t0 = time.time()
    rec = {'run': os.path.realpath(run), 'ngram': N, 'bits': BITS, 'chunk': CHUNK, 'sources': list(SOURCES),
           'script_sha16': sha256_file(os.path.abspath(__file__))[:16], 'eval_dedup_en_sha16': EVD_SHA16,
           'tokenizer_json_sha16': sha256_file(os.path.join(TOKENIZER, 'tokenizer.json'))[:16],
           'samples_sha256': {}, 'source_meta_sha16': {}, 'per_task': {}, 'per_source': {}, 'tasks': {}}
    res_files = glob.glob(os.path.join(run, '**', 'results_*.json'), recursive=True)
    if len(res_files) != 1:
        refuse('%d results files in %s' % (len(res_files), run))
    if json.load(open(res_files[0])).get('config', {}).get('limit') is not None:
        refuse('%s was run with a limit' % run)
    items = []  # (task, doc_id, sorted unique 13-gram hashes)
    for task in TASKS:
        p = glob.glob(os.path.join(run, '**', 'samples_%s_*.jsonl' % task), recursive=True)
        if len(p) != 1:
            refuse('%d samples files for %s in %s' % (len(p), task, run))
        rec['samples_sha256'][task] = sha256_file(p[0])
        rows = sorted((json.loads(line) for line in open(p[0])), key=lambda r: r['doc_id'])
        rec.setdefault('doc_hash_sha256', {})[task] = hashlib.sha256('\n'.join(r['doc_hash'] for r in rows).encode()).hexdigest()
        ids = [r['doc_id'] for r in rows]
        if len(set(ids)) != len(ids):
            refuse('repeated doc_id in %s' % p[0])
        texts = [requests(r) for r in rows]
        flat = [s for t in texts for s in t]
        enc = tok(flat, add_special_tokens=False)['input_ids']
        k = 0
        for r, t in zip(rows, texts):
            hs = [evd.ngram_hashes(np.asarray(enc[k + j], dtype=np.uint64), N) for j in range(len(t))]
            k += len(t)
            h = np.unique(np.concatenate(hs)) if hs else np.zeros(0, np.uint64)
            items.append((task, int(r['doc_id']), h))
        log('%s: %d items, %d requests' % (task, len(rows), len(flat)))
    # controls: training documents (positive) and random tokens (negative), decoded and tokenized again like the items
    m0 = evd.meta_of(os.path.join(DATA, 'fineweb_edu'))
    a0 = np.memmap(os.path.join(DATA, 'fineweb_edu', m0['train'][0]['file']), dtype=np.dtype(m0['dtype']), mode='r',
                   shape=(int(m0['train'][0]['n_tokens']),))
    head = np.asarray(a0[:4_000_000])
    sp = np.flatnonzero(head == int(m0.get('sep_token_id', 0)))
    pos_txt = []
    for lo, hi in zip(sp[:-1], sp[1:]):
        if hi - lo - 1 >= 64:
            pos_txt.append(tok.decode(head[lo + 1:min(hi, lo + 1 + 256)].astype(np.int64).tolist()))
        if len(pos_txt) == 50:
            break
    del a0
    rng = np.random.default_rng(0)
    neg_txt = [tok.decode(rng.integers(1, len(tok), size=64).tolist()) for _ in range(50)]
    controls = {}
    for name, txt in (('positive', pos_txt), ('negative', neg_txt)):
        enc = tok(txt, add_special_tokens=False)['input_ids']
        controls[name] = [np.unique(evd.ngram_hashes(np.asarray(e, dtype=np.uint64), N)) for e in enc]
    vals = np.unique(np.concatenate([h for _, _, h in items] + controls['positive'] + controls['negative']))
    log('%d distinct item 13-grams' % len(vals))
    bitmap = np.zeros(1 << (BITS - 3), np.uint8)
    shift = np.uint64(64 - BITS)
    ix = (vals >> shift).astype(np.int64)
    np.bitwise_or.at(bitmap, ix >> 3, (1 << (ix & 7)).astype(np.uint8))
    found_by_src = {}
    total_tokens = 0
    for src in SOURCES:
        d = os.path.join(DATA, src)
        rec['source_meta_sha16'][src] = sha256_file(os.path.join(d, 'meta.json'))[:16]
        m = evd.meta_of(d)
        dt = np.dtype(m['dtype'])
        t1, ntok, parts, held = time.time(), 0, [], 0
        for sh in m['train']:
            arr = np.memmap(os.path.join(d, sh['file']), dtype=dt, mode='r', shape=(int(sh['n_tokens']),))
            ntok += len(arr)
            for lo in range(0, max(0, len(arr) - N + 1), CHUNK):
                hs = evd.ngram_hashes(arr[lo:min(len(arr), lo + CHUNK + N - 1)], N)
                j = (hs >> shift).astype(np.int64)
                c = hs[((bitmap[j >> 3] >> (j & 7).astype(np.uint8)) & 1).astype(bool)]
                if c.size:
                    c = c[evd.member(c, vals)]
                    if c.size:
                        parts.append(np.unique(c))
                        held += parts[-1].size
                if held > 20_000_000:
                    parts = [np.unique(np.concatenate(parts))]
                    held = parts[0].size
            del arr
        found_by_src[src] = np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.uint64)
        total_tokens += ntok
        rec['per_source'][src] = {'train_tokens': int(ntok), 'item_ngrams_found': int(len(found_by_src[src])),
                                  'seconds': round(time.time() - t1, 1)}
        log('%-22s %.3fB tokens, %d item 13-grams found (%.0f s)' % (src, ntok / 1e9, len(found_by_src[src]),
                                                                     time.time() - t1))
    found = np.unique(np.concatenate(list(found_by_src.values())))
    rec['train_tokens'] = int(total_tokens)
    for task in TASKS:
        rows = [(i, h) for t, i, h in items if t == task]
        hits, hit50, short, src_hits = [], 0, 0, {s: 0 for s in SOURCES}
        shares = []
        for i, h in rows:
            if len(h) == 0:
                short += 1
                continue
            f = evd.member(h, found)
            share = float(f.mean())
            shares.append(share)
            if f.any():
                hits.append(i)
                for s in SOURCES:
                    if evd.member(h, found_by_src[s]).any():
                        src_hits[s] += 1
            if share >= 0.5:
                hit50 += 1
        rec['tasks'][task] = sorted(hits)
        rec['per_task'][task] = {'items': len(rows), 'too_short': short, 'hits': len(hits),
                                 'hit_share': len(hits) / max(1, len(rows) - short), 'half_or_more': hit50,
                                 'mean_share_found': float(np.mean(shares)) if shares else None,
                                 'hits_by_source': src_hits}
        log('%-15s %5d items, %4d too short, %5d hits (%.1f%%), %5d with >= 50%% of 13-grams found'
            % (task, len(rows), short, len(hits), 100 * rec['per_task'][task]['hit_share'], hit50))
    ch = {k: sum(1 for h in v if len(h) and evd.member(h, found).any()) for k, v in controls.items()}
    rec['controls'] = {'positive': {'n': len(controls['positive']), 'hits': ch['positive']},
                       'negative': {'n': len(controls['negative']), 'hits': ch['negative']}}
    rec['controls_ok'] = (len(controls['positive']) == 50 and ch['positive'] == 50 and ch['negative'] <= 1)
    log('controls: %d of %d training documents hit, %d of %d random strings hit -> %s' % (
        ch['positive'], len(controls['positive']), ch['negative'], len(controls['negative']),
        'ok' if rec['controls_ok'] else 'FAILED'))
    rec['seconds'] = round(time.time() - t0, 1)
    with open(out, 'x') as f:
        json.dump(rec, f, indent=1)
    log('written %s (%.0f s)' % (out, rec['seconds']))
    sys.exit(0 if rec['controls_ok'] else 1)


if __name__ == '__main__':
    main()
