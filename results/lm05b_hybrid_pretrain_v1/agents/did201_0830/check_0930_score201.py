#!/usr/bin/env python3
"""2026-12-31 08:30: our checkpoints on did201's 201 clean English val documents (sel_clean), per document, by
check_1010_did201.py's CPU fp32 path, and the paired comparison with DataDecide-300M's saved per-document values
(12-30 02:45 decision item (2); 14:25 item (4): 28612 is the main model, avg_last4 and 22889 descriptive; 12-31 08:15
item (5)). A new file; nothing in it is run before the red team has reviewed it.
v0930 (2026-12-31 09:55; check_0830_score201.py 40b6c52cf0779a79 revised after the red-team review rt_check_201_0930):
--pair needs a passing selftest on all 201 documents, refuses when any selftest file present did not pass, and refuses
when the selftest and the scored files were written by another script, python or torch; avg_last4's checkpoint path and
the two registered model.pt sizes and times are checked; a copy201_0830.json whose --scan disagreed with its cache is
refused; every scoring first needs copy201_0830.json (copies are checked before scores, 14:25 item (4)); outputs are
written to a .tmp file and renamed, so an error leaves no partial file; an unexpected error prints its traceback. The
main model is labelled "main": bits/byte here is a measurement with no decision line (the near-parity line is for the
8 cloze tasks only).

Scoring, one checkpoint per run (--ckpt DIR --name NAME; --selftest 22889):
- documents: did201.json's sel_clean (b2b71f084d1494ba), indices into the >= 32-token documents of the first fineweb_edu
  val file, found as check_1010_did201.py finds them;
- each document alone, separator first, its first 1024 predicted tokens (at most 1025 tokens in), the model built as
  check_1010_did201.py builds it: lm05b.model.model.LM of /root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml with
  attn_backend sdpa and gdn_backend torch, the checkpoint's model.pt loaded strictly, .float().eval(), 3 torch threads;
  NLL = cross_entropy(logits[0].float(), targets, sum); the checkpoint's meta.json model_config must equal the yaml's;
- bytes: UTF-8 bytes of the decoded scored tokens (check_0140_dd201.py / check_1415_ddconv.py), computed before the model
  is loaded and required to equal dd201_0140_datadecide-fwedu-300m_step45787.json's (dd21911984199026); the scored token
  counts must equal did201.json's;
- writes did201_0830_<NAME>.json (rows j, doc, start, end, tokens, nll, bytes; totals; model.pt size, mtime and sha256;
  meta.json step and averaged_from as recorded, the name given on the command line); refuses to overwrite it;
- --selftest 22889 scores runs/a800x2_s1/ckpt/step_00022889 the same way, writes did201_0830_selftest22889.json (with
  --docs K < 201: the first K, did201_0830_selftest22889_firstK.json) and compares every document with did201.json's
  cached step-22889 values: exit 0 only when every NLL is bit-identical and every token count equal.
Pair (--pair [--main step28612] [--describe avg_last4 ...]): reads did201_0830_<main>.json (its checkpoint must be
runs/a800x2_anneal/ckpt/step_00028612, the main model) and the --describe files, did201.json's step 22889
(descriptive), dd201_0140_datadecide-fwedu-300m (the reference) and -530m (b7c72fecd2a3ed95; upper bound, bits/byte and gap
only), copy201_0830.json (the documents without exact copies) and a passing selftest file on all 201 documents (unless
--without-selftest, which is recorded). For each of our models, against DataDecide-300M, on all 201, on the subset without
copies and on the first 32 (the 14:15 set): bits/byte = sum NLL / (ln 2 x B), B the summed bytes; gap = ours - reference;
standard error with B fixed, sqrt(n) sd_j((nll_ours_j - nll_ref_j) / (ln 2 B)) (check_0140_dd201.py), and the ratio
(linearised) one, sqrt(n) sd_j((a_j - gap b_j) / B) with a_j = (nll_ours_j - nll_ref_j) / ln 2 (01:40 red team minor 2),
each with gap + 1.96 se; a document bootstrap, 2000 draws, seed 140, numerator and denominator drawn together
(check_0140_dd201.py, descriptive); documents where ours is lower; nats per token. Also, descriptive: paired changes
main - 22889 and describe - main with both standard errors. The main set is the subset when copy201_0830.json found
copies, else the 201 (14:25 item (4)). No verdict word is printed: this is a measurement with no decision line. Writes
pair201_0830.json; refuses to overwrite it.
Usage (CPU only; from /root/autodl-tmp/lm05b_agents; each scoring about 15 min, peak RSS about 4.5 GiB):
  export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; PY=/root/autodl-tmp/envs/lm05b_eval/bin/python
  nice -n 19 $PY -I check_0930_score201.py --selftest 22889 [--docs 32]
  nice -n 19 $PY -I check_0930_score201.py --ckpt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00028612 --name step28612
  nice -n 19 $PY -I check_0930_score201.py --ckpt /root/autodl-tmp/runs/a800x2_anneal/avg_last4 --name avg_last4
  nice -n 19 $PY -I check_0930_score201.py --pair
Exit status: 0 done; 1 selftest not reproduced (its output is still written) or an unexpected error; 2 refused (nothing
scored or written).
"""
import argparse
import glob
import traceback
import hashlib
import json
import math
import os
import re
import resource
import statistics as stt
import sys
import time

import numpy as np

ROOT = '/root/autodl-tmp'
AG = ROOT + '/lm05b_agents'
BASE = ROOT + '/data/tok/'
CODE = ROOT + '/lm05b'
CFG = CODE + '/configs/model/main_hybrid_acap.yaml'
TOKJ = ROOT + '/tokenizer/tokenizer.json'
DID = AG + '/did201.json'
DD300 = AG + '/dd201_0140_datadecide-fwedu-300m_step45787.json'
DD530 = AG + '/dd201_0140_datadecide-fwedu-530m_step57776.json'
COPY = AG + '/copy201_0830.json'
SHA = {DID: 'b2b71f084d1494ba', DD300: 'dd21911984199026', DD530: 'b7c72fecd2a3ed95'}
S1_CKPT = ROOT + '/runs/a800x2_s1/ckpt/step_%08d'
CRITERION = ROOT + '/runs/a800x2_anneal/ckpt/step_00028612'
AVG4 = ROOT + '/runs/a800x2_anneal/avg_last4'
# model.pt size and modification time read on the instance by the red team (rt_check_201_0930 minor 4)
# (rt_check_201_1020 minor 2: integer epoch seconds of the modification time, checked before scoring and when pairing)
MODEL_PT = {'/root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00028612': (2109983443, 1798658937),
            '/root/autodl-tmp/runs/a800x2_anneal/avg_last4': (2109965267, 1798658954)}  # literal paths
OUT = AG + '/did201_0830_%s.json'
PAIR_OUT = AG + '/pair201_0830.json'
EVAL = 1024 * 4096 + 1
MAXLEN = 1024
THREADS = 3
SEED, NBOOT = 140, 2000
LN2 = math.log(2)
NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')


def refuse(msg):
    print('refused: ' + msg, flush=True)
    sys.exit(2)


def sha16(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:16]


def need(p):
    if not os.path.exists(p):
        refuse('missing ' + p)


def load_registered(p):
    need(p)
    got = sha16(p)
    if got != SHA[p]:
        refuse('%s has sha256 %s, expected %s' % (p, got, SHA[p]))
    with open(p) as f:
        return json.load(f), got


def did201():
    st, sh = load_registered(DID)
    if st.get('maxlen') != MAXLEN or st.get('eval') != EVAL:
        refuse('did201.json maxlen %r eval %r' % (st.get('maxlen'), st.get('eval')))
    sel = [int(i) for i in st['sel_clean']]
    if len(sel) != 201 or len(set(sel)) != 201:
        refuse('did201.json sel_clean is not 201 distinct documents')
    c = st['res']['22889']['clean']
    if len(c['nll_sum']) != 201 or len(c['tokens']) != 201:
        refuse("did201.json res['22889']['clean'] is not 201 documents")
    return st, sel, sh


def dd_rows(p, sel):
    X, sh = load_registered(p)
    R = X['rows']
    if len(R) != len(sel) or any(int(r['j']) != j or int(r['doc']) != sel[j] for j, r in enumerate(R)):
        refuse('%s rows are not sel_clean in order' % p)
    return R, sh


def docs_of(a, sep):                       # check_1010_did201.py
    s = np.flatnonzero(a == sep)
    e = np.append(s[1:], len(a)) if len(s) else s
    k = (e - s) >= 32
    return s[k], e[k]


# ----------------------------------------------------------------------------------------------------------- scoring
def publish(tmp, out):
    """tmp -> out without ever replacing an existing out (os.link fails if out exists)."""
    os.link(tmp, out)
    os.unlink(tmp)


def model_pt_ok(ckpt):
    reg = MODEL_PT.get(os.path.abspath(ckpt))
    if reg is None:
        return None
    st = os.stat(os.path.join(ckpt, 'model.pt'))
    return (st.st_size, int(st.st_mtime)) == reg


def check_copy(sel):
    """copy201_0830.json must exist and list sel_clean in order before anything is scored (14:25 item (4))."""
    need(COPY)
    cp = json.load(open(COPY))
    if cp.get('n_docs') != 201 or [int(d['doc']) for d in cp['docs']] != sel or \
            [int(d['j']) for d in cp['docs']] != list(range(201)):
        refuse('copy201_0830.json does not list sel_clean in order')
    if any(d.get('scan_agrees') is False for d in cp['docs']):
        refuse('copy201_0830.json: the --scan disagrees with the cache for some documents; resolve that first')
    return cp


def score(ckpt, name, ndocs, step=None):
    out = OUT % name
    for p in (out, out + '.tmp'):
        if os.path.exists(p):
            refuse('output exists: ' + p)
    if os.environ.get('CUDA_VISIBLE_DEVICES', None) != '':
        refuse('run with CUDA_VISIBLE_DEVICES= (empty: CPU only)')
    ckpt = os.path.abspath(ckpt)
    for f in ('model.pt', 'meta.json', 'DONE'):
        need(os.path.join(ckpt, f))
    if model_pt_ok(ckpt) is False:
        refuse('%s/model.pt size or modification time differ from the registered %s' % (ckpt, MODEL_PT[ckpt]))
    with open(os.path.join(ckpt, 'meta.json')) as f:
        meta = json.load(f)
    st, sel, did_sha = did201()
    check_copy(sel)
    R3, dd_sha = dd_rows(DD300, sel)
    ref = st['res']['22889']['clean']
    sel = sel[:ndocs]
    t0 = time.time()

    # the documents, as check_1010_did201.py
    m = json.load(open(BASE + 'fineweb_edu/meta.json'))
    sep, dt = int(m.get('sep_token_id', 0)), np.dtype(m['dtype'])
    vfile = BASE + 'fineweb_edu/' + m['val'][0]['file']
    va = np.asarray(np.memmap(vfile, dtype=dt, mode='r', shape=(int(m['val'][0]['n_tokens']),)))
    vs, ve = docs_of(va, sep)
    if max(sel) >= len(vs) or not all(int(vs[i]) < EVAL for i in sel):
        refuse('a sel_clean document is not an in-range document of ' + vfile)

    # bytes and token counts before any model (check_0140_dd201.py's byte count)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKJ)
    rows, bad = [], []
    for j, i in enumerate(sel):
        toks = np.asarray(va[vs[i]:min(ve[i], vs[i] + MAXLEN + 1)]).astype(np.int64)
        nb = len(tok.decode(toks[1:].tolist(), skip_special_tokens=False).encode('utf-8'))
        rows.append({'j': j, 'doc': i, 'start': int(vs[i]), 'end': int(ve[i]), 'tokens': int(len(toks) - 1), 'bytes': nb})
        if nb != int(R3[j]['bytes']) or len(toks) - 1 != int(ref['tokens'][j]):
            bad.append((j, i, nb, R3[j]['bytes'], len(toks) - 1, ref['tokens'][j]))
    if bad:
        refuse('%d documents differ from the registered bytes / token counts (j, doc, bytes, registered, tokens, '
               'registered): %s' % (len(bad), bad[:5]))
    print('%d documents, %d scored tokens, %d bytes (equal to dd201_0140 and did201.json)' % (
        len(rows), sum(r['tokens'] for r in rows), sum(r['bytes'] for r in rows)), flush=True)

    # the model, as check_1010_did201.py
    import torch
    torch.set_num_threads(THREADS)
    if torch.cuda.is_available():
        refuse('a GPU is visible to this process')
    sys.path.insert(0, CODE)
    from lm05b.config import load_model_config, to_dict
    from lm05b.model.model import LM
    F = torch.nn.functional
    cfg = load_model_config(CFG)
    mine, theirs = to_dict(cfg), meta.get('model_config') or {}
    diff = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
    if diff:
        refuse('%s/meta.json model_config differs from %s in %s' % (ckpt, CFG, diff))
    cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
    print('pid %d | python %s | torch %s | threads %d | GPU visible %s | checkpoint %s (meta step %s%s)' % (
        os.getpid(), sys.executable, torch.__version__, torch.get_num_threads(), torch.cuda.is_available(), ckpt,
        meta.get('step'), ', averaged from %d' % len(meta['averaged_from']) if meta.get('averaged_from') else ''),
        flush=True)
    mdl = LM(cfg)
    mdl.load_state_dict(torch.load(os.path.join(ckpt, 'model.pt'), map_location='cpu', weights_only=True), strict=True)
    mdl = mdl.float().eval()
    t1 = time.time()
    print('loaded in %.0fs' % (t1 - t0), flush=True)
    for r in rows:
        i = r['doc']
        x = torch.as_tensor(va[vs[i]:min(ve[i], vs[i] + MAXLEN + 1)].astype(np.int64)).view(1, -1)
        with torch.no_grad():
            lg = mdl(x[:, :-1])
        r['nll'] = F.cross_entropy(lg[0].float(), x[0, 1:], reduction='sum').item()
        if int(x.shape[1] - 1) != r['tokens']:
            refuse('token count changed for document %d' % i)
        if (r['j'] + 1) % 25 == 0 or r['j'] + 1 == len(rows):
            print('%d / %d documents, %.0fs' % (r['j'] + 1, len(rows), time.time() - t1), flush=True)
    del mdl
    secs = time.time() - t1
    B = sum(r['bytes'] for r in rows)
    nl = sum(r['nll'] for r in rows)
    res = {'name': name, 'ckpt': ckpt, 'meta_step': meta.get('step'), 'averaged_from': meta.get('averaged_from'),
           'model_pt': {'size': os.path.getsize(os.path.join(ckpt, 'model.pt')),
                        'mtime_epoch': int(os.stat(os.path.join(ckpt, 'model.pt')).st_mtime),
                        'mtime': time.strftime('%F %T', time.localtime(os.path.getmtime(os.path.join(ckpt, 'model.pt')))),
                        'sha256_16': sha16(os.path.join(ckpt, 'model.pt'))},
           'docs': len(rows), 'tokens': sum(r['tokens'] for r in rows), 'bytes': B, 'nll_nats': nl,
           'bpb': nl / (LN2 * B), 'nats_per_token': nl / sum(r['tokens'] for r in rows),
           'path': {'config': CFG, 'attn_backend': 'sdpa', 'gdn_backend': 'torch', 'dtype': 'fp32', 'threads': THREADS,
                    'maxlen': MAXLEN, 'scoring': 'each document alone, separator first (check_1010_did201.py)'},
           'inputs': {'did201.json': did_sha, os.path.basename(DD300): dd_sha, 'val_file': vfile},
           'env': {'python': sys.executable, 'torch': torch.__version__, 'pid': os.getpid(),
                   'omp_num_threads': os.environ.get('OMP_NUM_THREADS'), 'cuda_visible_devices': ''},
           'seconds_scoring': round(secs, 1), 'seconds_total': round(time.time() - t0, 1),
           'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0,
           'script_sha256_16': sha16(os.path.abspath(__file__)), 'time': time.strftime('%F %T'), 'rows': rows}
    rc = 0
    if step is not None:
        c = st['res'][str(step)]['clean']
        same = [r['nll'] == c['nll_sum'][r['j']] for r in rows]
        dif = [abs(r['nll'] - c['nll_sum'][r['j']]) for r in rows]
        rel = [abs(r['nll'] - c['nll_sum'][r['j']]) / abs(c['nll_sum'][r['j']]) for r in rows]
        tok_ok = all(r['tokens'] == c['tokens'][r['j']] for r in rows)
        exact = all(same) and tok_ok
        res['selftest'] = {'step': step, 'docs': len(rows), 'exact': exact, 'tokens_equal': tok_ok,
                           'nll_bit_identical': sum(same), 'max_abs_diff_nats': max(dif), 'max_rel_diff': max(rel),
                           'against': "did201.json res['%d']['clean'] (check_1010_did201.py, 12-29 23:26-23:55)" % step}
        print('selftest %d: %d of %d documents bit-identical to did201.json, token counts equal: %s, max |diff| %.3g nats '
              '(relative %.3g) -> %s' % (step, sum(same), len(rows), tok_ok, max(dif), max(rel),
                                         'REPRODUCED' if exact else 'NOT reproduced'), flush=True)
        rc = 0 if exact else 1
    with open(out + '.tmp', 'x') as f:
        json.dump(res, f)
    publish(out + '.tmp', out)
    print('%s: %d documents, %d bytes, %.6f bits/byte, %.5f nats/token | scoring %.0fs | peak RSS %.2f GiB | wrote %s' % (
        name, len(rows), B, res['bpb'], res['nats_per_token'], secs, res['peak_rss_gib'], out), flush=True)
    return rc


# -------------------------------------------------------------------------------------------------------------- pair
def summary(o, r, b, ot, rt):
    """ours o_j vs reference r_j (nats), bytes b_j, token counts ot_j / rt_j: check_0140_dd201.py's summary plus the
    ratio standard error and the 95% upper bounds."""
    n, B = len(o), sum(b)
    ref, ou = sum(r) / (LN2 * B), sum(o) / (LN2 * B)
    d = [(x - y) / (LN2 * B) for x, y in zip(o, r)]
    gap = sum(d)
    se_b = math.sqrt(n) * stt.stdev(d)
    se_r = math.sqrt(n) * stt.stdev([((x - y) / LN2 - gap * bb) / B for x, y, bb in zip(o, r, b)])
    g = np.random.default_rng(SEED)
    dn = np.array([x - y for x, y in zip(o, r)]); bb = np.array(b, dtype=np.float64)
    boot = []
    for _ in range(NBOOT):
        k = g.integers(0, n, n)
        boot.append(dn[k].sum() / (LN2 * bb[k].sum()))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'docs': n, 'bytes': B, 'ref_bpb': ref, 'ours_bpb': ou, 'gap_bpb': gap, 'gap_rel_to_ref': gap / ref,
            'se_B_fixed': se_b, 'se_ratio': se_r, 'upper95_B_fixed': gap + 1.96 * se_b, 'upper95_ratio': gap + 1.96 * se_r,
            'boot95': [float(lo), float(hi)], 'boot_sd': float(np.std(boot, ddof=1)),
            'docs_ours_lower': sum(1 for x, y in zip(o, r) if x - y < 0),
            'ours_nats_per_token': sum(o) / sum(ot), 'ref_nats_per_token': sum(r) / sum(rt)}


def change(o1, o2, b):
    """paired change model 1 - model 2 on the same documents (bits/byte), with both standard errors (descriptive)."""
    n, B = len(o1), sum(b)
    d = [(x - y) / (LN2 * B) for x, y in zip(o1, o2)]
    dl = sum(d)
    return {'docs': n, 'delta_bpb': dl, 'se_B_fixed': math.sqrt(n) * stt.stdev(d),
            'se_ratio': math.sqrt(n) * stt.stdev([((x - y) / LN2 - dl * bb) / B for x, y, bb in zip(o1, o2, b)]),
            'docs_lower': sum(1 for x, y in zip(o1, o2) if x < y)}


def pair(main_name, describe, without_selftest):
    for p in (PAIR_OUT, PAIR_OUT + '.tmp'):
        if os.path.exists(p):
            refuse('output exists: ' + p)
    st, sel, did_sha = did201()
    R3, sh3 = dd_rows(DD300, sel)
    R5, sh5 = dd_rows(DD530, sel) if os.path.exists(DD530) else (None, None)
    if R5 is not None and any(int(x['bytes']) != int(y['bytes']) for x, y in zip(R3, R5)):
        refuse('the 300M and 530M files count different bytes')
    b = [int(x['bytes']) for x in R3]
    c = st['res']['22889']['clean']
    if [float(x['ours_nll']) for x in R3] != [float(v) for v in c['nll_sum']] or \
            [int(x['ours_tokens']) for x in R3] != [int(v) for v in c['tokens']]:
        refuse("dd201_0140's ours columns are not did201.json's step 22889")
    cp, cp_sha = check_copy(sel), sha16(COPY)
    subset = [int(d['j']) for d in cp['docs'] if not d['copy']]
    if subset != [int(j) for j in cp['subset_without_copies']]:
        refuse('copy201_0830.json subset_without_copies does not match its copy flags')
    main_set = 'all201' if len(subset) == 201 else 'subset'
    # the selftest (check_1010_did201.py's values reproduced by this path)
    me = sha16(os.path.abspath(__file__))
    tests = []
    for p in sorted(glob.glob(OUT % 'selftest22889*')):
        try:
            X = json.load(open(p))
            tests.append((p, X['selftest'], X.get('script_sha256_16'), X.get('env', {})))
        except (OSError, ValueError, KeyError):
            refuse('unreadable selftest file %s' % p)
    seen = [os.path.basename(p) for p, _, _, _ in tests]
    st_env = None
    if without_selftest:
        selftest = {'skipped': '--without-selftest', 'files_seen': seen}
    else:
        bad = [os.path.basename(p) for p, t, _, _ in tests if t.get('exact') is not True]
        if bad:
            refuse('selftest files that did not pass: %s (a failed selftest stops this round)' % bad)
        full = [(p, t, h, e) for p, t, h, e in tests if int(t.get('docs', 0)) == 201]
        if not full:
            refuse('no passing selftest on all 201 documents (seen: %s); run --selftest 22889 first' % seen)
        p, t, h, e = full[0]
        if h != me:
            refuse('%s was written by script %s, this is %s' % (os.path.basename(p), h, me))
        st_env = (e.get('python'), e.get('torch'))
        selftest = {'file': os.path.basename(p), 'sha256_16': sha16(p), 'docs': t['docs'], 'exact': True,
                    'python': st_env[0], 'torch': st_env[1], 'files_seen': seen}
    # our models
    models = {}
    for k, nm in enumerate([main_name] + list(describe)):
        if not NAME_RE.match(nm):
            refuse('bad name %r' % nm)
        p = OUT % nm
        need(p)
        X = json.load(open(p))
        rows = X['rows']
        if len(rows) != 201 or [int(r['doc']) for r in rows] != sel or [int(r['j']) for r in rows] != list(range(201)):
            refuse('%s does not hold the 201 sel_clean documents in order' % p)
        if [int(r['tokens']) for r in rows] != [int(v) for v in c['tokens']] or [int(r['bytes']) for r in rows] != b:
            refuse('%s token counts or bytes differ from the registered ones' % p)
        if k == 0 and os.path.abspath(X['ckpt']) != os.path.abspath(CRITERION):
            refuse('the main model must be %s (14:25 item (4)); %s scored %s' % (CRITERION, p, X['ckpt']))
        if nm == 'avg_last4' and os.path.abspath(X['ckpt']) != os.path.abspath(AVG4):
            refuse('avg_last4 must be %s; %s scored %s' % (AVG4, p, X['ckpt']))
        reg = MODEL_PT.get(os.path.abspath(X['ckpt']))
        if reg and (int(X['model_pt']['size']), X['model_pt'].get('mtime_epoch')) != reg:
            refuse('%s: model.pt size and time %s, registered %s' % (p, (X['model_pt']['size'], X['model_pt'].get('mtime_epoch')), reg))
        if X.get('script_sha256_16') != me:
            refuse('%s was written by script %s, this is %s' % (p, X.get('script_sha256_16'), me))
        if st_env is not None and (X.get('env', {}).get('python'), X.get('env', {}).get('torch')) != st_env:
            refuse('%s ran under %s, the selftest under %s' % (p, (X.get('env', {}).get('python'), X.get('env', {}).get('torch')), st_env))
        models[nm] = {'role': 'main' if k == 0 else 'descriptive', 'file': os.path.basename(p), 'sha256_16': sha16(p),
                      'ckpt': X['ckpt'], 'meta_step': X.get('meta_step'), 'averaged_from': X.get('averaged_from'),
                      'model_pt_sha256_16': X['model_pt']['sha256_16'], 'script_sha256_16': X['script_sha256_16'],
                      'nll': [float(r['nll']) for r in rows], 'tokens': [int(r['tokens']) for r in rows]}
    models['s1_22889'] = {'role': 'descriptive', 'file': 'did201.json res 22889 clean', 'sha256_16': did_sha,
                          'ckpt': S1_CKPT % 22889, 'nll': [float(v) for v in c['nll_sum']], 'tokens': [int(v) for v in c['tokens']]}
    sets = {'all201': list(range(201)), 'subset': subset, 'first32': list(range(32))}
    pick = lambda a, ix: [a[j] for j in ix]
    res = {}
    for nm, v in models.items():
        res[nm] = {}
        for sn, ix in sets.items():
            o, bb, ot = pick(v['nll'], ix), pick(b, ix), pick(v['tokens'], ix)
            e = {'vs_datadecide_300m': summary(o, [float(R3[j]['dd_nll']) for j in ix], bb, ot,
                                               [int(R3[j]['dd_tokens']) for j in ix])}
            if R5 is not None:
                r5 = [float(R5[j]['dd_nll']) for j in ix]
                B = sum(bb)
                e['vs_datadecide_530m_upper_bound'] = {'ref_bpb': sum(r5) / (LN2 * B), 'ours_bpb': sum(o) / (LN2 * B),
                                                       'gap_bpb': (sum(o) - sum(r5)) / (LN2 * B),
                                                       'use': 'upper bound, descriptive only: no standard error, no test'}
            res[nm][sn] = e
    changes = {}
    for sn, ix in sets.items():
        bb = pick(b, ix)
        changes[sn] = {'%s_minus_s1_22889' % main_name: change(pick(models[main_name]['nll'], ix), pick(models['s1_22889']['nll'], ix), bb)}
        for nm in describe:
            changes[sn]['%s_minus_%s' % (nm, main_name)] = change(pick(models[nm]['nll'], ix), pick(models[main_name]['nll'], ix), bb)
    for v in models.values():
        del v['nll'], v['tokens']
    out = {'what': 'bits/byte on did201 sel_clean, paired per document with DataDecide-300M (dd201_0140)',
           'use': 'a measurement with no decision line (the near-parity line is for the 8 cloze tasks only); the upper95 '
                  'fields are gap + 1.96 se, descriptive',
           'main_model': main_name, 'main_set': main_set,
           'main_set_rule': '14:25 item (4): copies in copy201_0830.json -> the subset without them leads, the 201 are '
                            'descriptive; none -> the 201 (the subset is the same documents)',
           'n_subset': len(subset), 'subset_j': subset if main_set == 'subset' else 'all 201',
           'models': models, 'results': res, 'paired_changes_descriptive': changes, 'selftest': selftest,
           'inputs': {'did201.json': did_sha, os.path.basename(DD300): sh3, os.path.basename(DD530): sh5,
                      'copy201_0830.json': cp_sha},
           'method': {'gap': 'sum_j (nll_ours_j - nll_ref_j) / (ln 2 B)', 'se_B_fixed': 'sqrt(n) sd_j of those terms',
                      'se_ratio': 'sqrt(n) sd_j((a_j - gap b_j) / B), a_j = (nll_ours_j - nll_ref_j) / ln 2',
                      'bootstrap': '%d document draws, seed %d, numerator and denominator together, percentile 95%%, '
                                   'descriptive' % (NBOOT, SEED),
                      'bytes': 'UTF-8 bytes of the decoded first 1024 predicted tokens (dd201_0140 rows)'},
           'script_sha256_16': me, 'time': time.strftime('%F %T')}
    with open(PAIR_OUT + '.tmp', 'x') as f:
        json.dump(out, f)
    publish(PAIR_OUT + '.tmp', PAIR_OUT)
    order = [main_name] + list(describe) + ['s1_22889']
    print('main set: %s (%d documents without exact copies); main model %s; selftest %s' % (
        main_set, len(subset), main_name, selftest), flush=True)
    for sn in ('all201', 'subset', 'first32') if main_set == 'subset' else ('all201', 'first32'):
        print('== %s%s' % (sn, ' (main)' if sn == main_set or (sn == 'all201' and main_set == 'all201') else ' (descriptive)'),
              flush=True)
        for nm in order:
            s = res[nm][sn]['vs_datadecide_300m']
            print('  %-12s %-11s ours %.6f | DataDecide-300M %.6f | gap %+.6f (%+.3f%%) | se B fixed %.6f (95%% upper %+.6f) '
                  '| se ratio %.6f (95%% upper %+.6f) | bootstrap 95%% %+.6f to %+.6f | ours lower on %d of %d' % (
                      nm, models[nm]['role'], s['ours_bpb'], s['ref_bpb'], s['gap_bpb'], 100 * s['gap_rel_to_ref'],
                      s['se_B_fixed'], s['upper95_B_fixed'], s['se_ratio'], s['upper95_ratio'], s['boot95'][0],
                      s['boot95'][1], s['docs_ours_lower'], s['docs']), flush=True)
            if 'vs_datadecide_530m_upper_bound' in res[nm][sn]:
                u = res[nm][sn]['vs_datadecide_530m_upper_bound']
                print('  %-12s %-11s DataDecide-530M (upper bound, descriptive) %.6f, gap %+.6f' % (
                    '', '', u['ref_bpb'], u['gap_bpb']), flush=True)
        for k, v in changes[sn].items():
            print('  change %s: %+.6f bits/byte (se B fixed %.6f, ratio %.6f; lower on %d of %d) descriptive' % (
                k, v['delta_bpb'], v['se_B_fixed'], v['se_ratio'], v['docs_lower'], v['docs']), flush=True)
    print('wrote ' + PAIR_OUT, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description="did201's 201 clean documents: CPU fp32 per-document scoring and pairing")
    ap.add_argument('--ckpt', help='checkpoint directory (model.pt, meta.json, DONE)')
    ap.add_argument('--name', help='output name: did201_0830_<NAME>.json (not taken from meta.json)')
    ap.add_argument('--selftest', type=int, help="score runs/a800x2_s1/ckpt/step_<STEP> and compare with did201.json "
                                                 "(only 22889: its clean values and dd201_0140's ours column)")
    ap.add_argument('--docs', type=int, default=201, help='--selftest only: the first DOCS documents (32..201)')
    ap.add_argument('--pair', action='store_true', help='paired analysis against DataDecide-300M')
    ap.add_argument('--main', default='step28612', help='--pair: name of the main model\'s file (default step28612)')
    ap.add_argument('--describe', nargs='*', default=['avg_last4'], help='--pair: names of descriptive models')
    ap.add_argument('--without-selftest', action='store_true', help='--pair: run without a passing selftest (recorded)')
    a = ap.parse_args()
    modes = [a.ckpt is not None or a.name is not None, a.selftest is not None, a.pair]
    if sum(modes) != 1:
        ap.error('give exactly one of: --ckpt DIR --name NAME | --selftest 22889 | --pair')
    if a.pair:
        return pair(a.main, a.describe, a.without_selftest)
    if a.selftest is not None:
        if a.selftest != 22889:
            ap.error('--selftest supports 22889 only')
        if not 32 <= a.docs <= 201:
            ap.error('--docs must be 32..201')
        nm = 'selftest%d' % a.selftest + ('' if a.docs == 201 else '_first%d' % a.docs)
        return score(S1_CKPT % a.selftest, nm, a.docs, step=a.selftest)
    if not (a.ckpt and a.name):
        ap.error('--ckpt and --name go together')
    if a.docs != 201:
        ap.error('--docs is for --selftest only')
    if not NAME_RE.match(a.name) or a.name.startswith('selftest'):
        ap.error('--name must match %s and not start with selftest' % NAME_RE.pattern)
    return score(a.ckpt, a.name, 201)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(1)
