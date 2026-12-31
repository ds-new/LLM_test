import os, sys, json, math, time, hashlib, resource, statistics as stt
# 2026-12-30 01:40 check (00:55 decision (3); 22:40 red team suggestion 1 and minor 8): bits/byte of a DataDecide final
# checkpoint on did201's 201 clean English val documents (sel_clean: the 14:15 comparison set, whose first 32 are the
# 32-document set), with the CPU fp32 path of check_1415_ddconv.py, per document, next to our step 22889 on the same text
# from did201.json's cached per-document NLL (check_1010_did201.py scored each document alone on CPU in fp32).
# - The conversion, the strict load and the conversion checks are check_1415_ddconv.py's own code up to 'if NO_BPB:',
#   executed after its sha256 is checked (30e958f3d135fe78), so the path is the 12-28 one byte for byte.
# - The documents, the bytes (UTF-8 bytes of our decoded first 1024 predicted tokens), the DataDecide tokenization ([EOS] +
#   the text's ids, at most 2048) and the NLL are check_1415_ddconv.py's BPB loop, over all 201 documents.
# - Gap = ours - DataDecide = sum_j (nll_ours_j - nll_dd_j) / (ln 2 * B); its standard error is sqrt(n) * sd_j of those
#   terms, documents as the units (as check_0235_clean32.py does for a change); a document bootstrap (2000 draws, seed
#   140) beside it, descriptive. Reported for the 201 documents and for the first 32 (which must give 12-28's DataDecide
#   value and our 0.8547 at 22889).
# - Writes dd201_0140_<checkpoint dir name>.json (summary and per-document rows); refuses to overwrite.
# Usage (CPU only): CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 nice -n 19 /root/autodl-tmp/envs/lm05b_eval/bin/python -I \
#   check_0140_dd201.py /root/autodl-tmp/models/refs/<datadecide dir>
HERE = '/root/autodl-tmp/lm05b_agents'
CONV = os.path.join(HERE, 'check_1415_ddconv.py')
STEP = '22889'
assert len(sys.argv) == 2 and not sys.argv[1].startswith('--'), 'usage: check_0140_dd201.py SRC_DIR'
SRC0 = os.path.abspath(sys.argv[1])
OUT = os.path.join(HERE, 'dd201_0140_%s.json' % os.path.basename(SRC0.rstrip('/')))
assert not os.path.exists(OUT), 'exists: ' + OUT
assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'run with CUDA_VISIBLE_DEVICES= (CPU only)'
raw = open(CONV, 'rb').read()
assert hashlib.sha256(raw).hexdigest()[:16] == '30e958f3d135fe78', 'check_1415_ddconv.py is not the 12-28 version'
src = raw.decode('utf-8')
cut = src.index('\nif NO_BPB:')
sys.argv = [CONV, SRC0, '--docs', '201']
exec(compile(src[:cut], CONV, 'exec'))   # defines torch, F, np, cfg, model, Tokenizer, ... and prints the checks
assert SRC == SRC0 and NDOC == 201 and SAVE is None and not NO_BPB
assert not torch.cuda.is_available(), 'a GPU is visible'
print('GPU visible to this process:', torch.cuda.is_available(), '| threads', torch.get_num_threads(), flush=True)

# the documents and our cached scores, as in check_1415_ddconv.py's BPB part
BASE = '/root/autodl-tmp/data/tok/fineweb_edu/'
m = json.load(open(BASE + 'meta.json')); sep = int(m.get('sep_token_id', 0))
va = np.memmap(BASE + m['val'][0]['file'], dtype=np.dtype(m['dtype']), mode='r', shape=(int(m['val'][0]['n_tokens']),))
s_ = np.flatnonzero(np.asarray(va) == sep); e_ = np.append(s_[1:], len(va))
ok = (e_ - s_) >= 32; vs, ve = s_[ok], e_[ok]
DID = os.path.join(HERE, 'did201.json')
did_sha = hashlib.sha256(open(DID, 'rb').read()).hexdigest()[:16]
st = json.load(open(DID))
assert int(st['maxlen']) == 1024, st.get('maxlen')
ours_tok = Tokenizer.from_file('/root/autodl-tmp/tokenizer/tokenizer.json')
dd_tok = Tokenizer.from_file(os.path.join(SRC, 'tokenizer.json'))
EOS = int(cfg['eos_token_id'])
sel = st['sel_clean']
ours = st['res'][STEP]['clean']
assert len(sel) == 201 and len(ours['nll_sum']) == 201 and len(ours['tokens']) == 201
LN2 = math.log(2)
rows = []
t0 = time.time()
for j, i in enumerate(sel):
    toks = np.asarray(va[vs[i]:min(ve[i], vs[i] + 1025)]).astype(np.int64)
    text = ours_tok.decode(toks[1:].tolist(), skip_special_tokens=False)
    nb = len(text.encode('utf-8'))
    ids = dd_tok.encode(text, add_special_tokens=False).ids
    x = [EOS] + ids
    cutoff = len(x) > 2048
    x = torch.tensor(x[:2048]).view(1, -1)
    with torch.no_grad():
        lgd = model(x[:, :-1]).logits.float()
    nll = F.cross_entropy(lgd[0], x[0, 1:], reduction='sum').item()
    assert ours['tokens'][j] == len(toks) - 1, (j, ours['tokens'][j], len(toks) - 1)
    rows.append({'j': j, 'doc': int(i), 'bytes': nb, 'dd_nll': nll, 'dd_tokens': int(x.shape[1] - 1), 'dd_cut': bool(cutoff),
                 'ours_nll': float(ours['nll_sum'][j]), 'ours_tokens': int(ours['tokens'][j])})
    if (j + 1) % 25 == 0 or j + 1 == len(sel):
        print('%d / %d documents, %.0fs' % (j + 1, len(sel), time.time() - t0), flush=True)

def summary(R, tag):
    n = len(R)
    B = sum(r['bytes'] for r in R)
    dd = sum(r['dd_nll'] for r in R) / (LN2 * B)
    ou = sum(r['ours_nll'] for r in R) / (LN2 * B)
    d = [(r['ours_nll'] - r['dd_nll']) / (LN2 * B) for r in R]
    gap, se = sum(d), math.sqrt(n) * stt.stdev(d)
    g = np.random.default_rng(140)
    dn = np.array([r['ours_nll'] - r['dd_nll'] for r in R]); bb = np.array([r['bytes'] for r in R], dtype=np.float64)
    boot = []
    for _ in range(2000):
        k = g.integers(0, n, n)
        boot.append(dn[k].sum() / (LN2 * bb[k].sum()))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    per = [(r['ours_nll'] - r['dd_nll']) / (LN2 * r['bytes']) for r in R]
    out = {'docs': n, 'bytes': B, 'dd_bpb': dd, 'ours_bpb': ou, 'gap_bpb': gap, 'gap_se': se, 'gap_rel_to_dd': gap / dd,
           'boot95': [float(lo), float(hi)], 'docs_ours_lower': sum(1 for p in per if p < 0),
           'dd_nats_per_token': sum(r['dd_nll'] for r in R) / sum(r['dd_tokens'] for r in R),
           'ours_nats_per_token': sum(r['ours_nll'] for r in R) / sum(r['ours_tokens'] for r in R),
           'dd_cut_docs': sum(1 for r in R if r['dd_cut'])}
    print('%s: %d documents, %d bytes | %s %.4f bits/byte | ours step %s %.4f | gap ours - ref %+.4f +- %.4f bits/byte '
          '(%.1f SE; %+.2f%% of the reference; document bootstrap 95%% %+.4f to %+.4f) | ours lower on %d of %d documents | '
          'reference tokens cut at 2048: %d' % (tag, n, B, os.path.basename(SRC), dd, STEP, ou, gap, se, gap / se if se else
          float('nan'), 100 * gap / dd, lo, hi, out['docs_ours_lower'], n, out['dd_cut_docs']), flush=True)
    return out

res = {'201': summary(rows, 'all 201'), '32': summary(rows[:32], 'first 32')}
mx = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0
print('peak RSS %.2f GiB | scoring %.0fs' % (mx, time.time() - t0), flush=True)
json.dump({'source': SRC, 'step_ours': STEP, 'did201_sha256_16': did_sha, 'conv_sha256_16': '30e958f3d135fe78',
           'script_sha256_16': hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16],
           'summary': res, 'rows': rows, 'peak_rss_gib': mx, 'seconds': time.time() - t0, 'time': time.strftime('%F %T')},
          open(OUT, 'w'))
print('wrote', OUT, flush=True)
print('done', flush=True)
