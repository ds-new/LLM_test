import json, math, statistics as stt, numpy as np
from tokenizers import Tokenizer
# 2026-12-29 02:35 check: check_2230_clean32.py (our bits/byte on the 32 clean English val documents of the 14:15 reference
# comparison, did201.json sel_clean[:32], each scored alone by check_1010_did201.py on CPU in fp32; bytes are the UTF-8
# bytes of the decoded scored tokens, as check_1415_ddconv.py counts them), plus the per-document paired standard error of
# each change (red team, 22:30 check): the change between two steps is sum_j (nll_j(b) - nll_j(a)) / (ln 2 * B) over the 32
# documents, and its standard error is sqrt(32) * sd_j of those terms (documents as the units).
BASE = '/root/autodl-tmp/data/tok/fineweb_edu/'
m = json.load(open(BASE + 'meta.json')); sep = int(m.get('sep_token_id', 0))
va = np.memmap(BASE + m['val'][0]['file'], dtype=np.dtype(m['dtype']), mode='r', shape=(int(m['val'][0]['n_tokens']),))
s_ = np.flatnonzero(np.asarray(va) == sep); e_ = np.append(s_[1:], len(va))
ok = (e_ - s_) >= 32; vs, ve = s_[ok], e_[ok]
st = json.load(open('/root/autodl-tmp/lm05b_agents/did201.json'))
tok = Tokenizer.from_file('/root/autodl-tmp/tokenizer/tokenizer.json')
sel = st['sel_clean'][:32]
nb = []
for j, i in enumerate(sel):
    toks = np.asarray(va[vs[i]:min(ve[i], vs[i] + 1025)]).astype(np.int64)
    nb.append(len(tok.decode(toks[1:].tolist(), skip_special_tokens=False).encode('utf-8')))
    for s, r in st['res'].items():
        assert r['clean']['tokens'][j] == len(toks) - 1, (s, j)
B = sum(nb)
print('32 clean English val documents, %d bytes' % B)
steps = sorted(st['res'], key=int)
for s in steps:
    c = st['res'][s]['clean']
    nll = sum(c['nll_sum'][:32]); nt = sum(c['tokens'][:32])
    print('step %s: %.4f bits/byte | %.4f nats/token over %d tokens' % (s, nll / (math.log(2) * B), nll / nt, nt))
def change(a, b):
    ca, cb = st['res'][a]['clean']['nll_sum'], st['res'][b]['clean']['nll_sum']
    d = [(cb[j] - ca[j]) / (math.log(2) * B) for j in range(32)]
    return sum(d), math.sqrt(32) * stt.stdev(d)
pairs = list(zip(steps[:-1], steps[1:])) + [(a, steps[-1]) for a in steps[:-2]]
for a, b in pairs:
    dv, se = change(a, b)
    print('change %s -> %s: %+.5f +- %.5f bits/byte (%.1f SE)' % (a, b, dv, se, dv / se))
