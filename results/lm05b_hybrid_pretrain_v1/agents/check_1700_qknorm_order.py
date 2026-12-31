import os, sys, ast, json, math, types
# Follow-up to check_1600_osr_sanity.py: the "q/k norm after RoPE" negative control nearly tied the published order
# on two documents (+0.001 and +0.004 nats/token), although the q/k norm weights are not symmetric across rotary pairs
# (mean pair asymmetry 9-12%). Paired test on all 32 clean documents, both orders through the same independent forward
# (indep_forward taken from check_1600_osr_sanity.py with ast), weights read straight from model.safetensors.
# No repository code is imported or run. CPU only, 3 threads.
# Usage: check_1700_qknorm_order.py DIR [DIR ...] [--docs N]
os.environ['CUDA_VISIBLE_DEVICES'] = ''
args = sys.argv[1:]
NDOC = 32
if '--docs' in args:
    i = args.index('--docs')
    NDOC = int(args[i + 1])
    del args[i:i + 2]
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

torch.set_num_threads(3)
HERE = '/root/autodl-tmp/lm05b_agents/'
tree = ast.parse(open(HERE + 'check_1600_osr_sanity.py').read())
fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'indep_forward'][0]
ns = {'torch': torch, 'F': F}
exec(compile(ast.Module(body=[fn], type_ignores=[]), 'check_1600_osr_sanity.py', 'exec'), ns)
indep_forward = ns['indep_forward']

BASE = '/root/autodl-tmp/data/tok/fineweb_edu/'
m = json.load(open(BASE + 'meta.json'))
sep = int(m.get('sep_token_id', 0))
va = np.memmap(BASE + m['val'][0]['file'], dtype=np.dtype(m['dtype']), mode='r', shape=(int(m['val'][0]['n_tokens']),))
s_ = np.flatnonzero(np.asarray(va) == sep)
e_ = np.append(s_[1:], len(va))
ok = (e_ - s_) >= 32
vs, ve = s_[ok], e_[ok]
st = json.load(open(HERE + 'did201.json'))
ours_tok = Tokenizer.from_file('/root/autodl-tmp/tokenizer/tokenizer.json')
texts = []
for i in st['sel_clean'][:NDOC]:
    toks = np.asarray(va[vs[i]:min(ve[i], vs[i] + 1025)]).astype(np.int64)
    texts.append(ours_tok.decode(toks[1:].tolist(), skip_special_tokens=False))
for D in args:
    cj = json.load(open(os.path.join(D, 'config.json')))
    cfg = types.SimpleNamespace(**cj)
    with safe_open(os.path.join(D, 'model.safetensors'), framework='pt') as f:
        sd = {k: f.get_tensor(k).float() for k in f.keys()}
    tok = Tokenizer.from_file(os.path.join(D, 'tokenizer.json'))
    d_pub, d_aft, nt = [], [], []
    for text in texts:
        x = torch.tensor([int(cfg.eos_token_id)] + tok.encode(text, add_special_tokens=False).ids).view(1, -1)
        with torch.no_grad():
            a = F.cross_entropy(indep_forward(sd, cfg, x[:, :-1])[0], x[0, 1:], reduction='sum').item()
            b = F.cross_entropy(indep_forward(sd, cfg, x[:, :-1], 'norm_after_rope')[0], x[0, 1:], reduction='sum').item()
        d_pub.append(a)
        d_aft.append(b)
        nt.append(x.shape[1] - 1)
    diff = np.array([(b - a) / n for a, b, n in zip(d_pub, d_aft, nt)])
    se = diff.std(ddof=1) / math.sqrt(len(diff))
    print('%s: %d docs %d tokens | published %.4f nats/token, q/k norm after RoPE %.4f | per-document difference (after - published) '
          'mean %+.4f, SE %.4f, t %.1f, after-RoPE worse on %d of %d documents' % (
              os.path.basename(os.path.normpath(D)), len(diff), sum(nt), sum(d_pub) / sum(nt), sum(d_aft) / sum(nt),
              diff.mean(), se, diff.mean() / se, int((diff > 0).sum()), len(diff)), flush=True)
print('done', flush=True)
