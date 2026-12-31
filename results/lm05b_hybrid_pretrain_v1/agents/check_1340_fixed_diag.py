import sys, time, torch, numpy as np
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
seqs = {}
for name, path in (('en_web', '/root/autodl-tmp/data/tok/fineweb_edu'), ('zh_web', '/root/autodl-tmp/data/tok/zh_fineweb_edu'), ('code', '/root/autodl-tmp/data/tok/code')):
    src = TokenSource('val', path, 4096, split='val')
    seqs[name] = torch.as_tensor(np.asarray(src.window(0))[:1024].astype(np.int64)).view(1, -1)
print('fixed sequences: first 1024 tokens of val window 0 per domain; same three for every checkpoint; CPU fp32, sdpa + torch GDN, cap 620 / floor -20 forward', flush=True)
for step in [int(s) for s in sys.argv[1:]]:
    t0 = time.time()
    m = LM(cfg)
    sd = torch.load('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt' % step, map_location='cpu', weights_only=True)
    m.load_state_dict(sd, strict=True); del sd
    m = m.float().eval()
    for name, ids in seqs.items():
        t = time.time()
        with torch.no_grad():
            m.set_diagnostics(True)
            logits = m.forward(ids)
            lse = torch.logsumexp(logits, -1)
            d = m.collect_diagnostics()
            m.set_diagnostics(False)
        nll = torch.nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:]).item()
        g = lambda suf: {k.split('/')[1]: round(v, 3 if suf != 'max_logit' else 1) for k, v in sorted(d.items()) if k.endswith(suf)}
        print(step, name, 'nll %.4f | logz %.2f | logit max %.1f min %.1f | attn max_logit %s | sink %s | L00 decay %s | %.0fs' % (nll, lse.mean().item(), logits.max().item(), logits.min().item(), g('max_logit'), g('sink_share'), g('decay_mean').get('L00_G'), time.time() - t), flush=True)
    del m
    print(step, 'done in %.0fs' % (time.time() - t0), flush=True)
