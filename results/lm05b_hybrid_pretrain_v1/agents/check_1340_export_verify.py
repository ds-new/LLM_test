import os, sys, time, torch, numpy as np
os.environ['HF_HUB_OFFLINE'] = '1'
torch.set_num_threads(3)
sys.path.insert(0, '/root/autodl-tmp/lm05b')
from lm05b.config import load_model_config
from lm05b.model.model import LM
from lm05b.data.loader import TokenSource
from lm05b.tools.export_hf import to_hf_model
import transformers.models.qwen3_5.modeling_qwen3_5 as mq
F = torch.nn.functional
cfg = load_model_config('/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml')
cfg.attn_backend = 'sdpa'; cfg.gdn_backend = 'torch'
step = int(sys.argv[1])
sep = max(cfg.sep_token_id, 0)
seqs = {}
for name, path in (('en_web', '/root/autodl-tmp/data/tok/fineweb_edu'), ('zh_web', '/root/autodl-tmp/data/tok/zh_fineweb_edu'), ('code', '/root/autodl-tmp/data/tok/code')):
    src = TokenSource('val', path, 4096, split='val')
    best = None
    for w in range(min(src.n_windows, 8)):
        x = np.asarray(src.window(w)).astype(np.int64)
        cut = np.flatnonzero(x == sep).tolist()
        bounds = [-1] + cut + [len(x)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if best is None or (b - a - 1) > len(best): best = x[a + 1:b]
        if best is not None and len(best) >= 1023: break
    seg = best[:1023]
    seqs[name] = torch.as_tensor(np.concatenate([[sep], seg])).view(1, -1)
torch.manual_seed(0)
r = torch.randint(1, cfg.vocab_size, (1, 256)); r[0, 0] = sep
seqs['verify_random256'] = r
print('single-document sequences (separator first, no other separator):', {k: v.shape[1] for k, v in seqs.items()}, flush=True)
m = LM(cfg)
m.load_state_dict(torch.load('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt' % step, map_location='cpu', weights_only=True), strict=True)
m = m.float().eval()
hf = to_hf_model(m, cfg, dtype=torch.float32).eval()
orig = mq.torch_chunk_gated_delta_rule
def floored(*a, **kw):
    kw['g'] = kw['g'].clamp(min=-20.0)
    return orig(*a, **kw)
for name, ids in seqs.items():
    t = time.time()
    with torch.no_grad():
        ours = m(ids)
        mq.torch_chunk_gated_delta_rule = orig
        h1 = hf(input_ids=ids).logits.float()
        mq.torch_chunk_gated_delta_rule = floored
        h2 = hf(input_ids=ids).logits.float()
        mq.torch_chunk_gated_delta_rule = orig
    nll = lambda L: F.cross_entropy(L[0, :-1], ids[0, 1:]).item()
    d1, d2 = (h1 - ours).abs(), (h2 - ours).abs()
    print(step, name, 'NLL ours %.4f | HF as exported %.4f | HF + floor %.4f | max|dlogit| HF-ours %.3e (mean %.3e) | HF+floor-ours %.3e (mean %.3e) | %.0fs' % (nll(ours), nll(h1), nll(h2), d1.max().item(), d1.mean().item(), d2.max().item(), d2.mean().item(), time.time() - t), flush=True)
