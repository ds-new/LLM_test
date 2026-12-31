import os, sys, json, math, time
import numpy as np
import torch
import torch.nn.functional as F
# DataDecide hf_olmo checkpoint -> native transformers Llama (11:15 decision; red-team items 3d and 4 of 10:10).
# Runs in the eval venv (/root/autodl-tmp/envs/lm05b_eval/bin/python), installs nothing and imports none of the reference
# repo's code: the weights are read with safetensors and renamed into a LlamaForCausalLM built from our own LlamaConfig.
# Checks, all on CPU: (1) the config is one this mapping covers (OLMo-1 sequential pre-norm block, RMSNorm with weight, no
# bias, SwiGLU, NeoX-style RoPE, no QK-norm, no clip_qkv, untied head); (2) every source tensor is used exactly once and the
# strict load succeeds; (3) the RoPE frequencies are theta = config rope_theta; (4) logits equal an independent forward that
# uses the ORIGINAL fused tensors (att_proj split q|k|v, ff_proj first half up, second half gate as in OLMo's SwiGLU);
# (5) causality: changing later tokens leaves earlier logits unchanged; (6) NLL / bits per byte on English val documents
# that have no exact copy in our stage-1 data, scored alone, next to our model's step-14000 score of the same text (did201
# cache), and the same with up/gate swapped as a negative control. Nothing is written unless --save DIR is given.
# Usage: check_1415_ddconv.py [SRC_DIR] [--docs N] [--save DIR] [--no-bpb]
torch.set_num_threads(3)
args = sys.argv[1:]
SRC = args[0] if args and not args[0].startswith('--') else '/root/autodl-tmp/models/refs/datadecide-fwedu-530m_step32500'
NDOC = int(args[args.index('--docs') + 1]) if '--docs' in args else 32
SAVE = args[args.index('--save') + 1] if '--save' in args else None
NO_BPB = '--no-bpb' in args   # conversion checks only (used by the tiny synthetic test)
from safetensors import safe_open
from tokenizers import Tokenizer
import transformers
from transformers import LlamaConfig, LlamaForCausalLM
print('transformers', transformers.__version__, '| torch', torch.__version__, '| source', SRC, flush=True)

cfg = json.load(open(os.path.join(SRC, 'config.json')))
need = {'model_type': 'hf_olmo', 'activation_type': 'swiglu', 'block_type': 'sequential', 'layer_norm_type': 'rms',
        'layer_norm_with_affine': True, 'bias_for_layer_norm': False, 'include_bias': False, 'attention_layer_norm': False,
        'clip_qkv': None, 'alibi': False, 'rope': True, 'weight_tying': False, 'norm_after': False, 'scale_logits': False,
        'embedding_layer_norm': False, 'block_group_size': 1}
bad = {k: cfg.get(k) for k, v in need.items() if cfg.get(k) != v}
assert not bad and cfg.get('multi_query_attention') in (None, False), 'config outside this mapping: %s' % bad
d, H, L = cfg['d_model'], cfg['n_heads'], cfg['n_layers']
KV = cfg.get('n_kv_heads') or H
hd = d // H
hidden = cfg.get('mlp_hidden_size') or cfg['mlp_ratio'] * d
ff = hidden // 2
V = cfg.get('embedding_size') or cfg['vocab_size']
eps = float(cfg['layer_norm_eps'])
theta = float(cfg['rope_theta'])
print('config: d %d heads %d kv %d head_dim %d layers %d ff %d vocab %d (embedding rows %d) eps %g rope_theta %g max_len %d' % (
    d, H, KV, hd, L, ff, cfg['vocab_size'], V, eps, theta, cfg['max_sequence_length']), flush=True)

T = {}
with safe_open(os.path.join(SRC, 'model.safetensors'), 'pt') as f:
    for k in f.keys():
        T[k] = f.get_tensor(k).float()
used = set()
def take(k):
    assert k not in used, k
    used.add(k)
    return T[k]
sd = {'model.embed_tokens.weight': take('model.transformer.wte.weight')}
for i in range(L):
    p, q = 'model.transformer.blocks.%d.' % i, 'model.layers.%d.' % i
    a = take(p + 'att_proj.weight')
    assert a.shape == (H * hd + 2 * KV * hd, d), a.shape
    sd[q + 'self_attn.q_proj.weight'], sd[q + 'self_attn.k_proj.weight'], sd[q + 'self_attn.v_proj.weight'] = \
        [t.contiguous() for t in a.split([H * hd, KV * hd, KV * hd], 0)]
    sd[q + 'self_attn.o_proj.weight'] = take(p + 'attn_out.weight')
    u = take(p + 'ff_proj.weight')
    assert u.shape == (2 * ff, d), u.shape
    sd[q + 'mlp.up_proj.weight'], sd[q + 'mlp.gate_proj.weight'] = [t.contiguous() for t in u.split([ff, ff], 0)]
    sd[q + 'mlp.down_proj.weight'] = take(p + 'ff_out.weight')
    sd[q + 'input_layernorm.weight'] = take(p + 'attn_norm.weight')
    sd[q + 'post_attention_layernorm.weight'] = take(p + 'ff_norm.weight')
sd['model.norm.weight'] = take('model.transformer.ln_f.weight')
sd['lm_head.weight'] = take('model.transformer.ff_out.weight')
assert used == set(T), 'unused source tensors: %s' % sorted(set(T) - used)
lc = LlamaConfig(vocab_size=V, hidden_size=d, intermediate_size=ff, num_hidden_layers=L, num_attention_heads=H,
                 num_key_value_heads=KV, head_dim=hd, hidden_act='silu', max_position_embeddings=cfg['max_sequence_length'],
                 rms_norm_eps=eps, rope_parameters={'rope_type': 'default', 'rope_theta': theta}, attention_bias=False,
                 mlp_bias=False, tie_word_embeddings=False, bos_token_id=None, eos_token_id=cfg['eos_token_id'],
                 pad_token_id=cfg['pad_token_id'])
lc._attn_implementation = 'sdpa'
model = LlamaForCausalLM(lc).float().eval()
res = model.load_state_dict(sd, strict=True)
print('strict load ok:', not res.missing_keys and not res.unexpected_keys, '| params %.1fM' % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
inv = model.model.rotary_emb.inv_freq.float()
ref_inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
print('rope inv_freq matches theta %g: %s (max rel diff %.1e)' % (theta, torch.allclose(inv, ref_inv, rtol=1e-6), ((inv - ref_inv).abs() / ref_inv).max().item()), flush=True)

def rms(x, w):
    x = x.float()
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))

def rope(x):   # x [B, h, T, hd]; NeoX / rotate-half convention, as OLMo's RotaryEmbedding
    t = torch.arange(x.shape[2]).float()
    fr = torch.einsum('i,j->ij', t, ref_inv)
    pos = torch.cat([fr, fr], -1)
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return x * pos.cos() + torch.cat([-x2, x1], -1) * pos.sin()

@torch.no_grad()
def olmo_ref(ids):   # independent forward from the original fused tensors
    B, n = ids.shape
    x = F.embedding(ids, T['model.transformer.wte.weight'])
    for i in range(L):
        p = 'model.transformer.blocks.%d.' % i
        h = rms(x, T[p + 'attn_norm.weight'])
        qq, kk, vv = (h @ T[p + 'att_proj.weight'].T).split([H * hd, KV * hd, KV * hd], -1)
        qq = rope(qq.view(B, n, H, hd).transpose(1, 2)); kk = rope(kk.view(B, n, KV, hd).transpose(1, 2))
        vv = vv.view(B, n, KV, hd).transpose(1, 2)
        o = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
        x = x + o.transpose(1, 2).reshape(B, n, d) @ T[p + 'attn_out.weight'].T
        h = rms(x, T[p + 'ff_norm.weight'])
        up_, gate_ = (h @ T[p + 'ff_proj.weight'].T).chunk(2, -1)   # OLMo SwiGLU: x, gate = chunk(2); silu(gate) * x
        x = x + (F.silu(gate_) * up_) @ T[p + 'ff_out.weight'].T
    return rms(x, T['model.transformer.ln_f.weight']) @ T['model.transformer.ff_out.weight'].T

g = torch.Generator().manual_seed(1415)
ids = torch.randint(0, cfg['vocab_size'], (2, 96), generator=g)
with torch.no_grad():
    lg = model(ids).logits.float()
lr_ = olmo_ref(ids)
print('logits vs independent forward on the original tensors: max |diff| %.2e (logit scale %.1f)' % ((lg - lr_).abs().max().item(), lr_.abs().max().item()), flush=True)
ids2 = ids.clone(); ids2[:, 48:] = torch.randint(0, cfg['vocab_size'], (2, 48), generator=g)
with torch.no_grad():
    lg2 = model(ids2).logits.float()
print('causality: positions < 48 unchanged when tokens 48+ change: max |diff| %.2e | positions >= 48 differ: %.2e' % (
    (lg[:, :48] - lg2[:, :48]).abs().max().item(), (lg[:, 48:] - lg2[:, 48:]).abs().max().item()), flush=True)

if NO_BPB:
    print('done (no BPB part)', flush=True); sys.exit(0)
# NLL / BPB on English val documents without an exact copy in our stage-1 data (did201 clean set), scored alone
BASE = '/root/autodl-tmp/data/tok/fineweb_edu/'
m = json.load(open(BASE + 'meta.json')); sep = int(m.get('sep_token_id', 0))
va = np.memmap(BASE + m['val'][0]['file'], dtype=np.dtype(m['dtype']), mode='r', shape=(int(m['val'][0]['n_tokens']),))
s_ = np.flatnonzero(np.asarray(va) == sep); e_ = np.append(s_[1:], len(va))
ok = (e_ - s_) >= 32; vs, ve = s_[ok], e_[ok]
st = json.load(open('/root/autodl-tmp/lm05b_agents/did201.json'))
ours_tok = Tokenizer.from_file('/root/autodl-tmp/tokenizer/tokenizer.json')
dd_tok = Tokenizer.from_file(os.path.join(SRC, 'tokenizer.json'))
EOS = int(cfg['eos_token_id'])
sel = st['sel_clean'][:NDOC]
ours = st['res']['14000']['clean']
LN2 = math.log(2)
rows = []
t0 = time.time()
for j, i in enumerate(sel):
    toks = np.asarray(va[vs[i]:min(ve[i], vs[i] + 1025)]).astype(np.int64)
    text = ours_tok.decode(toks[1:].tolist(), skip_special_tokens=False)
    nb = len(text.encode('utf-8'))
    x = [EOS] + dd_tok.encode(text, add_special_tokens=False).ids
    x = torch.tensor(x[:2048]).view(1, -1)
    with torch.no_grad():
        lgd = model(x[:, :-1]).logits.float()
    nll = F.cross_entropy(lgd[0], x[0, 1:], reduction='sum').item()
    assert ours['tokens'][j] == len(toks) - 1
    rows.append((nb, nll, x.shape[1] - 1, ours['nll_sum'][j], ours['tokens'][j]))
nb = sum(r[0] for r in rows)
print('%d clean English val documents (%d bytes; %.0fs): DataDecide-530M step32500 %.4f nats/token over %d tokens, %.4f bits/byte | ours step 14000 (did201 cache, same text) %.4f nats/token over %d tokens, %.4f bits/byte' % (
    len(rows), nb, time.time() - t0, sum(r[1] for r in rows) / sum(r[2] for r in rows), sum(r[2] for r in rows), sum(r[1] for r in rows) / (LN2 * nb),
    sum(r[3] for r in rows) / sum(r[4] for r in rows), sum(r[4] for r in rows), sum(r[3] for r in rows) / (LN2 * nb)), flush=True)
pd_ = np.array([r[1] / (LN2 * r[0]) for r in rows]); po = np.array([r[3] / (LN2 * r[0]) for r in rows])
print('per-document bits/byte: DataDecide median %.3f (5-95%% %.3f-%.3f) | ours median %.3f | correlation %.3f' % (
    np.median(pd_), np.percentile(pd_, 5), np.percentile(pd_, 95), np.median(po), np.corrcoef(pd_, po)[0, 1]), flush=True)
# negative control: up and gate swapped in every layer (what a wrong ff_proj split would give)
for blk in model.model.layers:
    up_w = blk.mlp.up_proj.weight.data.clone(); blk.mlp.up_proj.weight.data.copy_(blk.mlp.gate_proj.weight.data); blk.mlp.gate_proj.weight.data.copy_(up_w)
nn_, nt_, nb_ = 0.0, 0, 0
for j, i in enumerate(sel[:4]):
    toks = np.asarray(va[vs[i]:min(ve[i], vs[i] + 1025)]).astype(np.int64)
    text = ours_tok.decode(toks[1:].tolist(), skip_special_tokens=False)
    x = torch.tensor(([EOS] + dd_tok.encode(text, add_special_tokens=False).ids)[:2048]).view(1, -1)
    with torch.no_grad():
        nn_ += F.cross_entropy(model(x[:, :-1]).logits.float()[0], x[0, 1:], reduction='sum').item()
    nt_ += x.shape[1] - 1; nb_ += len(text.encode('utf-8'))
print('negative control (up/gate swapped), first 4 documents: %.4f nats/token, %.4f bits/byte' % (nn_ / nt_, nn_ / (LN2 * nb_)), flush=True)
for blk in model.model.layers:
    up_w = blk.mlp.up_proj.weight.data.clone(); blk.mlp.up_proj.weight.data.copy_(blk.mlp.gate_proj.weight.data); blk.mlp.gate_proj.weight.data.copy_(up_w)
if SAVE:
    os.makedirs(SAVE, exist_ok=True)
    model.save_pretrained(SAVE, safe_serialization=True)
    import shutil
    for fn in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'SOURCE.json'):
        if os.path.exists(os.path.join(SRC, fn)):
            shutil.copy2(os.path.join(SRC, fn), os.path.join(SAVE, fn))
    print('saved native Llama checkpoint to', SAVE, flush=True)
print('done', flush=True)
