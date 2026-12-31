import os, sys, json, math, time, hashlib, gc, struct
# CPU sanity check of the open-sci-ref 0.4B reference checkpoints, run with their own modeling code
# (user consent 2026-12-28 16:01; code read by the red team first, redteam/rt_osr_code_1600.md: no blocker when run
# under transformers 4.49.0; its section-6 checks A1-A4, B5-B7, C8, D9, D10 are built in here).
# Loads local files only (safetensors only), offline, CPU only. Checks the reviewed code by sha256 before loading and
# the files actually imported after loading; then loading integrity (parameter count, tying against the file header,
# qk-norm weights and biases present), determinism (dropout off), causality (sdpa and eager), eager vs sdpa, padding
# (right without mask as lm-eval feeds cloze tasks, right and left with mask, all-ones mask vs none, use_cache off),
# an independent pure-torch forward, convention negative controls (interleaved RoPE, q/k norm after RoPE, no q/k
# norm, gate/up swapped, theta 5e5 must all be clearly worse), and bits/byte on the 32 clean English val documents
# used for DataDecide at 14:15 (did201 sel_clean), against our own checkpoints on the same text.
# Usage: check_1600_osr_sanity.py DIR [DIR ...] [--docs N] [--tf PKGDIR] [--out JSON]
#   --tf PKGDIR puts a separate package folder (transformers==4.49.0, the version the code was written for)
#   in front of the eval venv's own packages; nothing is installed into any venv. Run one folder per process.
args = sys.argv[1:]


def opt(name, default=None):
    if name in args:
        i = args.index(name)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


NDOC = int(opt('--docs', '32'))
TF = opt('--tf')
OUT = opt('--out', '/root/autodl-tmp/lm05b_agents/osr_sanity_1600.json')
DIRS = list(args)
assert DIRS, 'give at least one model folder'
os.environ['CUDA_VISIBLE_DEVICES'] = ''   # CPU only: the GPUs belong to training
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_XET='1', HF_HUB_DISABLE_TELEMETRY='1',
                  HF_MODULES_CACHE='/root/autodl-tmp/lm05b_agents/hf_modules_osr', TOKENIZERS_PARALLELISM='false')
if TF:
    sys.path.insert(0, TF)
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
from safetensors import safe_open

torch.set_num_threads(3)
print('transformers %s from %s | torch %s | cuda visible %s' % (
    transformers.__version__, os.path.dirname(transformers.__file__), torch.__version__, torch.cuda.is_available()), flush=True)
if TF:
    assert transformers.__version__ == '4.49.0', transformers.__version__

PIN = {'configuration_opensci.py': '194d816263ec0279f5804f41041ecd29a645c330b5893636d38dc7cb94747885',
       'modeling_opensci.py': 'b109e576f07ee0655346184509d06c230e16c9ac2b7dff88ed71d07ae99c239f'}
CFG16 = {'osr001-0.4b-dclm_iter6000': '39a46a9af7055110', 'osr001-0.4b-dclm_iter8000': 'bbff5503d3d123e9',
         'osr001-0.4b-nemotron-hq_iter6000': 'a782f3d3af8be675', 'osr001-0.4b-nemotron-hq_iter8000': '43b180895dd9f930'}
N_PARAMS = 403639040   # tied unique parameters of the 0.4B config (455,150,336 if lm_head were separate)
VARIANTS = ('interleave', 'norm_after_rope', 'no_qknorm', 'gate_up_swap', 'theta5e5')
LN2 = math.log(2)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def indep_forward(sd, cfg, ids, variant=None):
    # independent forward from the state dict: Llama-style blocks with biases, RMSNorm q/k norm over head_dim
    # before rotate-half RoPE, causal softmax attention, SiLU-gated MLP, tied output embedding.
    # variant switches one convention for the negative controls.
    d, H, KV, hd, L = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.num_hidden_layers
    eps, ab, mb = cfg.rms_norm_eps, cfg.attention_bias, cfg.mlp_bias
    theta = 500000.0 if variant == 'theta5e5' else float(cfg.rope_theta)
    qkn = cfg.qk_layernorm and variant != 'no_qknorm'

    def rms(x, w):
        return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))

    def lin(x, p, bias):
        y = x @ sd[p + '.weight'].T
        return y + sd[p + '.bias'] if bias else y

    B, n = ids.shape
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    fr = torch.outer(torch.arange(n).float(), inv)
    if variant == 'interleave':   # GPT-J style: rotate pairs (2i, 2i+1)
        cos, sin = fr.cos().repeat_interleave(2, -1), fr.sin().repeat_interleave(2, -1)

        def rope(t):
            return t * cos + torch.stack([-t[..., 1::2], t[..., 0::2]], -1).flatten(-2) * sin
    else:
        emb = torch.cat([fr, fr], -1)
        cos, sin = emb.cos(), emb.sin()

        def rope(t):
            return t * cos + torch.cat([-t[..., hd // 2:], t[..., :hd // 2]], -1) * sin

    mask = torch.full((n, n), float('-inf')).triu(1)
    x = sd['model.embed_tokens.weight'][ids]
    for i in range(L):
        p = 'model.layers.%d.' % i
        h = rms(x, sd[p + 'input_layernorm.weight'])
        q = lin(h, p + 'self_attn.q_proj', ab).view(B, n, H, hd).transpose(1, 2)
        k = lin(h, p + 'self_attn.k_proj', ab).view(B, n, KV, hd).transpose(1, 2)
        v = lin(h, p + 'self_attn.v_proj', ab).view(B, n, KV, hd).transpose(1, 2)
        if qkn and variant != 'norm_after_rope':
            q = rms(q, sd[p + 'self_attn.q_layernorm.weight'])
            k = rms(k, sd[p + 'self_attn.k_layernorm.weight'])
        q, k = rope(q), rope(k)
        if qkn and variant == 'norm_after_rope':
            q = rms(q, sd[p + 'self_attn.q_layernorm.weight'])
            k = rms(k, sd[p + 'self_attn.k_layernorm.weight'])
        if KV != H:
            k, v = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
        a = torch.softmax(q @ k.transpose(-1, -2) * hd ** -0.5 + mask, -1) @ v
        x = x + lin(a.transpose(1, 2).reshape(B, n, H * hd), p + 'self_attn.o_proj', ab)
        h = rms(x, sd[p + 'post_attention_layernorm.weight'])
        g_, u_ = lin(h, p + 'mlp.gate_proj', mb), lin(h, p + 'mlp.up_proj', mb)
        if variant == 'gate_up_swap':
            g_, u_ = u_, g_
        x = x + lin(F.silu(g_) * u_, p + 'mlp.down_proj', mb)
    x = rms(x, sd['model.norm.weight'])
    return x @ sd['model.embed_tokens.weight'].T


def padding_checks(model, V, g):
    # what lm-eval does for cloze tasks (right padding, no mask), plus right and left padding with a mask,
    # an all-ones mask against none, and use_cache off; real positions must match the single-sequence forward
    lens = (96, 60, 33)
    seqs = [torch.randint(1, V, (n,), generator=g) for n in lens]
    T, B = max(lens), len(lens)
    xr = torch.zeros(B, T, dtype=torch.long)
    mr = torch.zeros(B, T, dtype=torch.long)
    xl = torch.zeros(B, T, dtype=torch.long)
    ml = torch.zeros(B, T, dtype=torch.long)
    for b, s in enumerate(seqs):
        n = len(s)
        xr[b, :n], mr[b, :n] = s, 1
        xl[b, T - n:], ml[b, T - n:] = s, 1
    with torch.no_grad():
        single = [model(s.view(1, -1)).logits.float()[0] for s in seqs]
        r_nomask = model(xr).logits.float()
        r_mask = model(xr, attention_mask=mr).logits.float()
        l_mask = model(xl, attention_mask=ml).logits.float()
        x0 = xr[:1]
        ones = model(x0, attention_mask=torch.ones(1, T, dtype=torch.long)).logits.float()
        none_ = model(x0).logits.float()
        nocache = model(x0, use_cache=False).logits.float()
    return {'right_nomask': max((r_nomask[b, :n] - single[b]).abs().max().item() for b, n in enumerate(lens)),
            'right_mask': max((r_mask[b, :n] - single[b]).abs().max().item() for b, n in enumerate(lens)),
            'left_mask': max((l_mask[b, T - n:] - single[b]).abs().max().item() for b, n in enumerate(lens)),
            'ones_vs_none': (ones - none_).abs().max().item(),
            'use_cache_false': (nocache - none_).abs().max().item()}


if __name__ == '__main__':
    # the same 32 clean English val documents (no exact copy in our stage-1 data) as check_1415_ddconv.py, scored alone
    BASE = '/root/autodl-tmp/data/tok/fineweb_edu/'
    m = json.load(open(BASE + 'meta.json'))
    sep = int(m.get('sep_token_id', 0))
    va = np.memmap(BASE + m['val'][0]['file'], dtype=np.dtype(m['dtype']), mode='r', shape=(int(m['val'][0]['n_tokens']),))
    s_ = np.flatnonzero(np.asarray(va) == sep)
    e_ = np.append(s_[1:], len(va))
    ok = (e_ - s_) >= 32
    vs, ve = s_[ok], e_[ok]
    st = json.load(open('/root/autodl-tmp/lm05b_agents/did201.json'))
    ours_tok = Tokenizer.from_file('/root/autodl-tmp/tokenizer/tokenizer.json')
    sel = st['sel_clean'][:NDOC]
    texts, toks_l = [], []
    for i in sel:
        toks = np.asarray(va[vs[i]:min(ve[i], vs[i] + 1025)]).astype(np.int64)
        toks_l.append(toks[1:].tolist())
        texts.append(ours_tok.decode(toks_l[-1], skip_special_tokens=False))
    ntok_ours = [len(t) for t in toks_l]
    nbytes = [len(t.encode('utf-8')) for t in texts]
    NB = sum(nbytes)
    roundtrip_mismatch = sum(int(ours_tok.encode(t, add_special_tokens=False).ids != tk) for t, tk in zip(texts, toks_l))
    n_replacement = sum(t.count('\ufffd') for t in texts)
    ours = {}
    for k in sorted((k for k in st['res'] if k.isdigit()), key=int):
        c = st['res'][k].get('clean')
        if c and len(c['nll_sum']) >= len(sel):
            assert list(c['tokens'][:len(sel)]) == ntok_ours, 'did201 cache does not match these documents at step ' + k
            ours[k] = {'bits_per_byte': sum(c['nll_sum'][:len(sel)]) / (LN2 * NB),
                       'nats_per_token': sum(c['nll_sum'][:len(sel)]) / sum(c['tokens'][:len(sel)])}
    print('%d documents, %d bytes; our tokenizer round trip differs on %d, %d replacement characters; ours (did201 cache, same text): %s' % (
        len(sel), NB, roundtrip_mismatch, n_replacement,
        ', '.join('step %s %.4f bits/byte' % (k, v['bits_per_byte']) for k, v in ours.items())), flush=True)

    results = {'transformers': transformers.__version__, 'torch': torch.__version__, 'docs': len(sel), 'bytes': NB,
               'roundtrip_mismatch': roundtrip_mismatch, 'replacement_chars': n_replacement, 'ours': ours, 'refs': {}}
    for D in DIRS:
        name = os.path.basename(os.path.normpath(D))
        t0 = time.time()
        r = {}
        pys = sorted(f for f in os.listdir(D) if f.endswith('.py'))
        assert pys == sorted(PIN), (name, pys)
        for f in pys:
            assert sha256(os.path.join(D, f)) == PIN[f], (name, f, 'hash differs from the reviewed code')
        assert name in CFG16 and sha256(os.path.join(D, 'config.json'))[:16] == CFG16[name], (name, 'config.json hash')
        tc = json.load(open(os.path.join(D, 'tokenizer_config.json')))
        assert 'auto_map' not in tc, (name, 'tokenizer_config.json has auto_map')
        r['tokenizer_files_sha16'] = {f: sha256(os.path.join(D, f))[:16] for f in
                                      ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json')
                                      if os.path.exists(os.path.join(D, f))}
        model, info = AutoModelForCausalLM.from_pretrained(D, trust_remote_code=True, local_files_only=True,
                                                           use_safetensors=True, torch_dtype=torch.float32,
                                                           attn_implementation='sdpa', output_loading_info=True)
        model.eval()
        imported = {'modeling_opensci.py': sys.modules[type(model).__module__].__file__,
                    'configuration_opensci.py': sys.modules[type(model.config).__module__].__file__}
        for f, p in imported.items():
            assert sha256(p) == PIN[f], (name, f, 'imported file differs from the reviewed code', p)
        r['loading_info'] = {k: sorted(map(str, v)) for k, v in info.items()}
        assert not info.get('unexpected_keys') and not info.get('mismatched_keys'), r['loading_info']
        assert set(info.get('missing_keys', [])) <= {'lm_head.weight'}, r['loading_info']
        cfg = model.config
        emb_w, head_w = model.get_input_embeddings().weight, model.get_output_embeddings().weight
        r['tied'] = bool(emb_w.data_ptr() == head_w.data_ptr())
        assert r['tied'], (name, 'output embedding is not tied')
        with safe_open(os.path.join(D, 'model.safetensors'), framework='pt') as sf:
            keys = set(sf.keys())
            r['file_has_lm_head'] = 'lm_head.weight' in keys
            if r['file_has_lm_head']:
                assert torch.equal(sf.get_tensor('lm_head.weight').float(), sf.get_tensor('model.embed_tokens.weight').float()), \
                    (name, 'lm_head.weight in the file differs from the embedding')
        r['n_params'] = sum(p.numel() for p in model.parameters())
        assert r['n_params'] == N_PARAMS, (name, r['n_params'])
        r['qk_norm_tensors_all_one'] = sum(int(torch.all(p == 1).item()) for n_, p in model.named_parameters() if '_layernorm.' in n_ and 'self_attn' in n_)
        r['bias_tensors_all_zero'] = sum(int(torch.all(p == 0).item()) for n_, p in model.named_parameters() if n_.endswith('.bias'))
        r['training_flag'] = model.training
        ref_tok = Tokenizer.from_file(os.path.join(D, 'tokenizer.json'))
        V = min(ref_tok.get_vocab_size(), cfg.vocab_size)
        g = torch.Generator().manual_seed(1600)
        x = torch.randint(1, V, (1, 96), generator=g)
        x2 = x.clone()
        x2[0, 48:] = torch.randint(1, V, (48,), generator=g)
        with torch.no_grad():
            l1 = model(x).logits.float()
            l2 = model(x).logits.float()
            l3 = model(x2).logits.float()
            cfg._attn_implementation = 'eager'
            le = model(x).logits.float()
            le3 = model(x2).logits.float()
            cfg._attn_implementation = 'sdpa'
            sd = {k: v.float() for k, v in model.state_dict().items()}
            li = indep_forward(sd, cfg, x)
        r['determinism_maxabs'] = (l1 - l2).abs().max().item()
        r['causality_prefix_maxabs'] = (l1[0, :48] - l3[0, :48]).abs().max().item()
        r['causality_suffix_maxabs'] = (l1[0, 48:] - l3[0, 48:]).abs().max().item()
        r['causality_prefix_maxabs_eager'] = (le[0, :48] - le3[0, :48]).abs().max().item()
        r['eager_vs_sdpa_maxabs'] = (le - l1).abs().max().item()
        r['indep_vs_model_maxabs'] = (li - l1).abs().max().item()
        r['logit_std'] = l1.std().item()
        r['padding'] = padding_checks(model, V, g)
        EOS = int(cfg.eos_token_id)
        nll_doc, ntok_doc, trunc = [], [], 0
        for j, text in enumerate(texts):
            ids = [EOS] + ref_tok.encode(text, add_special_tokens=False).ids
            if len(ids) > 2048:
                trunc += 1
                ids = ids[:2048]
            xx = torch.tensor(ids).view(1, -1)
            with torch.no_grad():
                lg = model(xx[:, :-1]).logits.float()
                if j == 0:
                    lgi = indep_forward(sd, cfg, xx[:, :-1])
                    r['indep_doc0_nll_diff_per_token'] = (F.cross_entropy(lgi[0], xx[0, 1:]) - F.cross_entropy(lg[0], xx[0, 1:])).item()
                    r['indep_doc0_maxabs'] = (lgi - lg).abs().max().item()
            nll_doc.append(F.cross_entropy(lg[0], xx[0, 1:], reduction='sum').item())
            ntok_doc.append(xx.shape[1] - 1)
        r['truncated_docs'] = trunc
        assert trunc == 0, (name, trunc, 'documents truncated')
        r['nats_per_token'] = sum(nll_doc) / sum(ntok_doc)
        r['tokens'] = sum(ntok_doc)
        r['bits_per_byte'] = sum(nll_doc) / (LN2 * NB)
        r['per_doc_bits_per_byte'] = [a / (LN2 * b) for a, b in zip(nll_doc, nbytes)]
        # convention negative controls on the first two documents: the published conventions must be clearly best
        conv = {}
        for variant in (None,) + VARIANTS:
            nll, nt = 0.0, 0
            for text in texts[:2]:
                xx = torch.tensor([EOS] + ref_tok.encode(text, add_special_tokens=False).ids).view(1, -1)
                with torch.no_grad():
                    nll += F.cross_entropy(indep_forward(sd, cfg, xx[:, :-1], variant)[0], xx[0, 1:], reduction='sum').item()
                nt += xx.shape[1] - 1
            conv[variant or 'published'] = nll / nt
        r['convention_nats_per_token'] = conv
        r['convention_margin'] = min(v for k, v in conv.items() if k != 'published') - conv['published']
        r['seconds'] = round(time.time() - t0, 1)
        results['refs'][name] = r
        pd_ = r['padding']
        print(('%s: params %d, tied %s (lm_head in file %s), qk-norm all-one %d, zero biases %d, loading %s | determinism %.2e, '
               'causality prefix %.2e / eager %.2e (suffix %.2f), eager-sdpa %.2e, independent %.2e (doc 0 %.2e, nll/token %+.2e) | '
               'padding right-nomask %.2e right-mask %.2e left-mask %.2e ones-none %.2e nocache %.2e | conventions %s, margin %.3f | '
               '%d docs %d tokens: %.4f nats/token, %.4f bits/byte | %.0fs') % (
            name, r['n_params'], r['tied'], r['file_has_lm_head'], r['qk_norm_tensors_all_one'], r['bias_tensors_all_zero'],
            r['loading_info'], r['determinism_maxabs'], r['causality_prefix_maxabs'], r['causality_prefix_maxabs_eager'],
            r['causality_suffix_maxabs'], r['eager_vs_sdpa_maxabs'], r['indep_vs_model_maxabs'], r['indep_doc0_maxabs'],
            r['indep_doc0_nll_diff_per_token'], pd_['right_nomask'], pd_['right_mask'], pd_['left_mask'], pd_['ones_vs_none'],
            pd_['use_cache_false'], ' '.join('%s %.3f' % kv for kv in conv.items()), r['convention_margin'], len(texts),
            r['tokens'], r['nats_per_token'], r['bits_per_byte'], r['seconds']), flush=True)
        del model, sd, l1, l2, l3, le, le3, li
        gc.collect()
    json.dump(results, open(OUT, 'w'), indent=1)
    print('wrote', OUT, flush=True)
    print('done', flush=True)
