import os, sys, ast, json, shutil, tempfile, copy
# Container test for check_1600_osr_sanity.py: the independent forward (taken from the script itself with ast)
# must match open-sci-ref's own modeling code (transformers 4.49.0) on tiny random models, MHA and GQA,
# with non-trivial norms and biases; a negative control (q/k norm left out) must not match.
sys.path.insert(0, '/tmp/osr_tf449')
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_MODULES_CACHE='/tmp/hf_modules_osr_test')
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

assert transformers.__version__ == '4.49.0'
SRC = '/home/claude/sync/osr/src'
SCRIPT = '/home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/check_1600_osr_sanity.py'
tree = ast.parse(open(SCRIPT).read())
fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('indep_forward', 'padding_checks')]
assert len(fns) == 2
ns = {'torch': torch, 'F': F}
exec(compile(ast.Module(body=fns, type_ignores=[]), SCRIPT, 'exec'), ns)
indep_forward, padding_checks = ns['indep_forward'], ns['padding_checks']
VARIANTS = ('interleave', 'norm_after_rope', 'no_qknorm', 'gate_up_swap', 'theta5e5')
torch.manual_seed(0)
AUTO = {'AutoConfig': 'configuration_opensci.OpensciConfig', 'AutoModel': 'modeling_opensci.OpensciPreTrainedModel',
        'AutoModelForCausalLM': 'modeling_opensci.OpensciForCausalLM'}
ok = True
for KV in (4, 2):
    d = tempfile.mkdtemp(prefix='osr_tiny_')
    for f in ('configuration_opensci.py', 'modeling_opensci.py'):
        shutil.copy2(os.path.join(SRC, f), d)
    cfg = dict(architectures=['OpenSciForCausalLM'], attention_bias=True, attention_dropout=0.1, auto_map=AUTO,
               bos_token_id=0, eos_token_id=0, head_dim=16, hidden_act='silu', hidden_size=64, initializer_range=0.2,
               intermediate_size=96, layer_norm_eps=1e-5, max_position_embeddings=256, mlp_bias=True, model_type='opensci',
               num_attention_heads=4, num_hidden_layers=3, num_key_value_heads=KV, pretraining_tp=1, qk_layernorm=True,
               rms_norm_eps=1e-5, rope_scaling=None, rope_theta=10000, tie_word_embeddings=True, torch_dtype='float32',
               transformers_version='4.49.0', use_cache=True, vocab_size=300)
    json.dump(cfg, open(os.path.join(d, 'config.json'), 'w'))
    conf = AutoConfig.from_pretrained(d, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_config(conf, trust_remote_code=True, torch_dtype=torch.float32)
    with torch.no_grad():
        for n_, p in model.named_parameters():
            if 'norm' in n_:
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif n_.endswith('.bias'):
                p.copy_(0.1 * torch.randn_like(p))
    model.save_pretrained(d, safe_serialization=True)
    m2, info = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, local_files_only=True, torch_dtype=torch.float32,
                                                    attn_implementation='sdpa', output_loading_info=True)
    m2.eval()
    x = torch.randint(1, 300, (2, 40))
    x2 = x.clone()
    x2[:, 20:] = torch.randint(1, 300, (2, 20))
    with torch.no_grad():
        ls = m2(x).logits.float()
        ls2 = m2(x).logits.float()
        lc = m2(x2).logits.float()
        m2.config._attn_implementation = 'eager'
        le = m2(x).logits.float()
        m2.config._attn_implementation = 'sdpa'
        sd = {k: v.float() for k, v in m2.state_dict().items()}
        li = indep_forward(sd, m2.config, x)
        negs = {v: (indep_forward(sd, m2.config, x, v) - ls).abs().max().item() for v in VARIANTS}
    pads = padding_checks(m2, 300, torch.Generator().manual_seed(3))
    tied = m2.get_input_embeddings().weight.data_ptr() == m2.get_output_embeddings().weight.data_ptr()
    r = dict(KV=KV, missing=info['missing_keys'], unexpected=info['unexpected_keys'], tied=tied,
             det=(ls - ls2).abs().max().item(), causal_prefix=(ls[:, :20] - lc[:, :20]).abs().max().item(),
             causal_suffix=(ls[:, 20:] - lc[:, 20:]).abs().max().item(), sdpa_eager=(ls - le).abs().max().item(),
             indep=(li - ls).abs().max().item(), neg_controls=negs, padding=pads, logit_std=ls.std().item())
    print(r, flush=True)
    ok &= r['det'] == 0 and r['causal_prefix'] < 1e-5 and r['causal_suffix'] > 1e-2 and r['sdpa_eager'] < 1e-4 \
        and r['indep'] < 1e-4 and min(negs.values()) > 1e-2 and max(pads.values()) < 1e-4 and tied and not r['unexpected']
print('PASS' if ok else 'FAIL', flush=True)
