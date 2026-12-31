import os, json, glob, importlib, importlib.util
# Reference files check (10:10, 08:41 plan): SOURCE.json against the folder size, safetensors headers (tensor count, dtypes,
# parameter count, read from the header only), tokenizer.json through the tokenizers library, config summary, and whether the
# eval venv can load each architecture without running repo code. Nothing here imports or runs the repos' own .py files.
# Run with the eval venv: /root/autodl-tmp/envs/lm05b_eval/bin/python check_1010_refs.py
R = '/root/autodl-tmp/models/refs/'
from safetensors import safe_open
from tokenizers import Tokenizer
import transformers
print('transformers', transformers.__version__)
for d in sorted(glob.glob(R + '*/')):
    name = os.path.basename(d.rstrip('/'))
    src = json.load(open(d + 'SOURCE.json'))
    files = [f for f in glob.glob(d + '**', recursive=True) if os.path.isfile(f) and '/.cache/' not in f]
    size = sum(os.path.getsize(f) for f in files)
    cfg = json.load(open(d + 'config.json'))
    n = 0; dts = {}; cnt = 0; tied_like = []
    for st in sorted(glob.glob(d + '*.safetensors')):
        with safe_open(st, 'pt') as f:
            for k in f.keys():
                sl = f.get_slice(k); shp = sl.get_shape(); dt = sl.get_dtype()
                p = 1
                for s in shp:
                    p *= s
                n += p; cnt += 1; dts[dt] = dts.get(dt, 0) + p
                if 'embed' in k or 'wte' in k or 'lm_head' in k or 'ff_out' in k:
                    tied_like.append((k, list(shp)))
    tok = Tokenizer.from_file(d + 'tokenizer.json')
    ids = tok.encode('The capital of France is Paris.').ids
    print('%s | %s@%s commit %s | SOURCE bytes %d, files now %d (%s) | tensors %d, params %.1fM %s | embedding-like %s | tokenizer vocab %d, sample ids %s' % (
        name, src['repo'], src['revision'], src['commit'][:12], src['bytes'], size, 'match' if size == src['bytes'] else 'DIFF %+d' % (size - src['bytes']),
        cnt, n / 1e6, {k: round(v / 1e6, 1) for k, v in dts.items()}, tied_like[:3], tok.get_vocab_size(), ids[:8]), flush=True)
    print('   config: model_type %s, architectures %s, auto_map %s' % (cfg.get('model_type'), cfg.get('architectures'), 'yes' if cfg.get('auto_map') else 'no'), flush=True)
# Loading paths, without running repo code: is the architecture native to this transformers, or importable from an installed package?
print('native olmo / olmo2 in this transformers:', importlib.util.find_spec('transformers.models.olmo') is not None, importlib.util.find_spec('transformers.models.olmo2') is not None)
print('hf_olmo package (ai2-olmo) installed:', importlib.util.find_spec('hf_olmo') is not None)
need = [('transformers.pytorch_utils', 'ALL_LAYERNORM_LAYERS'), ('transformers.modeling_attn_mask_utils', 'AttentionMaskConverter'),
        ('transformers.utils.deprecation', 'deprecate_kwarg'), ('transformers.processing_utils', 'Unpack'),
        ('transformers.modeling_rope_utils', 'ROPE_INIT_FUNCTIONS'), ('transformers.cache_utils', 'StaticCache'),
        ('transformers.modeling_flash_attention_utils', 'FlashAttentionKwargs'), ('transformers.modeling_utils', 'ALL_ATTENTION_FUNCTIONS')]
for mod, attr in need:
    try:
        ok = hasattr(importlib.import_module(mod), attr)
    except Exception as e:
        ok = 'import error %s' % type(e).__name__
    print('   names the open-sci remote code imports: %s.%s -> %s' % (mod, attr, ok), flush=True)
