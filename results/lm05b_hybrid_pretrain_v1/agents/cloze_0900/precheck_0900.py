#!/usr/bin/env python3
"""CPU pre-check of one model folder for the official lm-eval CLI path (rt_check_0830 important 3), 2026-12-31.

Builds lm-eval's HFLM with run_cloze_0900.sh's model_args (pretrained, dtype float32, trust_remote_code=True,
use_kernels=False, use_cache=False, max_length 2048, optional tokenizer) but device cpu, runs no task and no forward,
and records what decides how the CLI scores the model: the tokenizer class, add_bos_token, prefix_token_id,
eot_token_id, max_length, the bos/eos/pad tokens, whether lm-eval's tok_encode adds special tokens (a probe against
add_special_tokens=False), one _encode_pair, the model class, dtype, parameter count, use_kernels,
_attn_implementation and use_cache. One model per process. v3 (10:10, rt_check_0930 minor 4): started through
env_0900.sh with cpu and python -I (checked), and it names its own output the way run_cloze_0900.sh looks for it:
/root/autodl-tmp/eval/cloze_0900/records/precheck_<MODEL_DIR with / replaced by _>.json; it records the sha256 of every
file in the model folder (and the tokenizer folder), which the run script compares with the folder as it is then
(rt_check_1020 minor 6: a folder made again at the same path needs a new pre-check).

    cd /root/autodl-tmp/lm05b_agents/cloze_0900 && nice -n 19 bash env_0900.sh cpu \
        /root/autodl-tmp/envs/lm05b_eval/bin/python -I precheck_0900.py MODEL_DIR [TOKENIZER_DIR]

Exit 0 written and built; 1 written, HFLM failed to build (the traceback is in the JSON); 2 refused.
"""
import json
import os
import sys
import time
import traceback


def main():
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        sys.exit(2)
    model_dir = sys.argv[1]
    tok_dir = sys.argv[2] if len(sys.argv) == 3 else None
    out = '/root/autodl-tmp/eval/cloze_0900/records/precheck_%s.json' % model_dir.replace('/', '_')
    if os.path.exists(out):
        print('refused: %s exists' % out)
        sys.exit(2)
    if not sys.flags.isolated:
        print('refused: run with python -I')
        sys.exit(2)
    for k, v in (('HF_HUB_OFFLINE', '1'), ('HF_DATASETS_OFFLINE', '1'), ('USE_HUB_KERNELS', 'NO'),
                 ('CUDA_VISIBLE_DEVICES', ''), ('HF_HOME', '/root/autodl-tmp/hf_home'), ('LC_ALL', 'C.UTF-8')):
        if os.environ.get(k) != v:
            print('refused: %s is %r, not %r: start through env_0900.sh cpu' % (k, os.environ.get(k), v))
            sys.exit(2)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    def folder_sha(d):
        import hashlib
        out = {}
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if os.path.isfile(p) and fn != 'verify_0900.json':
                h = hashlib.sha256()
                with open(p, 'rb') as f:
                    for c in iter(lambda: f.read(1 << 24), b''):
                        h.update(c)
                out[fn] = h.hexdigest()
        return out
    rec = {'model_dir': os.path.realpath(model_dir), 'tokenizer_dir': tok_dir, 'time': time.strftime('%F %T'),
           'model_files_sha256': folder_sha(model_dir), 'tokenizer_files_sha256': folder_sha(tok_dir) if tok_dir else None,
           'script_sha16': __import__('hashlib').sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]}
    ok = False
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(3)
        import transformers
        import lm_eval
        from lm_eval.models.huggingface import HFLM
        kw = dict(pretrained=model_dir, dtype='float32', trust_remote_code=True, use_kernels=False, use_cache=False,
                  max_length=2048, device='cpu', batch_size=32)
        if tok_dir:
            kw['tokenizer'] = tok_dir
        rec['hflm_kwargs'] = {k: v for k, v in kw.items()}
        lm = HFLM(**kw)
        m, t = lm.model, lm.tokenizer
        probe = 'The cat sat on the mat. 你好，世界。'
        rec.update(
            versions={'transformers': transformers.__version__, 'lm_eval': getattr(lm_eval, '__version__', '?'),
                      'torch': torch.__version__},
            tokenizer_class=type(t).__name__, add_bos_token=lm.add_bos_token, prefix_token_id=lm.prefix_token_id,
            eot_token_id=lm.eot_token_id, max_length=lm.max_length, bos_token=t.bos_token, eos_token=t.eos_token,
            pad_token=t.pad_token, bos_token_id=t.bos_token_id, eos_token_id=t.eos_token_id,
            probe_tok_encode=lm.tok_encode(probe), probe_no_special=t(probe, add_special_tokens=False).input_ids,
            encode_pair=[list(x) for x in lm._encode_pair('Question: what sat on the mat? Answer:', ' the cat')],
            model_class=type(m).__name__, dtype=str(next(m.parameters()).dtype),
            n_params=int(sum(p.numel() for p in m.parameters())), use_kernels=getattr(m, 'use_kernels', None),
            attn_implementation=getattr(m.config, '_attn_implementation', None),
            use_cache=getattr(m.config, 'use_cache', None),
            max_position_embeddings=getattr(m.config, 'max_position_embeddings', None))
        rec['adds_special_tokens'] = rec['probe_tok_encode'] != rec['probe_no_special']
        ok = True
    except Exception:
        rec['error'] = traceback.format_exc()
    rec['ok'] = ok
    rec['seconds'] = round(time.time() - t0, 1)
    with open(out, 'x') as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    keys = ('tokenizer_class', 'add_bos_token', 'adds_special_tokens', 'prefix_token_id', 'eot_token_id', 'max_length',
            'model_class', 'dtype', 'n_params', 'use_kernels', 'attn_implementation', 'use_cache')
    print(json.dumps({k: rec.get(k) for k in keys}, ensure_ascii=False) if ok else 'FAILED: ' + rec['error'][-1500:])
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
