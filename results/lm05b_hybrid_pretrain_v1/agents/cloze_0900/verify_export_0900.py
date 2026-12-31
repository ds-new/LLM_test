#!/usr/bin/env python3
"""Check an lm05b export (export_floor_0900.py) against the native checkpoint on real sequences, loaded the way the
official lm-eval CLI loads it, before any lm-eval run uses it (12-28 08:41 item 3; v0900 after rt_check_0830 blocking 1
and important 2; v3 10:10 after rt_check_0930 important 3 and minor 10). One model per process; the GPU must be idle
(no memory in use beyond 2 GiB and no compute process on it).

Loading: lm-eval's HFLM with exactly run_cloze_0900.sh's model_args (pretrained=<export>, dtype float32,
trust_remote_code=True, use_kernels=False, use_cache=False, max_length 2048, device cuda:0, batch size 32), started
through env_0900.sh with python -I like the CLI (the environment is checked: refused otherwise). A second copy is loaded
on the CPU with the same keyword arguments (AutoModelForCausalLM). Every file of the export must have the sha256 that
the exporter recorded, and no other file may be there; the hashes are written to the JSON for the run script. Native = the checkpoint's own config with
attn_backend sdpa and gdn_backend torch, fp32, CPU.

Sequences (as check_1340_export_verify.py and verify_export_0830.py): in each of en_web (fineweb_edu), zh_web
(zh_fineweb_edu) and code, the longest single document in the first 8 val windows, its first 1023 tokens with the
separator first; the same three without the separator (as lm-eval feeds text); 256 random tokens (seed 0) after a
separator. Batch 1 each.

Measured against native, per sequence: NLL (mean next-token cross-entropy), max and mean |logit difference|, max
per-token |NLL difference|, wrapped chunk / recurrent calls and clamped elements (g < -floor) on that device, for
  (a) the CPU copy, floor on;            (b) the CPU copy, floor off (descriptive);
  (c) the HFLM model on cuda:0, floor on; (b') the HFLM model, floor off (descriptive);
  (d) on cuda:0, the code document cut to 600 tokens alone vs right-padded in a batch with the en document (lm-eval
      pads loglikelihood batches on the right and passes no attention mask);
plus HFLM's settings (tokenizer class, add_bos_token, prefix_token_id, max_length, use_kernels,
_attn_implementation, dtype, use_cache), whether lm-eval's tok_encode adds special tokens, one _encode_pair, and a
tokenizer round trip through lm-eval's tok_encode (decode the document tokens, re-encode, compare all ids but the last
16, which the 1023-token cut can change).

Pass (registered 12-31 before any run): (a) max |dlogit| <= 1e-3 and |dNLL| <= 1e-4; (c) |dNLL| <= 1e-3, max |dlogit|
<= 5e-2 and max per-token |dNLL| <= 1e-2; in every floored forward the chunk calls on that device equal 18 (the GDN
layers), no recurrent call, and more than 0 elements clamped; (d) max |dlogit| <= 1e-3; HFLM loaded
Lm05bFloorForCausalLM with the export's floor, use_kernels not true, max_length 2048, the CPU copy in the same module;
tok_encode adds no special token (probe and round trips identical to add_special_tokens=False). Exit 0 pass, 1 fail,
2 refused. JSON to --out, written once ('x').

    cd /root/autodl-tmp/lm05b_agents/cloze_0900 && nice -n 19 bash env_0900.sh 0 \
        /root/autodl-tmp/envs/lm05b_eval/bin/python -I verify_export_0900.py --ckpt <ckpt> --export <export> \
        --out <export>/verify_0900.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

CODE = '/root/autodl-tmp/lm05b'
VAL = (('en_web', '/root/autodl-tmp/data/tok/fineweb_edu'), ('zh_web', '/root/autodl-tmp/data/tok/zh_fineweb_edu'),
       ('code', '/root/autodl-tmp/data/tok/code'))
N_GDN = 18
ENV = {'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'USE_HUB_KERNELS': 'NO', 'TRITON_F32_DEFAULT': 'ieee',
       'FLA_TRIL_PRECISION': 'ieee', 'NVIDIA_TF32_OVERRIDE': '0', 'TRITON_CACHE_DIR': '/root/autodl-tmp/tmp/triton_0900',
       'HF_HOME': '/root/autodl-tmp/hf_home', 'TMPDIR': '/root/autodl-tmp/tmp', 'LC_ALL': 'C.UTF-8'}
ALLOWED_EXTRA = ('lm05b_export.json',)


def refuse(msg):
    print('refused: ' + msg, flush=True)
    sys.exit(2)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def smi(query='--query-compute-apps=gpu_uuid,pid,process_name,used_memory'):
    try:
        e = dict(os.environ)
        e.pop('CUDA_VISIBLE_DEVICES', None)
        return subprocess.run(['nvidia-smi', query, '--format=csv,noheader'], capture_output=True, text=True,
                              timeout=30, env=e, check=True).stdout
    except Exception as ex:
        return 'nvidia-smi failed: %r' % ex


def apps_on(index):
    """Compute processes on the GPU with this index (None if nvidia-smi cannot say)."""
    uu = smi('--query-gpu=index,uuid')
    apps = smi()
    if uu.startswith('nvidia-smi failed') or apps.startswith('nvidia-smi failed'):
        return None
    uuid = dict(tuple(x.strip() for x in l.split(',', 1)) for l in uu.splitlines() if ',' in l).get(index)
    if uuid is None:
        return None
    return [l for l in apps.splitlines() if l.split(',')[0].strip() == uuid]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--export', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        refuse('%s exists' % a.out)
    if not sys.flags.isolated:
        refuse('run with python -I, as the CLI')
    for k, v in ENV.items():
        if os.environ.get(k) != v:
            refuse('%s is %r, not %r: start through env_0900.sh' % (k, os.environ.get(k), v))
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if cvd not in ('0', '1'):
        refuse('CUDA_VISIBLE_DEVICES must be 0 or 1, got %r' % cvd)
    export = os.path.realpath(a.export)
    with open(os.path.join(export, 'lm05b_export.json')) as f:
        exp_info = json.load(f)
    if os.path.realpath(exp_info['source_checkpoint']) != os.path.realpath(a.ckpt):
        refuse('the export was made from %s, not %s' % (exp_info['source_checkpoint'], a.ckpt))
    present = sorted(os.listdir(export))
    extra = [fn for fn in present if fn not in exp_info['files_sha256'] and fn not in ALLOWED_EXTRA]
    missing = [fn for fn in exp_info['files_sha256'] if fn not in present]
    if extra or missing:
        refuse('export folder differs from its record: extra %s, missing %s' % (extra, missing))
    files_now = {fn: sha256_file(os.path.join(export, fn)) for fn in exp_info['files_sha256']}
    changed = [fn for fn, h in files_now.items() if h != exp_info['files_sha256'][fn]]
    if changed:
        refuse('files changed since the export: %s' % changed)

    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(3)
    apps = apps_on(cvd)
    if apps is None or apps:
        refuse('GPU %s: compute processes %r' % (cvd, apps))
    free, total = torch.cuda.mem_get_info(0)
    smi_before = smi()
    if total - free > 2 * 2 ** 30:
        refuse('GPU %s busy: %.1f GiB in use' % (cvd, (total - free) / 2 ** 30))
    sys.path.insert(0, CODE)
    import transformers
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoModelForCausalLM
    from lm05b.config import load_model_config
    from lm05b.data.loader import TokenSource
    from lm05b.model.model import LM

    with open(os.path.join(a.ckpt, 'meta.json')) as f:
        meta = json.load(f)
    cfg = load_model_config(meta['model_config'])
    cfg.attn_backend, cfg.gdn_backend = 'sdpa', 'torch'
    sep = max(cfg.sep_token_id, 0)

    t0 = time.time()
    seqs, docs = {}, {}
    for name, path in VAL:
        src = TokenSource('val', path, 4096, split='val')
        best = None
        for w in range(min(src.n_windows, 8)):
            x = np.asarray(src.window(w)).astype(np.int64)
            cut = np.flatnonzero(x == sep).tolist()
            bounds = [-1] + cut + [len(x)]
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                if best is None or (hi - lo - 1) > len(best):
                    best = x[lo + 1:hi]
            if best is not None and len(best) >= 1023:
                break
        doc = best[:1023]
        docs[name] = doc
        seqs[name] = torch.as_tensor(np.concatenate([[sep], doc])).view(1, -1)
        seqs[name + '_nosep'] = torch.as_tensor(doc).view(1, -1)
    torch.manual_seed(0)
    r = torch.randint(1, cfg.vocab_size, (1, 256))
    r[0, 0] = sep
    seqs['random256'] = r

    native = LM(cfg)
    native.load_state_dict(torch.load(os.path.join(a.ckpt, 'model.pt'), map_location='cpu', weights_only=True), strict=True)
    native = native.float().eval()

    lm = HFLM(pretrained=export, dtype='float32', trust_remote_code=True, use_kernels=False, use_cache=False,
              max_length=2048, device='cuda:0', batch_size=32)
    gm = lm.model.eval()
    mod = sys.modules[type(gm).__module__]
    cm = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True, dtype=torch.float32, use_kernels=False,
                                              use_cache=False).eval()
    tok = lm.tokenizer
    probe = 'The cat sat on the mat. 你好，世界。'
    settings = {
        'class': type(gm).__name__, 'cpu_class': type(cm).__name__,
        'same_module': sys.modules[type(cm).__module__] is mod,
        'g_floor': getattr(mod, 'FLOOR', {}).get('value'), 'export_g_floor': exp_info['g_floor'],
        'use_kernels': getattr(gm, 'use_kernels', None), 'attn_implementation': getattr(gm.config, '_attn_implementation', None),
        'dtype': str(next(gm.parameters()).dtype), 'device': str(next(gm.parameters()).device),
        'use_cache': getattr(gm.config, 'use_cache', None), 'max_length': lm.max_length,
        'add_bos_token': lm.add_bos_token, 'prefix_token_id': lm.prefix_token_id, 'tokenizer_class': type(tok).__name__,
        'probe_tok_encode': lm.tok_encode(probe), 'probe_no_special': tok(probe, add_special_tokens=False).input_ids,
        'encode_pair': [list(x) for x in lm._encode_pair('Question: what sat on the mat? Answer:', ' the cat')],
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32, 'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'env': {k: os.environ.get(k) for k in list(ENV) + ['CUDA_VISIBLE_DEVICES', 'PATH']}, 'python': sys.executable,
        'versions': {'transformers': transformers.__version__, 'lm_eval': getattr(lm_eval, '__version__', '?'),
                     'torch': torch.__version__},
    }
    fails = []
    if settings['class'] != 'Lm05bFloorForCausalLM' or settings['cpu_class'] != 'Lm05bFloorForCausalLM':
        fails.append('class %s / %s' % (settings['class'], settings['cpu_class']))
    if not settings['same_module'] or not hasattr(mod, 'CLAMPED'):
        fails.append('the CPU copy is not in the module of the HFLM model, or the module is not v2')
    if settings['g_floor'] != exp_info['g_floor']:
        fails.append('floor %r, export %r' % (settings['g_floor'], exp_info['g_floor']))
    if settings['use_kernels'] is True:
        fails.append('use_kernels is true')
    if settings['max_length'] != 2048:
        fails.append('max_length %r' % settings['max_length'])
    if settings['probe_tok_encode'] != settings['probe_no_special']:
        fails.append('lm-eval tok_encode adds special tokens')
    for k in ('class', 'g_floor', 'use_kernels', 'attn_implementation', 'dtype', 'device', 'use_cache', 'max_length',
              'add_bos_token', 'prefix_token_id', 'tokenizer_class'):
        print('%s: %r' % (k, settings[k]), flush=True)
    if fails:  # nothing below would be meaningful
        print('FAIL: ' + '; '.join(fails), flush=True)

    def per_token(logits, ids):
        return F.cross_entropy(logits[0, :-1].float(), ids[0, 1:].to(logits.device), reduction='none')

    def counts(dev):
        return (mod.CALLS.get(('chunk', dev), 0), mod.CALLS.get(('recurrent', dev), 0), int(mod.CLAMPED.get(dev, 0)))

    def run(model, ids, dev, floor_on):
        saved = mod.FLOOR['value']
        if not floor_on:
            mod.FLOOR['value'] = None
        c0 = counts(dev)
        try:
            out = model(input_ids=ids.to(dev)).logits.float().cpu()
        finally:
            mod.FLOOR['value'] = saved
        c1 = counts(dev)
        return out, tuple(y - x for x, y in zip(c0, c1))

    res = {'ckpt': os.path.abspath(a.ckpt), 'export': export, 'meta_step': meta.get('step'),
           'averaged_from': meta.get('averaged_from'), 'export_info_sha256': sha256_file(os.path.join(export, 'lm05b_export.json')),
           'safetensors_sha256': files_now['model.safetensors'], 'files_sha256': files_now,
           'modeling_sha256': files_now['modeling_lm05b_floor.py'],
           'verifier_sha16': sha256_file(os.path.abspath(__file__))[:16], 'settings': settings,
           'nvidia_smi_before': smi_before, 'seqs': {}, 'roundtrip': {}}

    with torch.no_grad():
        for name, ids in seqs.items():
            ln = native(ids).float()
            tn = per_token(ln, ids)
            row = {'tokens': ids.shape[1], 'nll_native': tn.mean().item()}
            for tag, model, dev, on in (('cpu', cm, 'cpu', True), ('cpu_nofloor', cm, 'cpu', False),
                                        ('gpu', gm, 'cuda', True), ('gpu_nofloor', gm, 'cuda', False)):
                lo, (nc, nr, ncl) = run(model, ids, dev, on)
                t = per_token(lo, ids)
                d = (lo - ln).abs()
                row.update({'nll_' + tag: t.mean().item(), 'dnll_' + tag: t.mean().item() - row['nll_native'],
                            'max_dlogit_' + tag: d.max().item(), 'mean_dlogit_' + tag: d.mean().item(),
                            'max_tok_dnll_' + tag: (t - tn).abs().max().item(),
                            'chunk_' + tag: nc, 'recurrent_' + tag: nr, 'clamped_' + tag: ncl})
                if on and not (nc == N_GDN and nr == 0 and ncl > 0):
                    fails.append('%s %s: chunk %d, recurrent %d, clamped %d' % (name, tag, nc, nr, ncl))
            if not (row['max_dlogit_cpu'] <= 1e-3 and abs(row['dnll_cpu']) <= 1e-4):
                fails.append('(a) %s' % name)
            if not (abs(row['dnll_gpu']) <= 1e-3 and row['max_dlogit_gpu'] <= 5e-2 and row['max_tok_dnll_gpu'] <= 1e-2):
                fails.append('(c) %s' % name)
            res['seqs'][name] = row
            print(name, json.dumps({k: (('%.3e' % v) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        dev = 'cuda'
        short = seqs['code'][:, :600]
        alone, _ = run(gm, short, dev, True)
        pad = torch.zeros((1, seqs['en_web'].shape[1] - 600), dtype=torch.long)
        batch = torch.cat([seqs['en_web'], torch.cat([short, pad], dim=1)], dim=0)
        both, _ = run(gm, batch, dev, True)
        dp = (both[1, :600] - alone[0]).abs().max().item()
        res['padded_batch_max_dlogit'] = dp
        print('(d) padded batch: max |dlogit| of the 600-token code document, padded vs alone = %.3e' % dp, flush=True)
        if not dp <= 1e-3:
            fails.append('(d) padded batch')
    for name, doc in docs.items():  # the 1023-token cut can split a word or a UTF-8 character at the end
        ids0 = doc.tolist()
        text = tok.decode(ids0)
        back = lm.tok_encode(text)
        back_ns = tok(text, add_special_tokens=False).input_ids
        n = len(ids0) - 16
        same = back[:n] == ids0[:n]
        res['roundtrip'][name] = {'tokens': len(ids0), 'compared': n, 'same': same, 'reencoded_tokens': len(back),
                                  'same_as_no_special': back == back_ns}
        if not (same and back == back_ns):
            fails.append('round trip %s' % name)
    res['calls_total'] = {'%s/%s' % k: v for k, v in mod.CALLS.items()}
    res['clamped_total'] = {k: int(v) for k, v in mod.CLAMPED.items()}
    res['nvidia_smi_after'] = smi()
    res['fails'] = fails
    res['pass'] = not fails
    res['seconds'] = round(time.time() - t0, 1)
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=2)
    print('PASS' if not fails else 'FAIL: ' + '; '.join(fails), '(%.0f s)' % res['seconds'], flush=True)
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
