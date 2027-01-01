#!/usr/bin/env python3
"""Check an lm05b export (export_floor_0830.py) against the native checkpoint on real sequences, before any lm-eval
run uses it (12-28 08:41 item 3: "export check by NLL on real sequences"; 12-27 14:40: re-measure at the end of the
anneal). Same sequences as check_1340_export_verify.py: in each of en_web (fineweb_edu), zh_web (zh_fineweb_edu) and
code, the longest single document in the first 8 val windows, its first 1023 tokens with the separator first, plus 256
random tokens (seed 0) after a separator; and the three real documents again without the separator (as lm-eval feeds
text). Native = the checkpoint's own config with attn_backend sdpa and gdn_backend torch, fp32, CPU.

Measured: NLL (mean next-token cross-entropy) and max/mean |logit difference| against native of
  (a) the export as lm-eval loads it (AutoModelForCausalLM, trust_remote_code=True, dtype float32), floor on, CPU;
  (b) the same model with the floor switched off (the custom module's FLOOR set to None), CPU: shows the floor matters;
  (c) the export on cuda:0, floor on: the path lm-eval runs;
  (d) on cuda:0, the code document cut to 600 tokens alone and right-padded to 1024 in a batch with the en document
      (lm-eval pads loglikelihood batches on the right and passes no attention mask): batch invariance;
plus the wrapped-call counts, and a tokenizer round trip (decode the document tokens, re-encode with the export's
tokenizer, add_special_tokens=False, compare ids except the last 16, which the 1023-token cut can change).
Pass (registered before the run): (a) max |dlogit| <= 1e-3 and |dNLL| <= 1e-4 on every sequence; (c) |dNLL| <= 1e-3 on
every sequence; (d) max |dlogit| <= 1e-3; the chunk kernel wrapper called in every floored run; the round trip exact.
Exit 0 pass, 1 fail, 2 refused. JSON to --out (written once, refused if it exists).

    cd /root/autodl-tmp/lm05b && source /root/autodl-tmp/lm05b_env.sh
    CUDA_VISIBLE_DEVICES=0 nice -n 19 /root/autodl-tmp/envs/lm05b_eval/bin/python \
        /root/autodl-tmp/lm05b_agents/verify_export_0830.py --ckpt <checkpoint dir> --export <export dir> --out <json>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

CODE = '/root/autodl-tmp/lm05b'
VAL = (('en_web', '/root/autodl-tmp/data/tok/fineweb_edu'), ('zh_web', '/root/autodl-tmp/data/tok/zh_fineweb_edu'),
       ('code', '/root/autodl-tmp/data/tok/code'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--export', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        print('refused: %s exists' % a.out)
        sys.exit(2)
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(3)
    sys.path.insert(0, CODE)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lm05b.config import load_model_config
    from lm05b.data.loader import TokenSource
    from lm05b.model.model import LM

    with open(os.path.join(a.ckpt, 'meta.json')) as f:
        meta = json.load(f)
    with open(os.path.join(a.export, 'lm05b_export.json')) as f:
        exp_info = json.load(f)
    if os.path.realpath(exp_info['source_checkpoint']) != os.path.realpath(a.ckpt):
        print('refused: the export was made from %s, not %s' % (exp_info['source_checkpoint'], a.ckpt))
        sys.exit(2)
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
    hf = AutoModelForCausalLM.from_pretrained(a.export, trust_remote_code=True, dtype=torch.float32).eval()
    cls = type(hf).__name__
    mod = sys.modules[type(hf).__module__]
    if cls != 'Lm05bFloorForCausalLM' or not hasattr(mod, 'CALLS') or mod.FLOOR['value'] != exp_info['g_floor']:
        print('refused: loaded %s (floor %r), not the floored export class' % (cls, getattr(mod, 'FLOOR', None)))
        sys.exit(2)
    tok = AutoTokenizer.from_pretrained(a.export)

    def nll(logits, ids):
        return F.cross_entropy(logits[0, :-1].float(), ids[0, 1:].to(logits.device)).item()

    res = {'ckpt': os.path.abspath(a.ckpt), 'export': os.path.abspath(a.export), 'meta_step': meta.get('step'),
           'class': cls, 'g_floor': mod.FLOOR['value'], 'seqs': {}, 'roundtrip': {}}
    fails = []
    with torch.no_grad():
        for name, ids in seqs.items():
            ln = native(ids).float()
            c0 = dict(mod.CALLS)
            l1 = hf(input_ids=ids).logits.float()
            c1 = mod.CALLS['chunk'] - c0['chunk']
            d1 = (l1 - ln).abs()
            row = {'tokens': ids.shape[1], 'nll_native': nll(ln, ids), 'nll_export': nll(l1, ids),
                   'max_dlogit_export': d1.max().item(), 'mean_dlogit_export': d1.mean().item(), 'chunk_calls': c1}
            if not name.endswith('_nosep'):
                saved = mod.FLOOR['value']
                mod.FLOOR['value'] = None
                l2 = hf(input_ids=ids).logits.float()
                mod.FLOOR['value'] = saved
                d2 = (l2 - ln).abs()
                row.update(nll_export_nofloor=nll(l2, ids), max_dlogit_nofloor=d2.max().item(),
                           mean_dlogit_nofloor=d2.mean().item())
            row['dnll_export'] = row['nll_export'] - row['nll_native']
            res['seqs'][name] = row
            if not (row['max_dlogit_export'] <= 1e-3 and abs(row['dnll_export']) <= 1e-4):
                fails.append('(a) %s' % name)
            if c1 <= 0:
                fails.append('(a) %s: chunk wrapper not called' % name)
            print(name, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        gpu = torch.cuda.is_available()
        res['gpu'] = gpu
        if gpu:
            dev = torch.device('cuda:0')
            hf = hf.to(dev)
            for name, ids in seqs.items():
                ln = native(ids).float()
                c0 = mod.CALLS['chunk']
                l3 = hf(input_ids=ids.to(dev)).logits.float().cpu()
                c3 = mod.CALLS['chunk'] - c0
                d3 = (l3 - ln).abs()
                row = res['seqs'][name]
                row.update(nll_gpu=nll(l3, ids), max_dlogit_gpu=d3.max().item(), mean_dlogit_gpu=d3.mean().item(),
                           chunk_calls_gpu=c3)
                row['dnll_gpu'] = row['nll_gpu'] - row['nll_native']
                if not abs(row['dnll_gpu']) <= 1e-3:
                    fails.append('(c) %s' % name)
                if c3 <= 0:
                    fails.append('(c) %s: chunk wrapper not called' % name)
                print(name, 'gpu', json.dumps({k: round(row[k], 6) for k in ('nll_gpu', 'dnll_gpu', 'max_dlogit_gpu')}),
                      flush=True)
            short = seqs['code'][:, :600]
            alone = hf(input_ids=short.to(dev)).logits.float()
            pad = torch.zeros((1, seqs['en_web'].shape[1] - 600), dtype=torch.long)
            batch = torch.cat([seqs['en_web'], torch.cat([short, pad], dim=1)], dim=0).to(dev)
            both = hf(input_ids=batch).logits.float()
            dp = (both[1, :600] - alone[0]).abs().max().item()
            res['padded_batch_max_dlogit'] = dp
            print('padded batch: max |dlogit| of the 600-token code document, padded vs alone = %.3e' % dp, flush=True)
            if not dp <= 1e-3:
                fails.append('(d) padded batch')
        else:
            fails.append('(c)/(d): no GPU visible')
    for name, doc in docs.items():  # the 1023-token cut can split a word or a UTF-8 character at the end, so the last
        ids0 = doc.tolist()          # 16 tokens are left out of the comparison
        back = tok.encode(tok.decode(ids0), add_special_tokens=False)
        n = len(ids0) - 16
        same = back[:n] == ids0[:n]
        res['roundtrip'][name] = {'tokens': len(ids0), 'compared': n, 'same': same, 'reencoded_tokens': len(back)}
        if not same:
            fails.append('round trip %s' % name)
    res['calls_total'] = dict(mod.CALLS)
    res['fails'] = fails
    res['pass'] = not fails
    res['seconds'] = round(time.time() - t0, 1)
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=2)
    print('PASS' if not fails else 'FAIL: ' + '; '.join(fails), '(%.0f s)' % res['seconds'], flush=True)
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
