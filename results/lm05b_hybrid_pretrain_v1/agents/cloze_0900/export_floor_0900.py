#!/usr/bin/env python3
"""Export an lm05b checkpoint to a Hugging Face folder that carries the training forward's GDN floor
(12-28 08:41 user decision item 3: "export with the -20 floor (patched HF modeling code; export check by NLL on real
sequences)"), for the official lm-eval CLI (2026-12-31 08:23 user instruction: continue the GPU experiments).
v0900 (2026-12-31 09:20, after rt_check_0830; 10:10 after rt_check_0930): pins modeling_lm05b_floor.py v3, needs
5.5 GiB free (so that 3 GiB stay after the 2.1 GB export, the run script's floor), removes its own .tmp folder if it
fails.

The weights go through the deployed tree's own converter, lm05b.tools.export_hf.to_hf_model (A_log capped at
log(gdn_a_max) as in the training forward), in fp32. config.json stays Qwen3.5 text (model_type qwen3_5_text) and gets
auto_map -> modeling_lm05b_floor.Lm05bFloorForCausalLM, architectures [Lm05bFloorForCausalLM] and lm05b_g_floor; the
custom code (copied next to the weights) floors g before every GDN kernel call. So the folder must be loaded with
trust_remote_code=True; verify_export_0900.py checks that and compares against the native model on real sequences.

    cd /root/autodl-tmp/lm05b && source /root/autodl-tmp/lm05b_env.sh
    CUDA_VISIBLE_DEVICES= nice -n 19 /root/autodl-tmp/envs/lm05b_eval/bin/python \
        /root/autodl-tmp/lm05b_agents/cloze_0900/export_floor_0900.py --ckpt <checkpoint dir> --out /root/autodl-tmp/exports/<name>

CPU only (3 threads). Refuses (exit 2) if --out or --out.tmp exists, --out is not under /root/autodl-tmp/exports/, an
input is missing, a pinned code hash differs, or less than 5.5 GiB is free on the data disk.
Writes into --out.tmp and renames it to --out at the end, so a finished folder is complete. Files: config.json,
generation_config.json, model.safetensors (fp32), modeling_lm05b_floor.py, the tokenizer files, lm05b_export.json
(source checkpoint, its step and tokens_seen, sha256 of model.pt and of every file written, the floor, code hashes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

CODE = '/root/autodl-tmp/lm05b'
TOKENIZER = '/root/autodl-tmp/tokenizer'
PINNED = {  # deployed v3.1 tree (2026-12-30 hashes); the converter, the config and the GDN forward the floor mirrors
    'lm05b/tools/export_hf.py': '7780f78efe238a84',
    'lm05b/train_utils.py': '1a56e394a9050780',
    'lm05b/config.py': '915b43eef8b31e5a',
    'lm05b/model/gdn.py': 'd135de36e2a4db15',
    'lm05b/model/model.py': '074023a79c10a794',
}
MODELING = 'modeling_lm05b_floor.py'
MODELING_SHA16 = '0ce60d643df5da08'
EXPORTS = '/root/autodl-tmp/exports/'


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def refuse(msg: str):
    print('refused: ' + msg, flush=True)
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='checkpoint directory with model.pt, meta.json and DONE')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ckpt, out = os.path.abspath(a.ckpt), os.path.abspath(a.out)
    tmp = out + '.tmp'
    for p in (out, tmp):
        if os.path.exists(p):
            refuse('%s exists' % p)
    for f in ('model.pt', 'meta.json', 'DONE'):
        if not os.path.exists(os.path.join(ckpt, f)):
            refuse('missing %s in %s' % (f, ckpt))
    for rel, h in PINNED.items():
        if sha256_file(os.path.join(CODE, rel))[:16] != h:
            refuse('%s hash differs from %s' % (rel, h))
    here = os.path.dirname(os.path.abspath(__file__))
    mod_src = os.path.join(here, MODELING)
    if not os.path.exists(mod_src) or sha256_file(mod_src)[:16] != MODELING_SHA16:
        refuse('%s missing or its hash differs from %s' % (mod_src, MODELING_SHA16))
    if os.environ.get('CUDA_VISIBLE_DEVICES', None) != '':
        refuse('run with CUDA_VISIBLE_DEVICES= (CPU only)')
    if not out.startswith(EXPORTS) or '/' in out[len(EXPORTS):]:
        refuse('--out must be a folder directly under %s' % EXPORTS)
    st = os.statvfs(EXPORTS)
    if st.f_bavail * st.f_frsize < 5.5 * 2 ** 30:
        refuse('less than 5.5 GiB free under %s' % EXPORTS)

    import torch
    torch.set_num_threads(3)
    sys.path.insert(0, CODE)
    import transformers
    from transformers import AutoTokenizer
    from lm05b.train_utils import load_model_from_checkpoint
    from lm05b.tools.export_hf import to_hf_model

    t0 = time.time()
    model, cfg = load_model_from_checkpoint(ckpt, map_location='cpu')
    ok, problems = cfg.hf_compatible()
    if not ok:
        refuse('config not Qwen3.5 compatible: ' + '; '.join(problems))
    floor = float(getattr(cfg, 'gdn_g_floor', 0.0))
    if floor <= 0:
        refuse('the checkpoint config has no GDN floor (gdn_g_floor=%r)' % floor)
    model = model.float().eval()
    hf = to_hf_model(model, cfg, dtype=torch.float32)
    hf.config.auto_map = {'AutoModelForCausalLM': 'modeling_lm05b_floor.Lm05bFloorForCausalLM'}
    hf.config.architectures = ['Lm05bFloorForCausalLM']
    hf.config.lm05b_g_floor = floor
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        write(hf, tmp, out, mod_src, ckpt, floor, cfg, t0, torch, transformers)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)  # only the .tmp this run made (it refused to start if one existed)
        raise


def write(hf, tmp, out, mod_src, ckpt, floor, cfg, t0, torch, transformers):
    from transformers import AutoTokenizer
    hf.save_pretrained(tmp, safe_serialization=True)
    shutil.copy2(mod_src, os.path.join(tmp, MODELING))
    AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(tmp)
    with open(os.path.join(ckpt, 'meta.json')) as f:
        meta = json.load(f)
    files = {fn: sha256_file(os.path.join(tmp, fn)) for fn in sorted(os.listdir(tmp))}
    info = {
        'source_checkpoint': ckpt,
        'meta_step': meta.get('step'),
        'meta_tokens_seen': meta.get('tokens_seen'),
        'averaged_from': meta.get('averaged_from'),
        'model_pt_sha256': sha256_file(os.path.join(ckpt, 'model.pt')),
        'g_floor': floor,
        'gdn_a_max': float(getattr(cfg, 'gdn_a_max', 0.0)),
        'dtype': 'float32',
        'transformers': transformers.__version__,
        'torch': torch.__version__,
        'code_sha16': {rel: h for rel, h in PINNED.items()},
        'modeling_sha16': MODELING_SHA16,
        'files_sha256': files,
        'exporter': os.path.abspath(__file__),
        'exporter_sha16': sha256_file(os.path.abspath(__file__))[:16],
        'seconds': round(time.time() - t0, 1),
        'time': time.strftime('%F %T'),
    }
    with open(os.path.join(tmp, 'lm05b_export.json'), 'w') as f:
        json.dump(info, f, indent=2)
    os.rename(tmp, out)
    print('exported %s -> %s (step %s, floor %s, %.0f s)' % (ckpt, out, meta.get('step'), floor, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
