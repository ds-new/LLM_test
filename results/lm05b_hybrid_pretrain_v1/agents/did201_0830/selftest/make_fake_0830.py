#!/usr/bin/env python3
"""Container test bed for check_0830_copy201.py and check_0830_score201.py (not for the instance).

Builds a fake /root/autodl-tmp under ROOT with the instance's layout: data/tok/<9 sources>/meta.json and token files
(uint16, separator 0), one fineweb_edu val file longer than 1024 x 4096 + 1 tokens, a tiny lm05b model (the v3.1 code
copied from /home/claude/lm05b_v31, configs/model/main_hybrid_acap.yaml replaced by a tiny config), checkpoints
runs/a800x2_s1/ckpt/step_00022889, runs/a800x2_anneal/ckpt/step_00028612 and runs/a800x2_anneal/avg_last4, a WordLevel
tokenizer, and lm05b_agents/ with copies of the original check_1010_did201.py and eval_dedup_en.py.
Stages (run in order; each writes files the next one reads):
  base   val, stage-1 sources with exact copies of 201 in-range val documents, model, checkpoints, tokenizer
  anneal (after check_1010_did201.py --select) anneal sources: copies of 6 in-range documents outside did201's selection
         and of 30 sel_dup documents; with --plant J,J...: copies of those sel_clean documents too
  dd     (after did201 has res['22889']) fake dd201_0140 300m/530m files from did201's sel_clean and step-22889 values
  extra  (after the cache is built) one more fineweb_edu_score4 shard holding a copy of sel_clean[J] (changes the data
         fingerprint; --plant J)
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

V = 512
SEP = 0
EVAL = 1024 * 4096 + 1
STAGE1 = ('fineweb_edu', 'code', 'zh_fineweb_edu', 'finemath', 'wiki')
ANNEAL = ('fineweb_edu_score4', 'zh_fineweb_edu_score4', 'code_anneal', 'finemath4')
TINY = {'name': 'main_hybrid', 'vocab_size': V, 'd_model': 64, 'n_layers': 4, 'layer_pattern': 'GGGA', 'n_heads': 2,
        'n_kv_heads': 1, 'head_dim': 32, 'attn_gate': 'elementwise', 'qk_norm': True, 'rope_theta': 1000000.0,
        'rope_fraction': 0.25, 'gdn_n_heads': 2, 'gdn_n_v_heads': 2, 'gdn_head_k_dim': 16, 'gdn_head_v_dim': 16,
        'gdn_conv_size': 4, 'mlp_type': 'swiglu', 'd_ff': 128, 'norm_eps': 1e-6, 'tie_embeddings': True, 'init_std': 0.02,
        'out_proj_init': 'scaled', 'max_seq_len': 4096, 'sep_token_id': 0, 'gdn_a_max': 620.0, 'gdn_g_floor': 20.0}


def rand_doc(rng, n):
    d = rng.integers(1, V, n).astype(np.uint16)
    d[0] = SEP
    return d


def lengths(rng, k):
    short = rng.integers(8, 1100, k)
    long_ = rng.integers(1100, 6000, k)
    return np.where(rng.random(k) < 0.6, short, long_)


def docs_of(a):
    s = np.flatnonzero(a == SEP)
    e = np.append(s[1:], len(a)) if len(s) else s
    k = (e - s) >= 32
    return s[k], e[k]


def write_source(R, name, shards, val=None):
    d = os.path.join(R, 'data/tok', name)
    os.makedirs(os.path.join(d, 'part_0000'), exist_ok=True)
    meta = {'dtype': 'uint16', 'vocab_size': V, 'sep_token_id': SEP, 'tokenizer_sha256_16': 'fake', 'inputs': ['fake'],
            'train': [], 'val': []}
    for k, a in enumerate(shards):
        f = 'part_0000/train_%05d.bin' % k
        a.astype(np.uint16).tofile(os.path.join(d, f))
        meta['train'].append({'file': f, 'n_tokens': int(len(a)), 'split': 'train'})
    if val is not None:
        val.astype(np.uint16).tofile(os.path.join(d, 'part_0000/val_00000.bin'))
        meta['val'].append({'file': 'part_0000/val_00000.bin', 'n_tokens': int(len(val)), 'split': 'val'})
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'))


def shard_with(rng, copies, n_random_docs):
    parts = [rand_doc(rng, int(n)) for n in lengths(rng, n_random_docs)]
    for c in copies:                       # insert each copy between whole documents
        parts.insert(int(rng.integers(0, len(parts) + 1)), c.copy())
    return np.concatenate(parts)


def val_docs(R):
    m = json.load(open(os.path.join(R, 'data/tok/fineweb_edu/meta.json')))
    va = np.fromfile(os.path.join(R, 'data/tok/fineweb_edu', m['val'][0]['file']), dtype=np.uint16)
    vs, ve = docs_of(va)
    return va, vs, ve


def save_ckpt(d, sd, meta):
    import torch
    os.makedirs(d, exist_ok=True)
    torch.save(sd, os.path.join(d, 'model.pt'))
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=2)
    open(os.path.join(d, 'DONE'), 'w').close()


def stage_base(R, rng):
    if os.path.exists(R):
        shutil.rmtree(R)
    os.makedirs(os.path.join(R, 'lm05b_agents'))
    # val: whole documents up to just past EVAL plus a tail
    parts, n = [], 0
    while n < EVAL + 300000:
        L = int(lengths(rng, 1)[0])
        parts.append(rand_doc(rng, L)); n += L
    val = np.concatenate(parts)
    vs, ve = docs_of(val)
    inr = np.flatnonzero(vs < EVAL)
    dup = rng.choice(inr, 201, replace=False)
    json.dump({'planted_stage1': sorted(int(i) for i in dup)}, open(os.path.join(R, 'planted.json'), 'w'))
    cp = {s: [] for s in STAGE1}
    for i in dup:                          # most in fineweb_edu, some in code, a few twice
        cp['fineweb_edu' if rng.random() < 0.95 else 'code'].append(val[vs[i]:ve[i]])
        if rng.random() < 0.05:
            cp['fineweb_edu'].append(val[vs[i]:ve[i]])
    for s in STAGE1:
        sh = [shard_with(rng, cp[s][k::2], 150) for k in range(2)]
        write_source(R, s, sh, val=val if s == 'fineweb_edu' else None)
    # code and tokenizer
    shutil.copytree('/home/claude/lm05b_v31/lm05b', os.path.join(R, 'lm05b/lm05b'),
                    ignore=shutil.ignore_patterns('__pycache__'))
    os.makedirs(os.path.join(R, 'lm05b/configs/model'))
    with open(os.path.join(R, 'lm05b/configs/model/main_hybrid_acap.yaml'), 'w') as f:
        f.write('# tiny test config (container test bed)\n')
        for k, v in TINY.items():
            f.write('%s: %s\n' % (k, json.dumps(v)))
    from tokenizers import Tokenizer, models
    tk = Tokenizer(models.WordLevel({('<|endoftext|>' if i == 0 else 't%d' % i): i for i in range(V)}, unk_token='<|endoftext|>'))
    tk.add_special_tokens(['<|endoftext|>'])
    os.makedirs(os.path.join(R, 'tokenizer'))
    tk.save(os.path.join(R, 'tokenizer/tokenizer.json'))
    json.dump({'tokenizer_class': 'PreTrainedTokenizerFast', 'eos_token': '<|endoftext|>', 'model_max_length': 4096},
              open(os.path.join(R, 'tokenizer/tokenizer_config.json'), 'w'))
    # checkpoints: random tiny models; avg_last4 = the mean of two
    import torch
    sys.path.insert(0, os.path.join(R, 'lm05b'))
    from lm05b.config import load_model_config, to_dict
    from lm05b.model.model import LM
    cfg = load_model_config(os.path.join(R, 'lm05b/configs/model/main_hybrid_acap.yaml'))
    mc = to_dict(cfg)
    sds = []
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        m = LM(cfg)
        with torch.no_grad():              # non-zero norms so the models differ in their outputs
            for p in m.parameters():
                p.add_(0.05 * torch.randn_like(p))
        sds.append({k: v.clone() for k, v in m.state_dict().items()})
    save_ckpt(os.path.join(R, 'runs/a800x2_s1/ckpt/step_00022889'), sds[0], {'step': 22889, 'model_config': mc})
    m28 = {'step': 28612, 'loader': {}, 'model_config': mc, 'tokens_seen': 1}
    save_ckpt(os.path.join(R, 'runs/a800x2_anneal/ckpt/step_00028612'), sds[1], m28)
    avg = {k: (sds[1][k] + sds[2][k]) / 2 for k in sds[1]}
    save_ckpt(os.path.join(R, 'runs/a800x2_anneal/avg_last4'), avg,
              dict(m28, averaged_from=['.../step_00028500', '.../step_00028612']))
    for f in ('check_1010_did201.py', 'eval_dedup_en.py'):
        shutil.copy('/home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/agents/' + f, os.path.join(R, 'lm05b_agents', f))
    print('base: val %d tokens, %d documents >= 32, %d in range; planted 201 stage-1 copies' % (len(val), len(vs), len(inr)))


def stage_anneal(R, rng, plant):
    va, vs, ve = val_docs(R)
    st = json.load(open(os.path.join(R, 'lm05b_agents/did201.json')))
    SC, SD = st['sel_clean'], st['sel_dup']
    inr = np.flatnonzero(vs < EVAL)
    others = np.array(sorted(set(inr.tolist()) - set(SC) - set(SD)))
    only = rng.choice(others, 6, replace=False)
    also = rng.choice(np.array(SD), 30, replace=False)
    extra = [SC[j] for j in plant]
    cp = {s: [] for s in ANNEAL}
    for i in list(only) + list(also) + extra:
        cp['fineweb_edu_score4'].append(va[vs[i]:ve[i]])
    for s in ANNEAL:
        write_source(R, s, [shard_with(rng, cp[s][k::2], 120) for k in range(2)])
    pl = json.load(open(os.path.join(R, 'planted.json')))
    pl.update({'anneal_only': sorted(int(i) for i in only), 'sel_dup_in_anneal_too': sorted(int(i) for i in also),
               'sel_clean_planted_j': plant, 'sel_clean_planted_doc': extra})
    json.dump(pl, open(os.path.join(R, 'planted.json'), 'w'))
    print('anneal: 6 anneal-only copies, 30 sel_dup copies, sel_clean copies at j %s' % plant)


def stage_dd(R, rng):
    from tokenizers import Tokenizer
    va, vs, ve = val_docs(R)
    st = json.load(open(os.path.join(R, 'lm05b_agents/did201.json')))
    tok = Tokenizer.from_file(os.path.join(R, 'tokenizer/tokenizer.json'))
    c = st['res']['22889']['clean']
    for tag, f in (('300m_step45787', 0.97), ('530m_step57776', 0.92)):
        rows = []
        for j, i in enumerate(st['sel_clean']):
            toks = np.asarray(va[vs[i]:min(ve[i], vs[i] + 1025)]).astype(np.int64)
            nb = len(tok.decode(toks[1:].tolist(), skip_special_tokens=False).encode('utf-8'))
            dd = float(np.float32(c['nll_sum'][j] * f * rng.uniform(0.9, 1.1)))
            rows.append({'j': j, 'doc': int(i), 'bytes': nb, 'dd_nll': dd, 'dd_tokens': int(c['tokens'][j] * 0.95),
                         'dd_cut': False, 'ours_nll': float(c['nll_sum'][j]), 'ours_tokens': int(c['tokens'][j])})
        json.dump({'source': 'fake ' + tag, 'step_ours': '22889', 'did201_sha256_16': 'fake', 'conv_sha256_16': 'fake',
                   'script_sha256_16': 'fake', 'summary': {}, 'rows': rows, 'peak_rss_gib': 0.0, 'seconds': 0.0,
                   'time': 'fake'}, open(os.path.join(R, 'lm05b_agents/dd201_0140_datadecide-fwedu-%s.json' % tag), 'w'))
    print('dd: two fake dd201_0140 files')


def stage_extra(R, rng, plant):
    va, vs, ve = val_docs(R)
    st = json.load(open(os.path.join(R, 'lm05b_agents/did201.json')))
    d = os.path.join(R, 'data/tok/fineweb_edu_score4')
    meta = json.load(open(os.path.join(d, 'meta.json')))
    a = shard_with(rng, [va[vs[st['sel_clean'][j]]:ve[st['sel_clean'][j]]] for j in plant], 50)
    f = 'part_0000/train_%05d.bin' % len(meta['train'])
    a.tofile(os.path.join(d, f))
    meta['train'].append({'file': f, 'n_tokens': int(len(a)), 'split': 'train'})
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'))
    print('extra: new fineweb_edu_score4 shard with copies of sel_clean j %s' % plant)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('base', 'anneal', 'dd', 'extra'))
    ap.add_argument('root')
    ap.add_argument('--plant', default='')
    ap.add_argument('--seed', type=int, default=830)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed + ('base', 'anneal', 'dd', 'extra').index(a.stage))
    plant = [int(x) for x in a.plant.split(',') if x]
    {'base': lambda: stage_base(a.root, rng), 'anneal': lambda: stage_anneal(a.root, rng, plant),
     'dd': lambda: stage_dd(a.root, rng), 'extra': lambda: stage_extra(a.root, rng, plant)}[a.stage]()
