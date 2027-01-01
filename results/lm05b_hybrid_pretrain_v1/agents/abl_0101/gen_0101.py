#!/usr/bin/env python3
"""Generation test of the trained lm05b (step 28612) through its HF export, as a user loads it from ModelScope
(2027-01-01, the user's request to test the trained model's real generation). Descriptive only: no pass line.

Model: exports/lm05b_28612 (Lm05bFloorForCausalLM, trust_remote_code), float32 on cuda:0, use_kernels=False, the way
the model card loads it. Every file of the export must have the sha256 that the exporter recorded (lm05b_export.json)
and no other file may be there but the verifier's JSON; refused otherwise. Started through cloze_0900/env_0900.sh
(offline, TF32 off) with python -I; the GPU must be idle (no compute process, at most 2 GiB in use).
Input: EOS (id 0) first, then the prompt's tokens without special tokens, as in training and on the model card.
Per prompt, all with max_new_tokens 100 and EOS as the stop token:
  greedy      do_sample=False, use_cache=False (the path checked against the training code, token by token)
  greedy_kv   do_sample=False, use_cache=True (the recurrent decoding path, not checked before): the number of
              leading tokens it shares with greedy is reported
  sample      do_sample=True, temperature 0.7, top_p 0.9, use_cache=False, torch.manual_seed(1234 + prompt index)
  reference   (with --ref) Pythia-410M, greedy with its own cache, its EOS first, as a size-matched public model
              (it has seen almost no Chinese, so its Chinese rows are not a comparison)
  card        the model card's snippet as written, on a CPU copy (PyTorch reference GDN path): 光合作用是, EOS first,
              max_new_tokens 64, do_sample=False, use_cache=False, decoded as out[0][1:]; its shared prefix with the
              GPU greedy continuation is reported (the card uses 64 new tokens, the rest of the test 100)
Answer check (registered with the prompts; a description, not a score), on the first 100 characters of the greedy
continuation: a numeric answer counts if some whole number there equals it (so 14 does not match 140 or 3.14, a
following full stop is allowed, and a worked answer counts); a word counts if it occurs as a whole word, any case.
The first and the last number of that window are recorded beside it. `rep4` is the share of the
greedy continuation's token 4-grams that repeat an earlier 4-gram of it (degeneration). Writes --out (JSON) and --md
once each ('x'); among project files nothing else (transformers keeps its usual module and kernel caches under
HF_HOME and TMPDIR). Exit 0 when every generation ran, 1 otherwise, 2 refused.
    cd /root/autodl-tmp/lm05b_agents/abl_0101 && nice -n 19 bash ../cloze_0900/env_0900.sh 1 \
        /root/autodl-tmp/envs/lm05b_eval/bin/python -I gen_0101.py --export /root/autodl-tmp/exports/lm05b_28612 \
        --ref /root/autodl-tmp/models/pythia-410m/main --out records/gen_0101.json --md records/gen_0101.md
v2 (16:49, before any use) after rt_check_0101 part 2: G-I2 (answer check), the card snippet on the CPU (G-I3), the
Pythia path and the notes on caches, Chinese rows and 64 against 100 tokens. v3 (16:58, before any use) after the
re-check R-I1: the v2 number pattern missed a number before a full stop, and first-number-only failed worked answers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

ENV = {'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'USE_HUB_KERNELS': 'NO', 'NVIDIA_TF32_OVERRIDE': '0',
       'HF_HOME': '/root/autodl-tmp/hf_home', 'TMPDIR': '/root/autodl-tmp/tmp', 'LC_ALL': 'C.UTF-8'}
ALLOWED_EXTRA = ('lm05b_export.json', 'verify_0900.json')
MAX_NEW = 100

# (id, domain, prompt, expected answer or None). Registered before the run; not changed after seeing any output.
PROMPTS = [
    ("zh1", "中文", "光合作用是", None),
    ("zh2", "中文", "中国的四大发明是", None),
    ("zh3", "中文", "人工智能的发展经历了", None),
    ("zh4", "中文", "长城是", None),
    ("en1", "英文", "The capital of France is", "Paris"),
    ("en2", "英文", "Photosynthesis is the process by which", None),
    ("en3", "英文", "In 1969, Neil Armstrong", "moon"),
    ("en4", "英文", "Albert Einstein was a German-born theoretical physicist", None),
    ("m1", "数学", "Question: A train travels at 60 miles per hour for 3 hours. How far does it travel?\nAnswer:",
     "180"),
    ("m2", "数学", "Solve for x: 2x + 3 = 11.\nSolution:", "4"),
    ("m3", "数学", "345 + 278 =", "623"),
    ("m4", "数学", "计算：12 × 15 =", "180"),
    ("c1", "代码", 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n', None),
    ("c2", "代码", "# Check whether a number is prime\ndef is_prime(n):\n", None),
    ("r1", "推理", "Q: Tom has 3 apples. He buys 5 more and then gives 2 to Anna. How many apples does Tom have now?\nA:",
     "6"),
    ("r2", "推理", "a = 3\nb = a + 4\na = b * 2\nprint(a)  # prints", "14"),
]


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
    uu = smi('--query-gpu=index,uuid')
    apps = smi()
    if uu.startswith('nvidia-smi failed') or apps.startswith('nvidia-smi failed'):
        return None
    uuid = dict(tuple(x.strip() for x in l.split(',', 1)) for l in uu.splitlines() if ',' in l).get(index)
    if uuid is None:
        return None
    return [l for l in apps.splitlines() if l.split(',')[0].strip() == uuid]


def rep4(ids):
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    if not grams:
        return 0.0
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / len(grams)


NUM = re.compile(r'(?<!\d)(?<!\d\.)-?\d+(?:\.\d+)?(?!\d|\.\d)')


def check_answer(text, expect):
    """(ok, first number, last number) on the first 100 characters: a numeric answer counts if some whole number
    there equals it, a word if it occurs as a whole word (any case)."""
    win = text[:100]
    nums = NUM.findall(win)
    first_num, last_num = (nums[0], nums[-1]) if nums else (None, None)
    if re.fullmatch(r'-?\d+(?:\.\d+)?', expect):
        return any(float(n) == float(expect) for n in nums), first_num, last_num
    return bool(re.search(r'\b' + re.escape(expect) + r'\b', win, flags=re.IGNORECASE)), first_num, last_num


def shared_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', required=True)
    ap.add_argument('--ref', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--md', required=True)
    a = ap.parse_args()
    for p in (a.out, a.md):
        if os.path.exists(p):
            refuse('%s exists' % p)
    if not sys.flags.isolated:
        refuse('run with python -I')
    for k, v in ENV.items():
        if os.environ.get(k) != v:
            refuse('%s is %r, not %r: start through env_0900.sh' % (k, os.environ.get(k), v))
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if cvd not in ('0', '1'):
        refuse('CUDA_VISIBLE_DEVICES must be 0 or 1, got %r' % cvd)
    export = os.path.realpath(a.export)
    with open(os.path.join(export, 'lm05b_export.json')) as f:
        exp_info = json.load(f)
    present = sorted(os.listdir(export))
    extra = [fn for fn in present if fn not in exp_info['files_sha256'] and fn not in ALLOWED_EXTRA]
    missing = [fn for fn in exp_info['files_sha256'] if fn not in present]
    if extra or missing:
        refuse('export folder differs from its record: extra %s, missing %s' % (extra, missing))
    files_now = {fn: sha256_file(os.path.join(export, fn)) for fn in exp_info['files_sha256']}
    changed = [fn for fn, h in files_now.items() if h != exp_info['files_sha256'][fn]]
    if changed:
        refuse('files changed since the export: %s' % changed)

    import torch
    torch.set_num_threads(3)
    apps = apps_on(cvd)
    if apps is None or apps:
        refuse('GPU %s: compute processes %r' % (cvd, apps))
    free, total = torch.cuda.mem_get_info(0)
    if total - free > 2 * 2 ** 30:
        refuse('GPU %s busy: %.1f GiB in use' % (cvd, (total - free) / 2 ** 30))
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(export)
    model = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True, dtype=torch.float32,
                                                 use_kernels=False).to('cuda:0').eval()
    mod = sys.modules[type(model).__module__]
    eos = tok.eos_token_id
    settings = {'class': type(model).__name__, 'g_floor': getattr(mod, 'FLOOR', {}).get('value'),
                'export_g_floor': exp_info.get('g_floor'), 'eos_token_id': eos,
                'dtype': str(next(model.parameters()).dtype), 'transformers': transformers.__version__,
                'torch': torch.__version__, 'python': sys.executable, 'max_new_tokens': MAX_NEW,
                'sample': {'temperature': 0.7, 'top_p': 0.9, 'seed': '1234 + prompt index'},
                'export_files_sha256': files_now, 'load_s': round(time.time() - t0, 1)}
    if eos != 0:
        refuse('the tokenizer EOS is %r, not 0' % eos)

    def gen(m, ids, eos_id, pad_id, **kw):
        x = torch.tensor([ids], device='cuda:0')
        t = time.time()
        with torch.no_grad():
            out = m.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=MAX_NEW, eos_token_id=eos_id,
                             pad_token_id=pad_id, **kw)
        return out[0, x.shape[1]:].tolist(), round(time.time() - t, 2)

    rows, failures = [], []
    for i, (pid, domain, prompt, expect) in enumerate(PROMPTS):
        ids = [eos] + tok(prompt, add_special_tokens=False)['input_ids']
        row = {'id': pid, 'domain': domain, 'prompt': prompt, 'expected': expect, 'prompt_ids': ids}
        for name, kw in (('greedy', dict(do_sample=False, use_cache=False)),
                         ('greedy_kv', dict(do_sample=False, use_cache=True)),
                         ('sample', dict(do_sample=True, temperature=0.7, top_p=0.9, use_cache=False))):
            try:
                if name == 'sample':
                    torch.manual_seed(1234 + i)
                g, s = gen(model, ids, eos, eos, **kw)
                row[name] = {'ids': g, 'text': tok.decode(g), 'seconds': s, 'n_new': len(g),
                             'stopped_at_eos': bool(g) and g[-1] == eos}
            except Exception as ex:  # keep going: one failure must not lose the other generations
                row[name] = {'error': repr(ex)[:500]}
                failures.append('%s %s: %r' % (pid, name, ex))
        if 'ids' in row['greedy'] and 'ids' in row['greedy_kv']:
            row['greedy_kv']['shared_prefix_with_greedy'] = shared_prefix(row['greedy']['ids'], row['greedy_kv']['ids'])
        if 'ids' in row['greedy']:
            row['greedy']['rep4'] = round(rep4(row['greedy']['ids']), 3)
            if expect is not None:
                ok, first, last = check_answer(row['greedy']['text'], expect)
                row['answer_ok'], row['first_number'], row['last_number'] = ok, first, last
        rows.append(row)
        print(pid, 'done', flush=True)
    del model
    torch.cuda.empty_cache()

    ref_info = None
    if a.ref:
        try:
            rtok = AutoTokenizer.from_pretrained(a.ref)
            rmodel = AutoModelForCausalLM.from_pretrained(a.ref, dtype=torch.float32).to('cuda:0').eval()
            reos = rtok.eos_token_id
            ref_info = {'path': a.ref, 'class': type(rmodel).__name__, 'eos_token_id': reos,
                        'revision_note': open(os.path.join(a.ref, 'README.md')).read(200) if os.path.exists(
                            os.path.join(a.ref, 'README.md')) else None}
            for row in rows:
                ids = [reos] + rtok(row['prompt'], add_special_tokens=False)['input_ids']
                try:
                    g, s = gen(rmodel, ids, reos, reos, do_sample=False, use_cache=True)
                    row['reference'] = {'ids': g, 'text': rtok.decode(g), 'seconds': s, 'n_new': len(g),
                                        'rep4': round(rep4(g), 3)}
                    if row['expected'] is not None:
                        ok, first, last = check_answer(row['reference']['text'], row['expected'])
                        row['reference']['answer_ok'] = ok
                        row['reference']['first_number'], row['reference']['last_number'] = first, last
                except Exception as ex:
                    row['reference'] = {'error': repr(ex)[:500]}
                    failures.append('%s reference: %r' % (row['id'], ex))
            del rmodel
        except Exception as ex:
            ref_info = {'path': a.ref, 'error': repr(ex)[:500]}
            failures.append('reference load: %r' % ex)

    card = None
    try:  # the model card's snippet as written, on a CPU copy
        cm = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True, dtype=torch.float32,
                                                  use_kernels=False).eval()
        cids = [tok.eos_token_id] + tok.encode("光合作用是", add_special_tokens=False)
        t = time.time()
        with torch.no_grad():
            cout = cm.generate(torch.tensor([cids]), max_new_tokens=64, do_sample=False, use_cache=False)
        cnew = cout[0][len(cids):].tolist()
        gpu = rows[0]['greedy'].get('ids', []) if rows and rows[0]['prompt'] == "光合作用是" else []
        card = {'text': tok.decode(cout[0][1:]), 'new_ids': cnew, 'seconds': round(time.time() - t, 1),
                'device': str(next(cm.parameters()).device), 'class': type(cm).__name__,
                'shared_prefix_with_gpu_greedy': shared_prefix(cnew, gpu[:64]), 'gpu_greedy_first64': len(gpu[:64])}
        del cm
    except Exception as ex:
        card = {'error': repr(ex)[:500]}
        failures.append('card snippet: %r' % ex)

    res = {'settings': settings, 'reference': ref_info, 'card_snippet': card, 'rows': rows, 'failures': failures,
           'seconds': round(time.time() - t0, 1), 'finished': time.strftime('%F %T')}
    with open(a.out, 'x') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    def cell(t, n=240):
        t = t.replace('\n', '⏎').replace('|', '\\|')
        return t if len(t) <= n else t[:n] + '…'

    lines = ['# lm05b step 28612: generation test (%s)' % res['finished'], '',
             'Export %s, %s, floor %s; EOS first; max_new_tokens %d; greedy without cache unless noted.' % (
                 export, settings['class'], settings['g_floor'], MAX_NEW), '',
             '| id | prompt | greedy | answer in the first 100 chars (first, last number) | rep4 | greedy with cache: shared prefix | sample (T 0.7, top-p 0.9) |'
             + (' Pythia-410M greedy |' if a.ref else ''),
             '|---|---|---|---|---|---|---|' + ('---|' if a.ref else '')]
    for r in rows:
        g, kv, s = r['greedy'], r['greedy_kv'], r['sample']
        line = '| %s | %s | %s | %s | %s | %s | %s |' % (
            r['id'], cell(r['prompt'], 80), cell(g.get('text', g.get('error', ''))),
            ('–' if r.get('answer_ok') is None else '%s (%s, %s)' % ({True: 'yes', False: 'no'}[r['answer_ok']],
                                                                      r.get('first_number'), r.get('last_number'))),
            g.get('rep4', '–'),
            '%s / %s' % (kv.get('shared_prefix_with_greedy', '–'), g.get('n_new', '–')),
            cell(s.get('text', s.get('error', ''))))
        if a.ref:
            rf = r.get('reference', {})
            line += ' %s |' % cell(rf.get('text', rf.get('error', '')))
        lines.append(line)
    if card is not None:
        lines += ['', 'Model card snippet on the CPU (64 tokens, use_cache=False): %s; shared prefix with the GPU '
                  'greedy continuation: %s of %s tokens.' % (cell(card.get('text', card.get('error', '')), 400),
                                                             card.get('shared_prefix_with_gpu_greedy', '–'),
                                                             card.get('gpu_greedy_first64', '–'))]
    if a.ref:
        lines += ['', 'Pythia-410M has seen almost no Chinese: its Chinese rows are not a comparison.']
    if failures:
        lines += ['', 'Failures: ' + '; '.join(failures)]
    with open(a.md, 'x') as f:
        f.write('\n'.join(lines) + '\n')
    print('failures:', len(failures), 'seconds:', res['seconds'], flush=True)
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
