#!/usr/bin/env python3
"""Container tests of check_0830_copy201.py and check_0830_score201.py on the fake test bed of make_fake_0830.py.

The scripts under test are copied with only their constants changed (ROOT and the registered sha256 prefixes; the diff is
checked to be those lines). The originals check_1010_did201.py (paths changed the same way) and eval_dedup_en.py
(unchanged, run with arguments) make did201.json, the selection cache and the per_doc JSON, so the files read by the new
scripts have the instance's structure. Usage: python3 run_tests_0830.py [WORKDIR]   (about 15-25 min on 2 CPUs)
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
W = sys.argv[1] if len(sys.argv) > 1 else '/tmp/dd0830_t/w'
RESULTS = []


def sha16(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]


def run(args, env=None, cwd=None, check=None, tag=''):
    e = dict(os.environ, OMP_NUM_THREADS='3', MKL_NUM_THREADS='3')
    e.pop('CUDA_VISIBLE_DEVICES', None)
    e.update(env or {})
    p = subprocess.run(args, env=e, cwd=cwd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    if check is not None:
        ok = p.returncode == check
        RESULTS.append((tag, ok, 'exit %d (want %d)' % (p.returncode, check)))
        print(('PASS ' if ok else 'FAIL ') + tag + ': exit %d' % p.returncode, flush=True)
        if not ok:
            print(out[-3000:], flush=True)
    return p.returncode, out


def expect(tag, cond, detail=''):
    RESULTS.append((tag, bool(cond), detail))
    print(('PASS ' if cond else 'FAIL ') + tag + (': ' + detail if detail else ''), flush=True)


def patch(src, dst, root, shas):
    s = open(src).read()
    t = s.replace("ROOT = '/root/autodl-tmp'", 'ROOT = %r' % root, 1)
    for old, new in shas.items():
        t = t.replace("'%s'" % old, "'%s'" % new)
    a, b = s.splitlines(), t.splitlines()
    changed = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(a) == len(b) and 1 <= len(changed) <= 2, changed
    assert all(x.startswith(('ROOT = ', 'SHA = ')) for x, _ in changed), changed
    open(dst, 'w').write(t)
    return dst


def fake_root(name):
    return os.path.join(W, name, 'root/autodl-tmp')


def build(name, plant=''):
    R = fake_root(name)
    AG = R + '/lm05b_agents'
    py = sys.executable
    mk = os.path.join(HERE, 'make_fake_0830.py')
    subprocess.run([py, mk, 'base', R], check=True)
    did = AG + '/check_1010_did201_fake.py'
    s = open(AG + '/check_1010_did201.py').read().replace('/root/autodl-tmp', R)
    open(did, 'w').write(s)
    subprocess.run([py, did, '--select'], check=True, cwd=AG)
    subprocess.run([py, did, '22889'], check=True, cwd=AG, env=dict(os.environ, OMP_NUM_THREADS='3'))
    subprocess.run([py, mk, 'anneal', R, '--plant', plant], check=True)
    ev = [py, AG + '/eval_dedup_en.py', '--cache', AG + '/dedup_en_sel_1820.npz', '--data-root', R + '/data/tok',
          '--code', R + '/lm05b', '--tokenizer', R + '/tokenizer', '--clean32', AG + '/did201.json']
    subprocess.run(ev + ['--select-only'], check=True)
    subprocess.run(ev + ['--ckpt', R + '/runs/a800x2_anneal/ckpt/step_00028612', '--out', AG + '/dedup_0720_28612.json',
                         '--require-cache', '--device', 'cpu', '--threads', '3'], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([py, mk, 'dd', R], check=True)
    return R


def scripts(R, tag):
    AG = R + '/lm05b_agents'
    d = os.path.join(W, 'scripts_' + tag)
    os.makedirs(d, exist_ok=True)
    sh = {'b2b71f084d1494ba': sha16(AG + '/did201.json'), '4526c0a86899a569': sha16(AG + '/dedup_0720_28612.json'),
          'e1d6116cfedf80de': sha16(AG + '/dedup_en_sel_1820.npz'),
          'dd21911984199026': sha16(AG + '/dd201_0140_datadecide-fwedu-300m_step45787.json'),
          'b7c72fecd2a3ed95': sha16(AG + '/dd201_0140_datadecide-fwedu-530m_step57776.json')}
    c = patch(os.path.join(SRC, 'check_0830_copy201.py'), os.path.join(d, 'check_0830_copy201.py'), R, sh)
    s = patch(os.path.join(SRC, 'check_0830_score201.py'), os.path.join(d, 'check_0830_score201.py'), R, sh)
    return c, s


def independent_pair(R, names):
    """the pair numbers recomputed here with numpy only (not the script's code)"""
    AG = R + '/lm05b_agents'
    st = json.load(open(AG + '/did201.json'))
    r3 = json.load(open(AG + '/dd201_0140_datadecide-fwedu-300m_step45787.json'))['rows']
    b = np.array([r['bytes'] for r in r3], float)
    ref = np.array([r['dd_nll'] for r in r3])
    out = {}
    for nm in names:
        o = np.array(st['res']['22889']['clean']['nll_sum']) if nm == 's1_22889' else \
            np.array([r['nll'] for r in json.load(open(AG + '/did201_0830_%s.json' % nm))['rows']])
        B = b.sum(); d = (o - ref) / (math.log(2) * B); gap = d.sum()
        a = (o - ref) / math.log(2)
        out[nm] = {'gap': gap, 'seB': math.sqrt(len(d)) * d.std(ddof=1),
                   'seR': math.sqrt(len(d)) * ((a - gap * b) / B).std(ddof=1), 'lower': int(((o - ref) < 0).sum()),
                   'ours': o.sum() / (math.log(2) * B), 'ref': ref.sum() / (math.log(2) * B)}
    return out


def main():
    os.makedirs(W, exist_ok=True)
    py = sys.executable
    cpu = {'CUDA_VISIBLE_DEVICES': ''}

    # ---------------------------------------------------------------- V1: no copy among the 201
    R = build('v1')
    AG = R + '/lm05b_agents'
    C, S = scripts(R, 'v1')
    pl = json.load(open(R + '/planted.json'))
    st = json.load(open(AG + '/did201.json'))
    expect('v1 fake did201 selection', len(st['sel_clean']) == 201 and len(st['sel_dup']) == 201 and
           sorted(st['sel_dup']) == pl['planted_stage1'], 'sel_dup = planted stage-1 copies')
    rc, out = run([py, '-I', C], env=cpu, cwd=AG, check=0, tag='v1 copy201')
    cp = json.load(open(AG + '/copy201_0830.json'))
    expect('v1 copy201 result', cp['n_copy'] == 0 and cp['main_result'] == 'all_201' and cp['placed_by_cache'] == 201
           and all(cp['checks'].values()) and all(cp['checks_same_documents'].values())
           and cp['stage1_consistency']['stage1_copy_docs_equal_sel_dup']
           and cp['stage1_consistency']['sel_clean_with_stage1_copy'] == []
           and sorted(x['per_doc_index'] for x in cp['stage1_consistency']['in_range_docs_with_anneal_copy_only']) == pl['anneal_only']
           and not any(x['in_sel_clean'] for x in cp['stage1_consistency']['in_range_docs_with_anneal_copy_only'])
           and cp['stage1_consistency']['sel_dup_with_anneal_copy_too'] == 30,
           '0 copies, 201 placed, all checks ok, 6 anneal-only copies outside the 201, 30 sel_dup also in anneal')
    X = json.load(open(AG + '/dedup_0720_28612.json'))
    expect('v1 copy201 rows', all(r['start'] == X['per_doc']['start'][r['doc']] and r['per_doc_index'] == r['doc'] and
                                  r['ngram13_frac'] == round(X['per_doc']['ngram_frac'][r['doc']], 6) for r in cp['docs']),
           'start, index and 13-gram share equal per_doc')
    run([py, '-I', C], env=cpu, cwd=AG, check=2, tag='v1 copy201 refuses to overwrite')
    os.rename(AG + '/copy201_0830.json', AG + '/copy201_0830.v1.json')
    rc, out = run([py, '-I', C, '--scan'], env=cpu, cwd=AG, check=0, tag='v1 copy201 --scan')
    cps = json.load(open(AG + '/copy201_0830.json'))
    expect('v1 --scan agrees', cps['n_copy'] == 0 and cps['scan_disagrees_with_cache'] == [] and len(cps['scanned_docs_j']) == 201
           and sum(v['exact_copies'] for v in cps['scan'].values()) == 0, out.strip().splitlines()[-2][:160])
    os.remove(AG + '/copy201_0830.json'); os.rename(AG + '/copy201_0830.v1.json', AG + '/copy201_0830.json')
    bad = os.path.join(W, 'scripts_v1', 'copy_badhash.py')
    open(bad, 'w').write(open(C).read().replace(sha16(AG + '/did201.json'), '0000000000000000'))
    os.rename(AG + '/copy201_0830.json', AG + '/copy201_0830.keep')
    run([py, '-I', bad], env=cpu, cwd=AG, check=2, tag='v1 copy201 refuses a different did201.json')
    os.rename(AG + '/copy201_0830.keep', AG + '/copy201_0830.json')

    # scoring
    run([py, '-I', S, '--selftest', '22889'], env={}, cwd=AG, check=2, tag='score refuses without CUDA_VISIBLE_DEVICES=')
    rc, out = run([py, '-I', S, '--selftest', '22889'], env=cpu, cwd=AG, check=0, tag='selftest 22889 (201) reproduced')
    print('  ' + [l for l in out.splitlines() if l.startswith('selftest')][0], flush=True)
    rc, out = run([py, '-I', S, '--selftest', '22889', '--docs', '32'], env=cpu, cwd=AG, check=0, tag='selftest 22889 --docs 32')
    t201 = json.load(open(AG + '/did201_0830_selftest22889.json'))
    t32 = json.load(open(AG + '/did201_0830_selftest22889_first32.json'))
    expect('first 32 equal to the full run', [r['nll'] for r in t32['rows']] == [r['nll'] for r in t201['rows'][:32]])
    run([py, '-I', S, '--ckpt', R + '/runs/a800x2_anneal/ckpt/step_00028612', '--name', 'step28612'], env=cpu, cwd=AG,
        check=0, tag='score step28612')
    run([py, '-I', S, '--ckpt', R + '/runs/a800x2_anneal/ckpt/step_00028612', '--name', 'step28612'], env=cpu, cwd=AG,
        check=2, tag='score refuses to overwrite')
    run([py, '-I', S, '--ckpt', R + '/runs/a800x2_anneal/avg_last4', '--name', 'avg_last4'], env=cpu, cwd=AG, check=0,
        tag='score avg_last4')
    a4 = json.load(open(AG + '/did201_0830_avg_last4.json'))
    expect('avg_last4 named by the argument, meta step kept as recorded', a4['name'] == 'avg_last4' and
           a4['meta_step'] == 28612 and len(a4['averaged_from']) == 2)
    run([py, '-I', S, '--ckpt', R + '/runs/a800x2_anneal/avg_last4', '--name', '../x'], env=cpu, cwd=AG, check=2,
        tag='score refuses a bad name')
    run([py, '-I', S, '--ckpt', R + '/runs/a800x2_anneal/avg_last4', '--name', 'selftestx'], env=cpu, cwd=AG, check=2,
        tag='score refuses a reserved name')
    # a checkpoint whose meta.json model_config differs from the yaml
    alt = R + '/runs/alt_cfg'
    shutil.copytree(R + '/runs/a800x2_anneal/ckpt/step_00028612', alt)
    mm = json.load(open(alt + '/meta.json')); mm['model_config']['gdn_a_max'] = 0.0
    json.dump(mm, open(alt + '/meta.json', 'w'))
    rc, out = run([py, '-I', S, '--ckpt', alt, '--name', 'altcfg'], env=cpu, cwd=AG, check=2, tag='score refuses a config mismatch')
    expect('  config mismatch names the field', 'gdn_a_max' in out)
    # registered bytes differ (a modified dd201 file with its hash patched in)
    d2 = os.path.join(W, 'v1_bytes'); shutil.copytree(R, d2 + '/root/autodl-tmp', symlinks=True)
    R2 = d2 + '/root/autodl-tmp'; A2 = R2 + '/lm05b_agents'
    for f in os.listdir(A2):
        if f.startswith(('did201_0830_', 'pair201')):
            os.remove(os.path.join(A2, f))
    dd = json.load(open(A2 + '/dd201_0140_datadecide-fwedu-300m_step45787.json')); dd['rows'][3]['bytes'] += 1
    json.dump(dd, open(A2 + '/dd201_0140_datadecide-fwedu-300m_step45787.json', 'w'))
    _, S2 = scripts(R2, 'v1_bytes')
    rc, out = run([py, '-I', S2, '--ckpt', R2 + '/runs/a800x2_anneal/avg_last4', '--name', 'b'], env=cpu, cwd=A2, check=2,
                  tag='score refuses bytes that differ from dd201_0140')
    expect('  refused before the model was loaded', 'loaded in' not in out and 'registered bytes' in out)
    # a selftest that does not reproduce (did201.json's 22889 values changed, its hash patched in)
    d3 = os.path.join(W, 'v1_st'); shutil.copytree(R, d3 + '/root/autodl-tmp', symlinks=True)
    R3_ = d3 + '/root/autodl-tmp'; A3 = R3_ + '/lm05b_agents'
    for f in os.listdir(A3):
        if f.startswith(('did201_0830_', 'pair201')):
            os.remove(os.path.join(A3, f))
    sd = json.load(open(A3 + '/did201.json')); sd['res']['22889']['clean']['nll_sum'][2] += 1e-3
    json.dump(sd, open(A3 + '/did201.json', 'w'))
    _, S3 = scripts(R3_, 'v1_st')
    rc, out = run([py, '-I', S3, '--selftest', '22889', '--docs', '32'], env=cpu, cwd=A3, check=1,
                  tag='selftest reports a changed value (exit 1)')
    t = json.load(open(A3 + '/did201_0830_selftest22889_first32.json'))['selftest']
    expect('  31 of 32 bit-identical, max diff 1e-3', t['nll_bit_identical'] == 31 and abs(t['max_abs_diff_nats'] - 1e-3) < 1e-6
           and not t['exact'])

    # pair
    rc, out = run([py, '-I', S, '--pair'], env=cpu, cwd=AG, check=0, tag='pair')
    pr = json.load(open(AG + '/pair201_0830.json'))
    ind = independent_pair(R, ['step28612', 'avg_last4', 's1_22889'])
    ok = True
    for nm, v in ind.items():
        s = pr['results'][nm]['all201']['vs_datadecide_300m']
        ok &= all(abs(s[k] - v[k2]) < 1e-12 for k, k2 in (('gap_bpb', 'gap'), ('se_B_fixed', 'seB'), ('se_ratio', 'seR'),
                                                           ('ours_bpb', 'ours'), ('ref_bpb', 'ref')))
        ok &= s['docs_ours_lower'] == v['lower']
    expect('pair numbers equal an independent numpy computation', ok)
    expect('pair main set all201, selftest recorded', pr['main_set'] == 'all201' and pr['selftest'].get('exact') and
           pr['selftest']['docs'] == 201)
    run([py, '-I', S, '--pair'], env=cpu, cwd=AG, check=2, tag='pair refuses to overwrite')
    os.rename(AG + '/pair201_0830.json', AG + '/pair201_0830.v1.json')
    run([py, '-I', S, '--pair', '--main', 'avg_last4', '--describe'], env=cpu, cwd=AG, check=2,
        tag='pair refuses a main model other than step_00028612')
    for f in ('did201_0830_selftest22889.json', 'did201_0830_selftest22889_first32.json'):
        os.rename(AG + '/' + f, AG + '/' + f + '.off')
    run([py, '-I', S, '--pair'], env=cpu, cwd=AG, check=2, tag='pair refuses without a passing selftest')
    rc, out = run([py, '-I', S, '--pair', '--without-selftest'], env=cpu, cwd=AG, check=0, tag='pair --without-selftest')
    expect('  recorded', json.load(open(AG + '/pair201_0830.json'))['selftest'].get('skipped') == '--without-selftest')
    os.remove(AG + '/pair201_0830.json')
    for f in ('did201_0830_selftest22889.json', 'did201_0830_selftest22889_first32.json'):
        os.rename(AG + '/' + f + '.off', AG + '/' + f)
    os.rename(AG + '/pair201_0830.v1.json', AG + '/pair201_0830.json')

    # ---------------------------------------------------------------- V3: the data changed after the cache was built
    d4 = os.path.join(W, 'v3'); shutil.copytree(R, d4 + '/root/autodl-tmp', symlinks=True)
    R4 = d4 + '/root/autodl-tmp'; A4 = R4 + '/lm05b_agents'
    os.remove(A4 + '/copy201_0830.json')
    subprocess.run([py, os.path.join(HERE, 'make_fake_0830.py'), 'extra', R4, '--plant', '7'], check=True)
    C4, _ = scripts(R4, 'v3')
    rc, out = run([py, '-I', C4], env=cpu, cwd=A4, check=0, tag='v3 copy201 (fingerprint changed)')
    c4 = json.load(open(A4 + '/copy201_0830.json'))
    expect('v3 nothing placed, all 201 scanned, the new copy found', c4['placed_by_cache'] == 0 and
           not c4['checks']['cache_fp_equals_current_data'] and len(c4['scanned_docs_j']) == 201 and c4['n_copy'] == 1 and
           c4['docs'][7]['copy'] and c4['docs'][7]['sources'] == ['fineweb_edu_score4'] and c4['subset_without_copies'] ==
           [j for j in range(201) if j != 7] and c4['main_result'] == 'subset_without_copies', out.strip().splitlines()[-1][:160])

    # ---------------------------------------------------------------- V2: two of the 201 have anneal copies
    R5 = build('v2', plant='5,40')
    A5 = R5 + '/lm05b_agents'
    C5, S5 = scripts(R5, 'v2')
    rc, out = run([py, '-I', C5], env=cpu, cwd=A5, check=0, tag='v2 copy201')
    c5 = json.load(open(A5 + '/copy201_0830.json'))
    expect('v2 two copies found, subset leads', c5['n_copy'] == 2 and [r['j'] for r in c5['docs'] if r['copy']] == [5, 40]
           and c5['n_copy_by_source'] == {'fineweb_edu_score4': 2} and c5['main_result'] == 'subset_without_copies'
           and c5['n_subset'] == 199, out.strip().splitlines()[-3][:200])
    rc, out = run([py, '-I', C5, '--scan'], env=cpu, cwd=A5, check=2, tag='v2 copy201 --scan refuses (output exists)')
    os.rename(A5 + '/copy201_0830.json', A5 + '/copy201_0830.keep')
    rc, out = run([py, '-I', C5, '--scan'], env=cpu, cwd=A5, check=0, tag='v2 copy201 --scan')
    c5s = json.load(open(A5 + '/copy201_0830.json'))
    expect('v2 scan agrees with the cache on 201', c5s['scan_disagrees_with_cache'] == [] and
           [r['j'] for r in c5s['docs'] if r['scan_sources']] == [5, 40])
    os.remove(A5 + '/copy201_0830.json'); os.rename(A5 + '/copy201_0830.keep', A5 + '/copy201_0830.json')
    run([py, '-I', S5, '--selftest', '22889', '--docs', '32'], env=cpu, cwd=A5, check=0, tag='v2 selftest 32')
    run([py, '-I', S5, '--ckpt', R5 + '/runs/a800x2_anneal/ckpt/step_00028612', '--name', 'step28612'], env=cpu, cwd=A5,
        check=0, tag='v2 score step28612')
    rc, out = run([py, '-I', S5, '--pair', '--describe'], env=cpu, cwd=A5, check=0, tag='v2 pair (subset)')
    p5 = json.load(open(A5 + '/pair201_0830.json'))
    sub = p5['results']['step28612']['subset']['vs_datadecide_300m']
    st5 = json.load(open(A5 + '/did201.json'))
    r35 = json.load(open(A5 + '/dd201_0140_datadecide-fwedu-300m_step45787.json'))['rows']
    o5 = [r['nll'] for r in json.load(open(A5 + '/did201_0830_step28612.json'))['rows']]
    ix = [j for j in range(201) if j not in (5, 40)]
    B = sum(r35[j]['bytes'] for j in ix)
    g = sum(o5[j] - r35[j]['dd_nll'] for j in ix) / (math.log(2) * B)
    expect('v2 main set is the 199-document subset', p5['main_set'] == 'subset' and sub['docs'] == 199 and
           abs(sub['gap_bpb'] - g) < 1e-12 and len(p5['subset_j']) == 199)

    # ---------------------------------------------------------------- real 01:40 values through --pair
    real = json.load(open(os.path.join(HERE, 'real_cols_0140.json')))
    d6 = os.path.join(W, 'real'); R6 = d6 + '/root/autodl-tmp'; A6 = R6 + '/lm05b_agents'
    if os.path.exists(d6):
        shutil.rmtree(d6)
    os.makedirs(A6)
    json.dump({'maxlen': 1024, 'eval': 4194305, 'sel_dup': list(range(4000, 4201)), 'sel_clean': real['doc'],
               'res': {'22889': {'dup': {'nll_sum': [], 'tokens': []},
                                 'clean': {'nll_sum': real['ours_nll'], 'tokens': real['ours_tokens']}}}},
              open(A6 + '/did201.json', 'w'))
    for tag, k in (('300m_step45787', 'dd3'), ('530m_step57776', 'dd5')):
        rows = [{'j': j, 'doc': real['doc'][j], 'bytes': real['bytes'][j], 'dd_nll': real[k + '_nll'][j],
                 'dd_tokens': real[k + '_tokens'][j], 'dd_cut': False, 'ours_nll': real['ours_nll'][j],
                 'ours_tokens': real['ours_tokens'][j]} for j in range(201)]
        json.dump({'rows': rows}, open(A6 + '/dd201_0140_datadecide-fwedu-%s.json' % tag, 'w'))
    docs = [{'j': j, 'doc': real['doc'][j], 'copy': False, 'sources': []} for j in range(201)]
    json.dump({'n_docs': 201, 'docs': docs, 'subset_without_copies': list(range(201))}, open(A6 + '/copy201_0830.json', 'w'))
    ckrow = [{'j': j, 'doc': real['doc'][j], 'tokens': real['ours_tokens'][j], 'bytes': real['bytes'][j],
              'nll': real['ours_nll'][j]} for j in range(201)]
    json.dump({'name': 'step28612', 'ckpt': R6 + '/runs/a800x2_anneal/ckpt/step_00028612', 'meta_step': 28612,
               'model_pt': {'sha256_16': 'real22889values'}, 'script_sha256_16': None, 'rows': ckrow},
              open(A6 + '/did201_0830_step28612.json', 'w'))
    json.dump({'selftest': {'exact': True, 'docs': 201}, 'rows': ckrow}, open(A6 + '/did201_0830_selftest22889.json', 'w'))
    sh = {'b2b71f084d1494ba': sha16(A6 + '/did201.json'),
          'dd21911984199026': sha16(A6 + '/dd201_0140_datadecide-fwedu-300m_step45787.json'),
          'b7c72fecd2a3ed95': sha16(A6 + '/dd201_0140_datadecide-fwedu-530m_step57776.json')}
    os.makedirs(os.path.join(W, 'scripts_real'), exist_ok=True)
    S6 = patch(os.path.join(SRC, 'check_0830_score201.py'), os.path.join(W, 'scripts_real', 'check_0830_score201.py'), R6, sh)
    rc, out = run([py, '-I', S6, '--pair', '--describe'], env=cpu, cwd=A6, check=0, tag='real 01:40 values through --pair')
    p6 = json.load(open(A6 + '/pair201_0830.json'))
    a = p6['results']['s1_22889']['all201']['vs_datadecide_300m']
    f32 = p6['results']['s1_22889']['first32']['vs_datadecide_300m']
    u = p6['results']['s1_22889']['all201']['vs_datadecide_530m_upper_bound']
    want = {'ref_bpb': 0.8116812831598934, 'ours_bpb': 0.8276237350015792, 'gap_bpb': 0.015942451841685683,
            'se_B_fixed': 0.0022563751752424288, 'boot95': [0.011745918547568778, 0.020025812677229436], 'docs_ours_lower': 40}
    want32 = {'ref_bpb': 0.8384198151730918, 'ours_bpb': 0.854665659987667, 'gap_bpb': 0.01624584481457519,
              'se_B_fixed': 0.004792067864415042, 'boot95': [0.006632947377327124, 0.024177551754878283], 'docs_ours_lower': 7}
    expect('real: 201 documents equal dd201_0140 300m summary bit for bit', all(a[k] == v for k, v in want.items()),
           json.dumps({k: a[k] for k in want}))
    expect('real: first 32 equal dd201_0140 300m summary bit for bit', all(f32[k] == v for k, v in want32.items()))
    expect('real: ratio se 0.00218 / 0.00466 (01:40 red team)', round(a['se_ratio'], 5) == 0.00218 and
           round(f32['se_ratio'], 5) == 0.00466, '%.7f %.7f' % (a['se_ratio'], f32['se_ratio']))
    expect('real: 530M 0.764544, gap +0.06308', u['ref_bpb'] == 0.7645437432367859 and round(u['gap_bpb'], 5) == 0.06308)
    expect('real: the criterion row (the same values) equals the 22889 row',
           p6['results']['step28612']['all201'] == p6['results']['s1_22889']['all201'] and
           p6['paired_changes_descriptive']['all201']['step28612_minus_s1_22889']['delta_bpb'] == 0)
    print('\n'.join(l for l in out.splitlines() if 's1_22889' in l or 'upper bound' in l)[:2000], flush=True)

    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print('\n%d of %d checks passed' % (n_ok, len(RESULTS)), flush=True)
    for tag, ok, det in RESULTS:
        if not ok:
            print('FAILED: %s %s' % (tag, det), flush=True)
    json.dump([{'check': t, 'ok': o, 'detail': d} for t, o, d in RESULTS], open(os.path.join(W, 'results.json'), 'w'), indent=1)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
