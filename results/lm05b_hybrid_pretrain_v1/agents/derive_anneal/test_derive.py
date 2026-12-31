#!/usr/bin/env python3
# 2026-12-30 04:30 check: container tests of mk_anneal.py and its output for the first anneal measurement check
# (N = 24000). No checkpoint exists in the container, so the measurements themselves are not run; this tests
#   1. mk_anneal.py --selftest (path-map unit tests, step arithmetic of every registered N, refusals);
#   2. determinism (two derivations into fresh directories give identical bytes, equal to out/ if given);
#   3. every generated .py parses (ast), every chain passes bash -n, every generated file's path map passes the unit tests;
#   4. execution smoke tests on synthetic tensors and logs (a copy of each script with /root/autodl-tmp rebased to a
#      test tree under _test/): qkchan2, qkchan, qkall, qkpair, gain23 (checkpoint reads through the map: stage-1 steps
#      from runs/a800x2_s1, anneal steps from runs/a800x2_anneal), heads (N = 24000 writes the A cache; N = 25000 reads
#      23000 from it; (iii) on the 22889-23000 segment descriptive, flip still listed), b095, chain C's bounded wait (it
#      stops with one line when chain A has exited without its done line), and the small-table script for N = 24000 and
#      its continuation N = 25000 (12-30 04:30 decision (2): the 22889-23000 segment never updates the saved R and lines).
# Usage: python3 test_derive.py SRC_DIR [OUT_DIR]      (writes only under this directory's _test/)
import hashlib, json, os, random, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MK = os.path.join(HERE, 'mk_anneal.py')
T = os.path.join(HERE, '_test')
SRC = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='3', MKL_NUM_THREADS='3')
ok = []


def run(cmd, cwd=None, check=True):
    r = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True)
    if check and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit('FAILED: %s (rc %d)' % (' '.join(cmd), r.returncode))
    return r


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def tree(d):
    return {f: sha(os.path.join(d, f)) for f in sorted(os.listdir(d))}


if os.path.exists(T):
    shutil.rmtree(T)
os.makedirs(T)
# ---------------------------------------------------------------- 1. selftest
r = run([sys.executable, '-B', MK, '--selftest'])
assert 'selftest ok' in r.stdout
ok.append('selftest: map unit tests, steps of N = 24000 ... 28612 (28612 -> P 27500, H 28000), refusals')
# ---------------------------------------------------------------- 2. determinism
for d in ('d1', 'd2'):
    run([sys.executable, '-B', MK, '--N', '24000', '--out', os.path.join(T, d), '--src', SRC])
t1, t2 = tree(os.path.join(T, 'd1')), tree(os.path.join(T, 'd2'))
assert t1 == t2, 'not deterministic'
if OUT:
    assert tree(OUT) == {f: h for f, h in t1.items()}, 'out/ differs from a fresh derivation'
r = run([sys.executable, '-B', MK, '--N', '24000', '--out', os.path.join(T, 'd1'), '--src', SRC], check=False)
assert r.returncode != 0 and 'exists' in (r.stdout + r.stderr), 'overwrote an existing output'
ok.append('determinism: two fresh derivations identical (%d files)%s; a second run into the same directory refuses' % (
    len(t1), ', equal to out/' if OUT else ''))
# ---------------------------------------------------------------- 3. static checks of every file
sys.path.insert(0, HERE)
import mk_anneal as M   # noqa: E402
import ast              # noqa: E402
D1 = os.path.join(T, 'd1')
npy = nsh = 0
for f in sorted(os.listdir(D1)):
    t = open(os.path.join(D1, f)).read()
    for bad in M.FORBIDDEN:
        assert bad not in t, (f, bad)
    if f.endswith('.py'):
        ast.parse(t)
        if f == 'check_a24000_b095.py':
            assert M.MAP_BEGIN not in t      # reads logs only, no checkpoint path
        else:
            assert M.map_tests(M.block_ns(t)), f
        npy += 1
    else:
        run(['bash', '-n', os.path.join(D1, f)])
        nsh += 1
    first = t.split('\n')[1 if f.endswith('.sh') else 0]
    assert first.startswith('# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000)'), (f, first)
ok.append('static: %d .py parse and (b095 aside, no path) pass the map unit tests, %d .sh pass bash -n, headers, no forbidden command text' % (npy, nsh))
# other N: derivations succeed (guards included) for every registered check, and N = 28612 uses P 27500, H 28000
for n, prev in ((25000, None), (26000, None), (26000, 24000), (28000, None), (28612, None)):
    d = os.path.join(T, 'n%d_%s' % (n, prev))
    cmd = [sys.executable, '-B', MK, '--N', str(n), '--out', d, '--src', SRC, '--stamp', 'TEST check']
    if prev:
        cmd += ['--prev', str(prev)]
    run(cmd)
    ca = open(os.path.join(d, 'check_a%d_chainA.sh' % n)).read()
    p = M.plan(n, prev)
    assert 'check_a%d_qkall.py %d %d %d ' % (n, p['P'], p['H'], n) in ca, n
t = open(os.path.join(T, 'n28612_None', 'check_a28612_chainA.sh')).read()
assert 'qkall.py 27500 28000 28612 ' in t and 'logit6.py 27500 28612 ' in t and 'diag3.py 28612 ' in t
t = open(os.path.join(T, 'n26000_24000', 'check_a26000_chainA.sh')).read()
assert 'diag3.py 25000 26000 ' in t and 'track_a24000.json' in t
ok.append('derivations for N = 25000, 26000 (also with --prev 24000, a skipped check), 28000, 28612 pass every guard; '
          '28612 runs qkall 27500 28000 28612 and logit6 27500 28612')

# ---------------------------------------------------------------- 4. execution smoke tests
import torch  # noqa: E402
ROOT = os.path.join(T, 'root')
AG = os.path.join(ROOT, 'lm05b_agents')
os.makedirs(AG)
GDN = [l for l in range(24) if l not in (3, 7, 11, 15, 19, 23)]
rng = random.Random(0)


def ckpt_path(step):
    run_ = 'a800x2_s1' if step <= 22889 else 'a800x2_anneal'
    return os.path.join(ROOT, 'runs', run_, 'ckpt', 'step_%08d' % step)


def make_ckpt(step):
    g = torch.Generator().manual_seed(step)
    sd = {}
    for l in GDN:
        sd['blocks.%d.mixer.A_log' % l] = torch.linspace(0.1, 3.0, 16) + l / 24.0   # the same at every step: no (ii) flags
    for l in (3, 7, 11, 15, 19, 23):
        sd['blocks.%d.mixer.q_norm.weight' % l] = torch.rand(256, generator=g) * (0.5 + step / 100000.0)
        sd['blocks.%d.mixer.k_norm.weight' % l] = torch.rand(256, generator=g) * 0.5
    sd['blocks.23.pre_mlp_norm.weight'] = torch.rand(64, generator=g) - 0.5
    sd['final_norm.weight'] = torch.rand(64, generator=g) - 0.5
    d = ckpt_path(step)
    os.makedirs(d)
    torch.save(sd, os.path.join(d, 'model.pt'))


for s in (7671, 20000, 21000, 22000, 22889, 23000, 23500, 24000):
    make_ckpt(s)


def rebased(name, src_dir):
    t = open(os.path.join(src_dir, name)).read().replace('/root/autodl-tmp', ROOT)
    p = os.path.join(T, 'run_' + name)
    open(p, 'w').write(t)
    return p


def py(script, args, src_dir=D1):
    return run([sys.executable, '-I', '-B', rebased(script, src_dir)] + [str(a) for a in args], cwd=AG).stdout


o = py('check_a24000_qkchan2.py', [23000, 24000])
assert o.count('23000 L') == 6 and o.count('24000 L') == 6 and 'gain bound 23000 -> 24000' in o
open(os.path.join(AG, 'qkchan2_a24000.log'), 'w').write(o)
o2 = py('check_a24000_qkchan2.py', [22000, 22889])
open(os.path.join(AG, 'qkchan2_2240.log'), 'w').write(o2)
o = py('check_a24000_qkchan.py', [23000, 24000])
assert 'per-channel max(q*k) 23000 -> 24000' in o
o = py('check_a24000_qkall.py', [23000, 23500, 24000])
assert 'components rising >5% per 1000 steps twice' in o
m = re.search(r'\(([+-][\d.]+)%, ([+-][\d.]+)%; per 1000 steps ([+-][\d.]+)%, ([+-][\d.]+)%\)', o)
if m:
    a1, a2, s1, s2 = map(float, m.groups())
    assert abs(s1 - 2 * a1) <= 0.11 and abs(s2 - 2 * a2) <= 0.11, m.groups()
o = py('check_a24000_qkpair.py', [23000, 23500, 24000])
m = re.search(r'rises ([+-][\d.]+)% \(([+-][\d.]+)% per 1000 steps\)', o)
assert m and abs(float(m.group(2)) - 2 * float(m.group(1))) <= 0.11, o[:300]
o = py('check_a24000_gain23.py', [])
assert o.startswith('23000 L23 pre_mlp_norm') and '\n24000 L23' in o
# a stage-1 step must not be read from the anneal directory and vice versa: remove one copy and expect a failure
shutil.move(os.path.join(ckpt_path(23000), 'model.pt'), os.path.join(T, 'moved.pt'))
r = run([sys.executable, '-I', '-B', rebased('check_a24000_gain23.py', D1)], cwd=AG, check=False)
assert r.returncode != 0 and 'a800x2_anneal/ckpt/step_00023000' in r.stderr
shutil.move(os.path.join(T, 'moved.pt'), os.path.join(ckpt_path(23000), 'model.pt'))
ok.append('qkchan2/qkchan/qkall/qkpair/gain23 run on synthetic tensors: 22000/22889 read from runs/a800x2_s1, '
          '23000/23500/24000 from runs/a800x2_anneal (a missing anneal file fails on the anneal path); qkall and qkpair '
          'print the 500-step rises x 2 per 1000 steps')

# chain C: chain A not running and no done line -> it stops with one line (no endless wait)
cc = rebased('check_a24000_chainC.sh', D1)
r = subprocess.run(['bash', cc], cwd=AG, env=ENV, capture_output=True, text=True, timeout=120)
assert r.returncode == 1 and 'chain A exited without its done line: chain C stops' in r.stdout, (r.returncode, r.stdout[-500:], r.stderr[-500:])
assert not os.path.exists(os.path.join(AG, 'heads_a24000.log'))
ok.append('chain C: with chain A not running and no done line it stops at once with one line (90-minute cap otherwise)')

# heads: floor_all files for the stage-1 rows and the two anneal rows
FS = M.plan(24000)['FS']
L2H1 = {22889: 0.10, 23000: 0.11, 24000: 0.145, 25000: 0.18}   # +1 point in 111 steps (x 9.01), then +3.5 points twice
L5H12 = {22889: 0.13, 23000: 0.13, 24000: 0.17, 25000: 0.171}  # flat, then +4 points: f4 on the counted 23000-24000
zero5 = {str(l): [0.0] * 16 for l in GDN}


def floor_all(s):
    fs = {str(l): [0.0] * 16 for l in GDN}
    fs['2'][1] = L2H1.get(s, 0.09)
    fs['5'][12] = L5H12.get(s, 0.12)
    json.dump({'step': s, 'sequences': 20, 'floored_share': fs, 'below_minus5_share': zero5}, open(os.path.join(AG, 'floor_all_%d.json' % s), 'w'))


for s in FS:
    floor_all(s)
o = py('check_a24000_heads.py', [])
assert 'A at 22000/22889/23000/24000: from the checkpoints except [] (from None)' in o, o[:500]
l21 = [x for x in o.split('\n') if x.startswith('L2 h1 share')][0]
l512 = [x for x in o.split('\n') if x.startswith('L5 h12 share')][0]
assert l21.endswith(' descriptive (iii)') and 'FLAG' not in l21, l21[-80:]
assert l512.endswith(' FLAG'), l512[-80:]
assert '(iii) share +3 points twice (descriptive: 111 steps across the switch; 12-30 04:30 decision (2))' in o
open(os.path.join(T, 'heads_a24000_test.log'), 'w').write(o)
assert os.path.exists(os.path.join(AG, 'heads_a24000_flags.txt')) and os.path.exists(os.path.join(AG, 'a_cache_a24000.json'))
cache = json.load(open(os.path.join(AG, 'a_cache_a24000.json')))
assert sorted(cache) == ['22000', '22889', '23000', '24000'] and len(cache['23000']) == len(GDN) - 1
want = torch.load(os.path.join(ckpt_path(23000), 'model.pt'))['blocks.5.mixer.A_log'].float().exp().tolist()
assert cache['23000']['5'] == want
flags = open(os.path.join(AG, 'heads_a24000_flags.txt')).read()
assert flags.split(',') == ['2:1', '5:12'], flags   # 2:1 only descriptive (iii): still listed, so flip runs
ok.append('heads N = 24000: FS 7671 ... 22889, 23000, 24000, AS 22000/22889/23000/24000 from the checkpoints, '
          'a_cache_a24000.json written (A of 23000 equal to the checkpoint); (iii) driven by 22889-23000 printed as '
          'descriptive, no FLAG, but listed for flip; L5 h12 flagged on the counted 23000-24000')

# heads for N = 25000: 23000 is gone from disk and comes from the cache
D25 = os.path.join(T, 'n25000_None')
make_ckpt(24500)
make_ckpt(25000)
shutil.move(ckpt_path(23000), os.path.join(T, 'gone_23000'))
floor_all(25000)
o = py('check_a25000_heads.py', [], D25)
assert 'A at 22889/23000/24000/25000: from the checkpoints except [23000] (from a_cache_a24000.json)' in o, o[:500]
l21 = [x for x in o.split('\n') if x.startswith('L2 h1 share')][0]
assert l21.endswith(' FLAG') and 'descriptive' not in l21, l21[-80:]     # 23000-24000-25000: both counted
c25 = json.load(open(os.path.join(AG, 'a_cache_a25000.json')))
assert c25['23000'] == cache['23000']
shutil.move(os.path.join(T, 'gone_23000'), ckpt_path(23000))
ok.append('heads N = 25000: A of 23000 (deleted at the 25000 save) read from a_cache_a24000.json, cache carried on; '
          '(iii) on 23000-24000-25000 counted and flagged')

# b095 on synthetic floor logs; (head, 23000, 24000): from 22889 (0.9811, 0.8021, 0.8855, 0.9232, 0.9025) h4 +0.0059,
# h11 +0.0028, h14 +0.0025 in 111 steps = +0.0532, +0.0252, +0.0225 per 1000 steps, above R 0.0475, 0.0225, 0.0185
F24 = ((0, 0.9812, 0.9830), (4, 0.8080, 0.8100), (5, 0.8880, 0.8900), (11, 0.9260, 0.9262), (14, 0.9050, 0.9052))
open(os.path.join(AG, 'floor2_a24000.log'), 'w').write(
    'layer-0 gate per token id ...\n' +
    ''.join('head %d | floored share {7671: 0.5, 23000: %.4f, 24000: %.4f} | g<-5 share {7671: 0.6}\n   flips ...\n   top-10 ...\n'
            % (h, a, b) for h, a, b in F24))
open(os.path.join(AG, 'floor_a24000.log'), 'w').write(
    'step 24000 layer-0 share of tokens (by stage-1 frequency) at the -20 floor, per head: [0.983, 0.0, 0.0, 0.0, 0.81, 0.89, 0.0, 0.0, 0.0, 0.0, 0.0, 0.926, 0.0, 0.0, 0.905, 0.0]\n')
open(os.path.join(AG, 'ab6_a24000_vars.txt'), 'w').write('floorall_h0,zero_h0,floorall_h5,zero_h5\n')
o = py('check_a24000_b095.py', [])
assert o.strip() == 'posall', o
assert 'step 24000' in open(os.path.join(AG, 'b095_a24000.txt')).read()
os.remove(os.path.join(AG, 'ab6_a24000_vars.txt'))
ok.append('b095 N = 24000: reads floor2_a24000.log / floor_a24000.log / ab6_a24000_vars.txt, h0 > 0.95 -> posall')

# small table: the 22:40 seed files and this check's logs in the scripts' formats
open(os.path.join(AG, 'floor2_2240.log'), 'w').write(''.join(
    'head %d | floored share {7671: 0.5, 22000: 0.9, 22889: %.4f} | g<-5 share {}\n' % (h, v)
    for h, v in ((0, 0.9811), (4, 0.8021), (5, 0.8855), (11, 0.9232), (14, 0.9025))))
A16 = [645.7, 1.1, 2.2, 3.3, 12.8, 26.5, 4.4, 5.5, 6.6, 7.7, 8.8, 14.7, 9.9, 1.0, 4.9, 2.0]
TOP = "[('final_norm.weight', '7.898e-02'), ('blocks.23.pre_mlp_norm.weight', '3.049e-02'), ('blocks.23.input_norm.weight', '2.646e-02')]"
open(os.path.join(AG, 'ckpt_2240.log'), 'w').write('ckpt x gdn_a_max 620.0\nlayer 0 A by head: %s\nnorm sqrt(sum v) total 1.037e-01, top3 %s\n' % (A16, TOP))
a24 = [round(v, 1) for v in torch.load(os.path.join(ckpt_path(24000), 'model.pt'))['blocks.0.mixer.A_log'].float().exp().tolist()]
open(os.path.join(AG, 'ckpt_a24000.log'), 'w').write('layer 0 A by head: %s\nnorm sqrt(sum v) total 1.100e-01, top3 %s\n' % (a24, TOP))


def ext_log(steps, base):
    s = 'extended fixed-sequence diagnostics ...\n'
    for st in steps:
        for i, d in enumerate(('en_web', 'zh_web', 'code', 'math', 'wiki')):
            mx = {k: round(base + i + (st - 22000) / 1000.0 + j, 1) for j, k in enumerate(('L03_A', 'L07_A', 'L11_A', 'L15_A', 'L19_A', 'L23_A'))}
            s += '%d %s nll 1.7000 | logz 2.10 | logit max %.1f min -9.0 | 30s\n' % (st, d, 10 + i + (st - 22000) / 500.0)
            s += '%d %s attn max_logit plain %s | doc-masked %s | head-max mean (doc) {} | p99.9 (doc) {}\n' % (st, d, mx, mx)
            s += '%d %s sink plain {} | doc-start sink {}\n%d %s decay_mean {}\n' % (st, d, st, d)
    return s


open(os.path.join(AG, 'ext_2240.log'), 'w').write(ext_log((22000, 22889), 20))
open(os.path.join(AG, 'ext_a24000.log'), 'w').write(ext_log((23000, 24000), 20))


def sink_json(steps, f):
    res = {str(st): {'%s|doc_sink' % k: [0.1 * (j + 1) + (st - 22000) / 25000.0] * 20 for j, k in enumerate(('L03_A', 'L07_A', 'L11_A', 'L15_A', 'L19_A', 'L23_A'))}
           for st in steps}
    json.dump(res, open(os.path.join(AG, f), 'w'))


sink_json((22000, 22889), 'sink20_2240.json')
sink_json((23000, 24000), 'sink20_a24000.json')


def ls_json(steps, f):
    out = {str(st): {d: {'stats': {'max': 10.0 + i + (st - 22000) / 300.0}, 'top5': [{'pos': 684, 'logit': 14.65}]}
                     for i, d in enumerate(('en_web', 'zh_web', 'code', 'math', 'wiki'))} for st in steps}
    json.dump(out, open(os.path.join(AG, f), 'w'))


ls_json((22000, 22889), 'logitsplit_2240.json')
ls_json((23000, 24000), 'logitsplit_a24000.json')
mp = os.path.join(ROOT, 'runs', 'a800x2_anneal', 'metrics.jsonl')
with open(mp, 'w') as fh:
    for st in range(22890, 24061, 10):
        fh.write(json.dumps({'step': st, 'train/loss': 2.1, 'train/grad_norm': 0.03, 'train/logz': 1.4}) + '\n')
    fh.write('{"step": 24070, "train/lo')       # a line being written
o = py('check_a24000_track.py', ['--root', ROOT])
assert 'rows [22889, 23000, 24000]' in o and 'wrote track_a24000.json' in o, o[-2000:]
tj = json.load(open(os.path.join(AG, 'track_a24000.json')))
assert [r['step'] for r in tj['rows']] == [22889, 23000, 24000]
assert tj['rows'][0]['src']['share'] == 'floor2_2240.log' and tj['rows'][1]['norm_v'] is None and tj['rows'][2]['norm_v'] == 0.11
assert abs(tj['rows'][0]['share']['0'] - 0.9811) < 1e-9 and abs(tj['rows'][2]['share']['0'] - 0.9830) < 1e-9
R0 = {'0': 0.0825, '4': 0.0475, '5': 0.0835, '11': 0.0225, '14': 0.0185}
assert tj['R'] == R0, tj['R']                                                  # the 22889-23000 rises are not saved
assert all(abs(tj['lines'][h] - (0.95 - v)) < 1e-12 for h, v in R0.items()), tj['lines']
assert tj['judgments']['watched']['descriptive']['added_this_check_only'] == [11]
assert open(os.path.join(AG, 'ab6_a24000_vars.txt')).read().strip() == 'floorall_h0,zero_h0,floorall_h5,zero_h5,floorall_h11,zero_h11'
assert 'h11: share 0.9262 reaches 0.95 - 0.0252 = 0.9248 only by the descriptive segment' in o
assert 'h4: 22889->23000 +0.0532 per 1000 steps, descriptive (111 steps across the switch; 12-30 04:30 decision (2)): not used for R or the line' in o
assert 'line recomputed' not in o
sk = [x for x in o.split('\n') if x.startswith('L')  and 'two in a row' in x]
assert len(sk) == 6 and all('needs two counted segments, descriptive only this time (True)' in x and 'FLAG' not in x for x in sk), sk
assert '(1) train/logz mean over (23700, 24000] 1.40' in o and 'met' in o
assert 'A of N from the checkpoint vs ckpt_a24000.log (one decimal): agree' in o
r = run([sys.executable, '-I', '-B', os.path.join(T, 'run_check_a24000_track.py'), '--root', ROOT], cwd=AG, check=False)
assert r.returncode != 0 and 'exists: track_a24000.json' in (r.stdout + r.stderr)
open(os.path.join(T, 'track_a24000_test.log'), 'w').write(o)
ok.append('table N = 24000: rows 22889 (22:40 files), 23000, 24000; norm n/a at P; 22889-23000 rises above R (h4, h11, '
          'h14) printed as descriptive, R and lines saved unchanged, h11 added to this check\'s set only; sinks two in a '
          'row descriptive, no FLAG; z-loss (1) from the anneal records (a half-written last line skipped); refuses to '
          'overwrite its table')

# continuation N = 25000: reads track_a24000.json and adds 25000
open(os.path.join(AG, 'floor2_a25000.log'), 'w').write(''.join(
    'head %d | floored share {7671: 0.5, 24000: %.4f, 25000: %.4f} | g<-5 share {}\n' % (h, v, v + d)
    for h, v, d in ((0, 0.9830, 0.001), (4, 0.8100, 0.06), (5, 0.8900, 0.005), (11, 0.9262, 0.0002), (14, 0.9052, 0.03))))
a25 = [round(v, 1) for v in torch.load(os.path.join(ckpt_path(25000), 'model.pt'))['blocks.0.mixer.A_log'].float().exp().tolist()]
open(os.path.join(AG, 'ckpt_a25000.log'), 'w').write('layer 0 A by head: %s\nnorm sqrt(sum v) total 1.500e-01, top3 %s\n' % (a25, TOP))
o = py('check_a24000_qkchan2.py', [24000, 25000])
open(os.path.join(AG, 'qkchan2_a25000.log'), 'w').write(o)
open(os.path.join(AG, 'ext_a25000.log'), 'w').write(ext_log((24000, 25000), 20))
sink_json((24000, 25000), 'sink20_a25000.json')
ls_json((24000, 25000), 'logitsplit_a25000.json')
o = py('check_a25000_track.py', ['--root', ROOT], D25)
assert 'rows [22889, 23000, 24000, 25000]' in o and 'P = 24000 is the previous row: largest difference of the values measured again 0.000000' in o, o[-2500:]
assert 'larger 1000-step rise +0.0600' in o and 'larger 1000-step rise +0.0300' in o
t25 = json.load(open(os.path.join(AG, 'track_a25000.json')))
assert [r['step'] for r in t25['rows']] == [22889, 23000, 24000, 25000] and abs(t25['R']['4'] - 0.06) < 1e-9
assert t25['R']['11'] == 0.0225 and abs(t25['lines']['11'] - 0.9275) < 1e-12     # h11's line is still the registered one
assert abs(t25['R']['14'] - 0.03) < 1e-9 and t25['R']['0'] == 0.0825 and t25['R']['5'] == 0.0835
assert open(os.path.join(AG, 'ab6_a25000_vars.txt')).read().strip() == 'floorall_h0,zero_h0,floorall_h5,zero_h5,floorall_h14,zero_h14'
sk = [x for x in o.split('\n') if x.startswith('L') and 'two in a row' in x]
assert len(sk) == 6 and all('two in a row True -> FLAG' in x for x in sk), sk      # 23000-24000-25000: both counted
assert '(2) norm group sqrt(sum v) 1.500e-01 at 25000 vs 1.100e-01 at 24000: +36.4% per 1000 steps (line +25%): met' in o
open(os.path.join(T, 'track_a25000_test.log'), 'w').write(o)
ok.append('table N = 25000: reads track_a24000.json, P = 24000 re-measured equal, adds 25000; h11\'s line unchanged '
          '(0.9275) although 22889-23000 was above R; counted rises recompute h4 and h14 (h14 joins the set); sinks two in a '
          'row counted and flagged; L23 condition (2) against the previous row with optim.pt')
print('\n'.join('ok  ' + x for x in ok))
print('all %d test groups passed' % len(ok))
