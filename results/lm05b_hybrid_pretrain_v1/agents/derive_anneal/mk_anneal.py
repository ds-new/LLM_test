#!/usr/bin/env python3
# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) -- the derivation script itself,
# reusable for every later anneal measurement check (N = 25000, 26000, 27000, 28000 and the last one, 28612).
# Writes, as new files in --out, the measurement scripts, the chains A-C, a launcher and the small-table script of one
# anneal measurement check N (00:55 decision, item 1; data rule of the 22:40 red team, important 1-2 and minor 9):
#   P = the newest saved step <= N - 1000 and H = the newest saved step <= N - 500 on the anneal save grid (global steps
#   divisible by 500 and the last step 28612), so P = N - 1000 and H = N - 500 for N on the 500-grid, and P = 27500,
#   H = 28000 for N = 28612 (the four kept checkpoints are then 27500, 28000, 28500, 28612).
# It reads the stage-1 check scripts (pinned by sha256 below), applies exact replacements (each asserted to hit the expected
# number of times), and checks every derived file: ast parses, the only 'a800x2_s1' literals left are wrapped by the path
# map, no stage-1 'current step' 22889 or 2240 file label is left outside the predetermined lines, the diff against its
# source is exactly the predetermined lines, the path map passes its unit tests, chains pass bash -n, and no generated
# file holds '-m lm05b.train' or 'run_train.sh'. Deterministic: the output depends only on the sources and the arguments.
# Standard library only; imports nothing from lm05b, touches no checkpoint and no GPU.
# Usage: python3 mk_anneal.py --N 24000 --out DIR [--src DIR] [--prev M] [--stamp '2026-12-30 04:30 check']
#                             [--manifest FILE]
#        python3 mk_anneal.py --selftest          (path-map unit tests and the step arithmetic for every registered N)
import argparse, ast, difflib, hashlib, json, os, re, subprocess, sys

S1_END = 22889                                     # last stage-1 step; later steps are the anneal
LAST = 28612                                       # last anneal step (5,723 steps, ends the 30.0B-token plan)
GRID = tuple(range(23000, 28501, 500)) + (LAST,)   # anneal save grid (a800x2_anneal.yaml c8ba592c3156aaba)
CHECKS = (24000, 25000, 26000, 27000, 28000, LAST)  # registered anneal measurement checks (N)
FS_S1 = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 22889)
AS_S1 = (20000, 21000, 22000, 22889)               # stage-1 A series of check_2240_heads.py
FIRST_STAMP = '2026-12-30 04:30 check'
COUNT_FROM = 23000   # 12-30 04:30 decision (2): the 22889-23000 segment (111 steps across the switch) is descriptive only
                     # for the rules scaled per 1000 steps (single-head larger rise, 'two in a row' of sinks and heads (iii))
FORBIDDEN = ('-m lm05b.' + 'train', 'run_' + 'train.sh')

SRC_SHA = {
    'check_1340_ckpt.py': 'e6b861edfe5c950c', 'check_0940_floor.py': '0be43fb5b32202fd',
    'check_1750_wq.py': '85ca435a40a121bd', 'check_2155_qkchan2.py': '57a9ac3e0e177e11',
    'check_2155_qkchan.py': '65bc6c8c2123860b', 'check_2240_gain23.py': 'dd785a87ade84b1a',
    'check_2240_qkall.py': 'd442a1313348426e', 'check_0200_floor2.py': '2cbbb13eb0683de4',
    'check_1750_ext_diag.py': '0e5c35b5bcfae157', 'check_2155_diag3.py': '8f327b96c6680623',
    'check_2240_sink20.py': 'c34711642f1ee63d', 'check_0850_logit6.py': 'c6fc93d37bcfd3a1',
    'check_0200_l23.py': '849c484ec2fd8f42', 'check_0640_qkpair.py': 'b10fb09fb82e2d53',
    'check_2155_ablate3.py': 'a1b4be3f44ed6b16', 'check_1415_ablate4.py': '59549304472ffcaa',
    'check_0200_ablate5.py': '56bb3e7fc80a850f', 'check_0200_swap.py': '45865e0ca417d259',
    'check_2240_heads.py': '7ecf34425cddd9c1', 'check_1010_flip.py': '880ca767e438d621',
    'check_0600_ablate6.py': '32ecc634b5ca584f', 'check_2240_b095.py': '123cef8a16e24ecf',
    'check_2240_logitsplit.py': 'e318f061c6b1706b',
    # reused unchanged by the chains (no checkpoint path, no label): checked so that the chains call the reviewed files
    'check_0200_extsum.py': 'e7f0ef19e12ff460', 'check_0235_cfpos.py': 'a20f00a14ca8ee45',
    # the 22:40 chains the anneal chains follow (read for the guard below, not copied)
    'check_2240_chainA.sh': '60ffbbadeb0b2260', 'check_2240_chainB.sh': '8d587c68ed7a8e9f',
    'check_2240_chainC.sh': 'e4aaf7e248aa3580',
}

MAP_BEGIN = '# >>> checkpoint path map (mk_anneal.py)'
MAP_END = '# <<< checkpoint path map'
MAP_BLOCK = [
    MAP_BEGIN,
    "# Steps <= 22889 are stage 1 (runs/a800x2_s1), later steps the anneal (runs/a800x2_anneal, same model config and",
    "# checkpoint format); '%' on the wrapped path literal picks the directory by the step it formats.",
    'class _CkptPath(str):',
    '    def __mod__(self, arg):',
    '        path = str.__mod__(self, arg)',
    '        step = int(arg[0] if isinstance(arg, tuple) else arg)',
    '        if step <= 22889:',
    '            return path',
    "        assert path.count('/runs/a800x2_s1/') == 1, path",
    "        return path.replace('/runs/a800x2_s1/', '/runs/a800x2_anneal/')",
    MAP_END,
]


def sha16(data):
    return hashlib.sha256(data).hexdigest()[:16]


# ----------------------------------------------------------------------------------------------------------- steps
def plan(N, prev=None):
    """Steps of the anneal measurement check N; refuses anything off the registered grid."""
    if N not in GRID or N < CHECKS[0]:
        raise SystemExit('N = %d: not an anneal save step >= %d (grid %s)' % (N, CHECKS[0], GRID))
    i = GRID.index(N)
    P = max(g for g in GRID if g <= N - 1000)
    H = max(g for g in GRID if g <= N - 500)
    kept = GRID[max(0, i - 3):i + 1]               # keep_last_ckpts 4: what is on disk right after N's save
    assert P in kept and H in kept and P < H < N, (N, P, H, kept)
    if prev is None:
        if N not in CHECKS:
            raise SystemExit('N = %d is not a registered check %s: give --prev (the previous check\'s N)' % (N, CHECKS))
        prev = S1_END if N == CHECKS[0] else CHECKS[CHECKS.index(N) - 1]
    if prev != S1_END and prev not in CHECKS:
        raise SystemExit('--prev %d: neither the stage-1 end (22889) nor a registered check %s' % (prev, CHECKS))
    if not (prev < N and (prev == S1_END or prev >= CHECKS[0])):
        raise SystemExit('--prev %d must be an earlier check than N = %d' % (prev, N))
    if prev == S1_END and N != CHECKS[0]:
        raise SystemExit('the check after the stage-1 end is N = 24000 (its P = 23000 is the first row)')
    # rows of the small table before this check (regular cadence up to prev; the table script verifies this at run time)
    rows_prev = [S1_END] if prev == S1_END else [S1_END, 23000] + [c for c in CHECKS if c <= prev]
    new = ([P] if P > prev else []) + [N]
    rows = rows_prev + new
    series_a = list(AS_S1) + [r for r in rows if r > S1_END]
    AS = tuple(series_a[-4:])
    cached = tuple(s for s in AS if s > S1_END and s not in kept)
    FS = FS_S1 + tuple(r for r in rows if r > S1_END)
    label = 'a%d' % N
    plabel = '2240' if prev == S1_END else 'a%d' % prev
    if cached:
        assert prev > S1_END
    return dict(N=N, P=P, H=H, kept=kept, prev=prev, rows=tuple(rows), new=tuple(new), AS=AS, FS=FS,
                cached=cached, L=label, PL=plabel, diag3=tuple(new),
                first=(N == CHECKS[0]))


# ------------------------------------------------------------------------------------------------------ edit engine
class Edit:
    """Line-wise exact edits of one source; records what the diff against the source must be."""

    def __init__(self, name, text):
        assert not text.endswith('\n\n'), name
        self.name = name
        self.orig = text.split('\n')
        self.cur = list(self.orig)
        self.touched = set()
        self.ins = {}

    def sub(self, old, new, count=1):
        assert '\n' not in old and old != new, (self.name, old)
        hits = [(i, l.count(old)) for i, l in enumerate(self.cur) if old in l]
        total = sum(c for _, c in hits)
        assert total == count, '%s: %r hit %d times, expected %d' % (self.name, old, total, count)
        for i, _ in hits:
            self.cur[i] = self.cur[i].replace(old, new)
            self.touched.add(i)

    def line(self, old, new):
        idx = [i for i, l in enumerate(self.cur) if l == old]
        assert len(idx) == 1, '%s: line %r found %d times' % (self.name, old, len(idx))
        assert old != new
        self.cur[idx[0]] = new
        self.touched.add(idx[0])

    def insert_after(self, anchor, new_lines):
        idx = [i for i, l in enumerate(self.cur) if l == anchor]
        assert len(idx) == 1, '%s: anchor %r found %d times' % (self.name, anchor, len(idx))
        self.ins.setdefault(idx[0], []).extend(new_lines)

    def prepend(self, new_lines, after_shebang=False):
        self.ins.setdefault(0 if after_shebang else -1, []).extend(new_lines)

    def text(self):
        out = list(self.ins.get(-1, []))
        for i, l in enumerate(self.cur):
            out.append(l)
            out.extend(self.ins.get(i, []))
        return '\n'.join(out)

    def expected(self):
        removed = sorted(self.orig[i] for i in self.touched)
        added = sorted([l for v in self.ins.values() for l in v] + [self.cur[i] for i in self.touched])
        return removed, added


def diff_lines(a, b):
    rem, add = [], []
    d = list(difflib.unified_diff(a.split('\n'), b.split('\n'), lineterm='', n=0))
    for l in d[2:]:
        if l.startswith('@@'):
            continue
        assert l[:1] in '+-', l
        (rem if l[0] == '-' else add).append(l[1:])
    return sorted(rem), sorted(add)


# ------------------------------------------------------------------------------------------------------ the checks
def map_tests(ns):
    """Unit tests of the path map; ns holds _CkptPath (exec'd from a generated file or from MAP_BLOCK)."""
    K = ns['_CkptPath']
    d = K('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/')
    m = K('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt')
    r = K('/runs/a800x2_s1/ckpt/step_%08d/model.pt')
    s1 = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'
    an = '/root/autodl-tmp/runs/a800x2_anneal/ckpt/step_%08d/model.pt'
    assert m % 22889 == s1 % 22889 and type(m % 22889) is str          # int, stage-1 end -> s1
    assert m % 23000 == an % 23000 and type(m % 23000) is str          # int, first anneal save -> anneal
    assert m % (22889,) == s1 % 22889 and m % (23000,) == an % 23000   # tuple arguments
    assert m % 7671 == s1 % 7671 and m % 22000 == s1 % 22000           # stage-1 references
    assert m % 24000 == an % 24000 and m % LAST == an % LAST and m % (27500,) == an % 27500
    assert m % 22890 == an % 22890 and m % 23000.0 == an % 23000       # first anneal step; an int-valued float
    for bad in ('23000', '22889', ('23000',)):                          # str arguments fail as with the plain literal
        e1 = e2 = None
        try:
            m % bad
        except Exception as e:
            e1 = (type(e), str(e))
        try:
            s1 % bad
        except Exception as e:
            e2 = (type(e), str(e))
        assert e1 is not None and e1 == e2, (bad, e1, e2)
    assert d % 24000 == '/root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/'
    assert (d % 24000) + 'optim.pt' == '/root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/optim.pt'
    assert d % 22000 + 'model.pt' == '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022000/model.pt'
    R = '/root/autodl-tmp'
    assert R + r % 23000 == an % 23000 and R + r % 7671 == s1 % 7671   # 'R + literal % step' as in the floor scripts
    assert K('x/runs/a800x2_s1/step_%d') % 5 == 'x/runs/a800x2_s1/step_5'
    refused = False
    try:
        K('/runs/a800x2_s1/x/runs/a800x2_s1/%d') % 23000               # an ambiguous path is refused, not guessed
    except AssertionError:
        refused = True
    assert refused, 'ambiguous path accepted'
    assert isinstance(d, str) and d == '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/'
    return True


def block_ns(text):
    lines = text.split('\n')
    i0 = lines.index(MAP_BEGIN)
    i1 = lines.index(MAP_END)
    assert lines[i0:i1 + 1] == MAP_BLOCK, 'map block differs'
    ns = {}
    exec('\n'.join(lines[i0:i1 + 1]), ns)
    return ns


def check_py(name, text, wrapped, allow):
    """ast, wrapped literals, labels; 'allow' = code lines that may hold 22889 or 2240."""
    tree = ast.parse(text, filename=name)
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == '_CkptPath']
    assert len(classes) == (1 if wrapped else 0), name
    inside = set()
    for c in classes:
        inside.update(id(n) for n in ast.walk(c))
    parents = {}
    for p in ast.walk(tree):
        for ch in ast.iter_child_nodes(p):
            parents[id(ch)] = p
    n_wrapped = 0
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and 'a800x2_s1' in n.value and id(n) not in inside:
            p = parents.get(id(n))
            ok = (isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id == '_CkptPath'
                  and len(p.args) == 1 and p.args[0] is n)
            assert ok, '%s: unmapped a800x2_s1 literal %r' % (name, n.value)
            n_wrapped += 1
    assert n_wrapped == wrapped, (name, n_wrapped, wrapped)
    lines = text.split('\n')
    if wrapped:
        i0, i1 = lines.index(MAP_BEGIN), lines.index(MAP_END)
        lines = lines[:i0] + lines[i1 + 1:]
    code = [l for l in lines if not l.lstrip().startswith('#')]
    bad = [l for l in code if ('22889' in l or '2240' in l) and l not in allow]
    assert not bad, '%s: stage-1 step or label left: %r' % (name, bad)
    missing = [l for l in allow if l not in code]
    assert not missing, '%s: allowed lines not found %r' % (name, missing)
    if wrapped:
        assert map_tests(block_ns(text))


def check_sh(name, text, allow):
    lines = text.split('\n')
    assert lines[0] == '#!/bin/bash', name
    bad = [l for l in lines if ('22889' in l or '2240' in l) and l not in allow and not l.startswith('#')]
    assert not bad, '%s: stage-1 step or label left: %r' % (name, bad)
    assert '@@' not in text, name
    r = subprocess.run(['bash', '-n'], input=text.encode(), capture_output=True)
    assert r.returncode == 0, (name, r.stderr.decode())


# ------------------------------------------------------------------------------------------------------ derivations
WRAP = {   # source -> the checkpoint path literals (with their quotes) and how often each occurs
    'check_1340_ckpt.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/'", 1)],
    'check_0940_floor.py': [("'/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_1750_wq.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_2155_qkchan2.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_2155_qkchan.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_2240_gain23.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_2240_qkall.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_0200_floor2.py': [("'/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_1750_ext_diag.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_2155_diag3.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_2240_sink20.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_0850_logit6.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_0200_l23.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_0640_qkpair.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_2155_ablate3.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_1415_ablate4.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_0200_ablate5.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_0200_swap.py': [("'/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_2240_heads.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_1010_flip.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_0600_ablate6.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
    'check_2240_b095.py': [],
    'check_2240_logitsplit.py': [("'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'", 1)],
}
OUTNAME = {   # source -> item name of the derived file check_a<N>_<item>.py
    'check_1340_ckpt.py': 'ckpt', 'check_0940_floor.py': 'floor', 'check_1750_wq.py': 'wq',
    'check_2155_qkchan2.py': 'qkchan2', 'check_2155_qkchan.py': 'qkchan', 'check_2240_gain23.py': 'gain23',
    'check_2240_qkall.py': 'qkall', 'check_0200_floor2.py': 'floor2', 'check_1750_ext_diag.py': 'ext_diag',
    'check_2155_diag3.py': 'diag3', 'check_2240_sink20.py': 'sink20', 'check_0850_logit6.py': 'logit6',
    'check_0200_l23.py': 'l23', 'check_0640_qkpair.py': 'qkpair', 'check_2155_ablate3.py': 'ablate3',
    'check_1415_ablate4.py': 'ablate4', 'check_0200_ablate5.py': 'ablate5', 'check_0200_swap.py': 'swap',
    'check_2240_heads.py': 'heads', 'check_1010_flip.py': 'flip', 'check_0600_ablate6.py': 'ablate6',
    'check_2240_b095.py': 'b095', 'check_2240_logitsplit.py': 'logitsplit',
}


def header_lines(pl, src, sha, what):
    if pl['first']:
        head = '# %s: derived for the first anneal measurement check (N = %d)' % (pl['stamp'], pl['N'])
    else:
        head = '# %s: derived for the anneal measurement check N = %d' % (pl['stamp'], pl['N'])
    return [head + ' by mk_anneal.py from %s (sha256 %s).' % (src, sha),
            '# Changed lines: %s; every other line is the source\'s.' % what]


def derive_py(pl, src, text):
    N, P, H, L = pl['N'], pl['P'], pl['H'], pl['L']
    e = Edit(src, text)
    allow = []
    what = []
    for lit, cnt in WRAP[src]:
        e.sub(lit, '_CkptPath(%s)' % lit, cnt)
    if WRAP[src]:
        what.append('the checkpoint path literal wrapped by the path map')
    if src == 'check_2240_gain23.py':
        e.line('for s in (22000, 22889):', 'for s in (%d, %d):' % (P, N))
        what.append('the two steps (P, N)')
    elif src == 'check_2240_qkall.py':
        e.line('# in both intervals (03:10 decision, item 4; the 889-step scaling of 17:05 and of the 19:00 decision); the printed rises are raw.',
               '# in both intervals (03:10 decision, item 4; the 889-step scaling of 17:05 and of the 19:00 decision); the printed rises are raw, then per 1000 steps.')
        e.sub("print('   %s %.3f -> %.3f -> %.3f (%+.1f%%, %+.1f%%) share of bound %.2f' % (name(i), va[i], vb[i], vc[i], 100 * r1[i], 100 * r2[i], vc[i] / top), flush=True)",
              "print('   %s %.3f -> %.3f -> %.3f (%+.1f%%, %+.1f%%; per 1000 steps %+.1f%%, %+.1f%%) share of bound %.2f' % (name(i), va[i], vb[i], vc[i], 100 * r1[i], 100 * r2[i], 100 * r1[i] * 1000 / (b - a), 100 * r2[i] * 1000 / (c - b), vc[i] / top), flush=True)")
        what.append('the component rises also printed per 1000 steps (00:55 item 1) and its comment')
    elif src == 'check_0640_qkpair.py':
        e.sub("', '.join('%+.1f%%' % (100 * (b / a - 1)) for a, b in zip(v, v[1:]))",
              "', '.join('%+.1f%% (%+.1f%% per 1000 steps)' % (100 * (b / a - 1), 100 * (b / a - 1) * 1000 / (t - u)) for a, b, u, t in zip(v, v[1:], STEPS, STEPS[1:]))")
        what.append('the rises also printed per 1000 steps (00:55 item 1)')
    elif src == 'check_2240_sink20.py':
        e.sub("'/root/autodl-tmp/lm05b_agents/sink20_2240.json'", "'/root/autodl-tmp/lm05b_agents/sink20_%s.json'" % L)
        what.append('the output name sink20_%s.json' % L)
    elif src == 'check_2240_logitsplit.py':
        e.sub("'/root/autodl-tmp/lm05b_agents/logitsplit_2240.json'", "'/root/autodl-tmp/lm05b_agents/logitsplit_%s.json'" % L)
        e.sub('Usage: python3 check_2240_logitsplit.py 22000 22889', 'Usage: python3 check_%s_logitsplit.py %d %d' % (L, P, N))
        what.append('the output name logitsplit_%s.json and the usage comment' % L)
    elif src == 'check_2240_b095.py':
        e.sub('# 2026-12-29 stage-1 end check: the conditional step', '# anneal check N = %d: the conditional step' % N)
        e.sub('# the step-22889 layer-0 floored shares', '# the step-%d layer-0 floored shares' % N)
        e.line('S, WATCH = 22889, (0, 4, 5, 11, 14)', 'S, WATCH = %d, (0, 4, 5, 11, 14)' % N)
        e.sub('2240', L, 12)
        what.append('S = N and the twelve 2240 labels -> %s (floor2/floor logs, ab6 vars, b095 file)' % L)
    elif src == 'check_2240_heads.py':
        FS, AS, cached = pl['FS'], pl['AS'], pl['cached']
        acin = ("'a_cache_%s.json'" % pl['PL']) if cached else 'None'
        e.line('FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 22889)',
               'FS = (%s)' % ', '.join(map(str, FS)))
        e.line('AS = (20000, 21000, 22000, 22889)', 'AS = (%s)' % ', '.join(map(str, AS)))
        e.insert_after('A = {}', [
            '# anneal (00:55 item 1): A at an AS step whose checkpoint was deleted (keep_last 4) comes from the previous',
            "# check's cache; every step's A is cached for the next check in a_cache_%s.json" % L,
            'ACACHE, CACHED = %s, %s' % (acin, repr(tuple(cached))),
            'for s in CACHED:',
            '    A.update({(s, int(l)): v for l, v in json.load(open(D + ACACHE))[str(s)].items()})'])
        e.insert_after('for s in AS:', ['    if s in CACHED:', '        continue'])
        e.line("print('A at 20000/21000/22000/22889 from the checkpoints (%d layer reads)' % nl)",
               "print('A at %s: from the checkpoints except %%s (from %%s) (%%d layer reads)' %% (list(CACHED), ACACHE, nl))" % '/'.join(map(str, AS)))
        e.insert_after("print('A at %s: from the checkpoints except %%s (from %%s) (%%d layer reads)' %% (list(CACHED), ACACHE, nl))" % '/'.join(map(str, AS)),
                       ["json.dump({str(s): {str(l): A[(t, l)] for (t, l) in A if t == s} for s in AS}, open(D + 'a_cache_%s.json', 'w'))" % L])
        e.sub('layers = sorted({l for (s, l) in A if s == 22889})', 'layers = sorted({l for (s, l) in A if s == %d})' % N)
        e.sub('    g0, g1 = b5(7671, l, h), b5(22889, l, h)', '    g0, g1 = b5(7671, l, h), b5(%d, l, h)' % N)
        e.line('    f3 = (s[-2] - s[-3] >= 0.03) and ((s[-1] - s[-2]) * 1000 / 889 >= 0.03)',
               '    f3 = ((s[-2] - s[-3]) * 1000 / (FS[-2] - FS[-3]) >= 0.03) and ((s[-1] - s[-2]) * 1000 / (FS[-1] - FS[-2]) >= 0.03)')
        e.insert_after('    f3 = ((s[-2] - s[-3]) * 1000 / (FS[-2] - FS[-3]) >= 0.03) and ((s[-1] - s[-2]) * 1000 / (FS[-1] - FS[-2]) >= 0.03)',
                       ['    f3d = f3 and FS[-3] < %d   # 12-30 04:30 decision (2): a (iii) segment starting before %d is descriptive only; flip still runs' % (COUNT_FROM, COUNT_FROM)])
        e.sub("('(iii) share +3 points twice', f3)",
              "('(iii) share +3 points twice' + (' (descriptive: %d steps across the switch; 12-30 04:30 decision (2))' % (FS[-2] - FS[-3]) if f3d else ''), f3)")
        e.sub("' FLAG' if (f1 or f2 or f3 or f4) else ''))",
              "' FLAG' if (f1 or f2 or (f3 and not f3d) or f4) else (' descriptive (iii)' if f3d else '')))")
        e.line('    f4 = (l, h) == (5, 12) and (s[-1] - s[-2]) * 1000 / 889 >= 0.03',
               '    f4 = (l, h) == (5, 12) and (s[-1] - s[-2]) * 1000 / (FS[-1] - FS[-2]) >= 0.03')
        old57 = "        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f 20000 %.4f 21000 %.4f 22000 %.4f 22889 %.4f | g<-5 7671 %s 22000 %s 22889 %s | A 20000/21000/22000/22889 %s (%+.1f%%)%s' % ("
        new57 = "        print('L%%d h%%d share %s | g<-5 7671 %%s %d %%s %d %%s | A %s %%s (%%+.1f%%%%)%%s' %% (" % (
            ' '.join('%d %%.4f' % s for s in FS), FS[-2], N, '/'.join(map(str, AS)))
        e.line(old57, new57)
        e.sub('fmt(b5(22000, l, h))', 'fmt(b5(%d, l, h))' % FS[-2])
        e.sub('if sh(22889, l, h) > sh(7671, l, h) + 0.05]', 'if sh(%d, l, h) > sh(7671, l, h) + 0.05]' % N)
        e.sub('and sh(22889, l, h) > 0.01])', 'and sh(%d, l, h) > 0.01])' % N)
        e.line("print('heads with any floored position at 22889:', sum(1 for t in allheads if sh(22889, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(22889, *t) > 0.01))",
               "print('heads with any floored position at %d:', sum(1 for t in allheads if sh(%d, *t) > 0), '| above 1%%:', sum(1 for t in allheads if sh(%d, *t) > 0.01))" % (N, N, N))
        e.line("print('largest A outside layer 0 at 22889:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(22889, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])",
               "print('largest A outside layer 0 at %d:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(%d, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])" % (N, N))
        e.sub("open(D + 'heads_2240_flags.txt', 'w')", "open(D + 'heads_%s_flags.txt', 'w')" % L)
        allow = ['FS = (%s)' % ', '.join(map(str, FS)), new57]
        if S1_END in AS:
            allow.append('AS = (%s)' % ', '.join(map(str, AS)))
            allow.append("print('A at %s: from the checkpoints except %%s (from %%s) (%%d layer reads)' %% (list(CACHED), ACACHE, nl))" % '/'.join(map(str, AS)))
        what.append('FS and AS with the anneal rows, the A cache, N as the current step, (iii) scaled by the row spacing '
                    'and descriptive on a segment starting before %d (12-30 04:30 decision (2)), labels and heads_%s_flags.txt'
                    % (COUNT_FROM, L))
    hdr = header_lines(pl, src, SRC_SHA[src], '; '.join(what))
    e.prepend(hdr + (MAP_BLOCK if WRAP[src] else []))
    out = e.text()
    assert diff_lines(text, out) == e.expected(), '%s: the diff is not the predetermined lines' % src
    check_py(src, out, sum(c for _, c in WRAP[src]), allow)
    return out


# --------------------------------------------------------------------------------------------- small-table script
TRACK = r'''@@HEADER@@
# Small table of the anneal measurement checks (00:55 decision, item 1): one row per measured checkpoint holding the five
# watched layer-0 heads' floored shares (floor2, four decimals) and A, every attention layer's doc_sink (sink20, mean of
# the 20 sequences), the norm group's AdamW sqrt(sum v) (ckpt; only the newest checkpoint has optim.pt, so P has none),
# the QK layer bounds (qkchan2) and the fixed-sequence maxima (ext_diag: attention max logit per layer and the positive
# output logit on the 5 sequences; logitsplit's two-decimal maxima alongside). The first check (N = 24000) starts from
# 22889 (stage 1's KEEP, values from the 22:40 outputs) and 23000 (P); a later check reads the previous check's
# track_<label>.json and adds its rows. 'Two in a row', 'three rises' and the single-head 'larger 1000-step rise' are
# judged on adjacent rows, each rise scaled per 1000 steps (17:05) when the spacing is not 1000; a segment starting before
# 23000 (22889-23000, 111 steps across the switch) is printed but descriptive only for those scaled rules (12-30 04:30
# decision (2)): it does not update the single-head R and lines saved in the table, a single-head baseline it alone
# would add runs for this check only, and 'two in a row' needs two segments starting at or after 23000. heads (ii) is
# not scaled and is judged as before in check_<label>_heads.py. Measurement only; it also prints the z-loss conditions and the L23 pre_mlp_norm conditions (both measurement only in the anneal) and writes
# the single-head baseline set ab6_<label>_vars.txt for chain C unless that file already exists (then it is compared).
# Read-only apart from track_<label>.json/.tsv and that vars file; reads A_log of P and N (mmap); no lm05b import.
@@MAP@@
import argparse, ast, json, os, re, sys
N, P, H = @@N@@, @@P@@, @@H@@
L, PL, PR = '@@L@@', '@@PL@@', @@PR@@     # this check's label, the previous check's label and N
ROWS = @@ROWS@@                         # the table's rows after this check
NEW = @@NEW@@                           # rows this check adds
WATCH = (0, 4, 5, 11, 14)
ATT = ('L03_A', 'L07_A', 'L11_A', 'L15_A', 'L19_A', 'L23_A')
R_SEED = {0: 0.0825, 4: 0.0475, 5: 0.0835, 11: 0.0225, 14: 0.0185}   # largest 1000-step rises behind the 00:50 lines (0.95 - R), unchanged at 22:40
KEEP_AB6 = (0, 5)                       # h0 (above 0.95) and h5 (21:10 item 4: kept even below its line) stay in the set
COUNT_FROM = 23000                      # 12-30 04:30 decision (2): segments starting before 23000 are descriptive only
DESC = 'descriptive (%d steps across the switch; 12-30 04:30 decision (2))'
ap = argparse.ArgumentParser(description='small table of the anneal measurement checks (read-only)')
ap.add_argument('--root', default='/root/autodl-tmp', help='data root (a test tree in the container)')
R = ap.parse_args().root
D = R + '/lm05b_agents/'
for f in ('track_%s.json' % L, 'track_%s.tsv' % L):
    if os.path.exists(D + f):
        sys.exit('exists: ' + f)


def lines(f):
    return open(D + f, encoding='utf-8').read().splitlines()


def floor2(f):          # head -> {step: floored share}, four decimals (check_0200_floor2.py)
    out = {}
    for l in lines(f):
        m = re.match(r'^head (\d+) \| floored share \{([^}]*)\}', l)
        if m and int(m.group(1)) in WATCH:
            out[int(m.group(1))] = ast.literal_eval('{' + m.group(2) + '}')
    assert set(out) == set(WATCH), (f, sorted(out))
    return out


def ckpt(f):            # layer-0 A by head (one decimal), the norm group's sqrt(sum v) and its top 3 (check_1340_ckpt.py)
    A = norm = top = None
    for l in lines(f):
        m = re.match(r'^layer 0 A by head: (\[.*\])$', l)
        if m:
            A = ast.literal_eval(m.group(1))
        m = re.match(r'^norm sqrt\(sum v\) total ([0-9.e+-]+), top3 (\[.*\])$', l)
        if m:
            norm, top = float(m.group(1)), {str(k): float(v) for k, v in ast.literal_eval(m.group(2))}
    return A, norm, top


def qkchan2(f):         # step -> layer -> bound = max(rotary pair bound, non-rotary max), three decimals
    out = {}
    for l in lines(f):
        m = re.match(r'^(\d+) L(\d\d) rotary pair bound ([\d.]+) \(pair \d+/\d+\) \| non-rotary max ([\d.]+) \(ch \d+\)', l)
        if m:
            out.setdefault(int(m.group(1)), {})['L%s_A' % m.group(2)] = max(float(m.group(3)), float(m.group(4)))
    return out


def ext(f):             # step -> domain -> positive output logit max and plain attention max logit per layer (one decimal)
    out = {}
    for l in lines(f):
        m = re.match(r'^(\d+) (\w+) nll [\d.]+ \| logz [\d.]+ \| logit max ([\d.-]+) min', l)
        if m:
            out.setdefault(int(m.group(1)), {}).setdefault(m.group(2), {})['out'] = float(m.group(3))
        m = re.match(r'^(\d+) (\w+) attn max_logit plain (\{.*?\}) \| doc-masked', l)
        if m:
            out.setdefault(int(m.group(1)), {}).setdefault(m.group(2), {})['attn'] = ast.literal_eval(m.group(3))
    return out


def sink20(f, step):    # layer -> doc_sink, mean of the 20 sequences (NaN skipped as np.nanmean in the script)
    r = json.load(open(D + f))[str(step)]
    out = {}
    for k, v in r.items():
        lay, suf = k.split('|')
        if suf == 'doc_sink':
            x = [y for y in v if y == y]
            out[lay] = sum(x) / len(x) if x else None
    return out


def logitsplit(f, step):    # domain -> max output logit (two decimals) and the math sequence's top position
    r = json.load(open(D + f))[str(step)]
    return {d: v['stats']['max'] for d, v in r.items()}, r['math']['top5'][0]


def a_layer0(step):     # exp(A_log) of layer 0 by head, from the checkpoint (mmap, weights only)
    import torch
    sd = torch.load(R + _CkptPath('/runs/a800x2_s1/ckpt/step_%08d/model.pt') % step, map_location='cpu', weights_only=True, mmap=True)
    a = sd['blocks.0.mixer.A_log'].float().exp().tolist()
    del sd
    return a


def row(step, f2, f2n, Avals, Asrc, sk, skn, norm, normsrc, qk, qkn, ex, exn, ls, lsn):
    e = ex[step]
    return {'step': step,
            'share': {str(h): f2[h][step] for h in WATCH},
            'A': {str(h): Avals[h] for h in WATCH},
            'doc_sink': {k: sk[k] for k in ATT},
            'norm_v': norm,
            'qk_bound': {k: qk[step][k] for k in ATT},
            'attn_max': {k: max(e[d]['attn'][k] for d in e) for k in ATT},
            'attn_dom': {d: {k: e[d]['attn'][k] for k in ATT} for d in sorted(e)},
            'out_max': max(e[d]['out'] for d in e),
            'out_dom': {d: e[d]['out'] for d in sorted(e)},
            'logitsplit_max': ls[0], 'math_top1': ls[1],
            'src': {'share': f2n, 'A': Asrc, 'doc_sink': skn, 'norm_v': normsrc, 'qk_bound': qkn,
                    'attn_max/out_max': exn, 'logitsplit': lsn}}


# ---------------------------------------------------------------------------------------------- rows
if PL == '2240':      # first anneal check: the 22889 row from the 22:40 outputs, then the R seed of 00:50
    A0, n0, _ = ckpt('ckpt_2240.log')
    prev = {'rows': [row(22889, floor2('floor2_2240.log'), 'floor2_2240.log', A0, 'ckpt_2240.log (one decimal)',
                         sink20('sink20_2240.json', 22889), 'sink20_2240.json', n0, 'ckpt_2240.log',
                         qkchan2('qkchan2_2240.log'), 'qkchan2_2240.log', ext('ext_2240.log'), 'ext_2240.log',
                         logitsplit('logitsplit_2240.json', 22889), 'logitsplit_2240.json')],
            'R': {str(h): R_SEED[h] for h in WATCH}}
else:
    prev = json.load(open(D + 'track_%s.json' % PL))
got = [r['step'] for r in prev['rows']]
assert got == list(ROWS[:len(ROWS) - len(NEW)]), 'previous table rows %s, expected %s' % (got, ROWS[:len(ROWS) - len(NEW)])
F2, QK, EX = floor2('floor2_%s.log' % L), qkchan2('qkchan2_%s.log' % L), ext('ext_%s.log' % L)
AN, NORM, TOP = ckpt('ckpt_%s.log' % L)
TOP = TOP or {}
fresh = {}
for s in sorted({P, N}):
    a = a_layer0(s)
    fresh[s] = row(s, F2, 'floor2_%s.log' % L, a, 'checkpoint %d A_log' % s, sink20('sink20_%s.json' % L, s),
                   'sink20_%s.json' % L, NORM if s == N else None,
                   'ckpt_%s.log' % L if s == N else 'n/a (only the newest checkpoint keeps optim.pt)',
                   QK, 'qkchan2_%s.log' % L, EX, 'ext_%s.log' % L, logitsplit('logitsplit_%s.json' % L, s),
                   'logitsplit_%s.json' % L)
print('A of N from the checkpoint vs ckpt_%s.log (one decimal):' % L, 'n/a (no A line in the log)' if AN is None else
      ('agree' if all(abs(fresh[N]['A'][str(h)] - AN[h]) <= 0.051 for h in WATCH) else 'DIFFER %s %s' % (fresh[N]['A'], [AN[h] for h in WATCH])))
if NORM is None:
    print('ckpt_%s.log has no norm-group line (optim.pt of N missing?): norm_v n/a' % L)
last = prev['rows'][-1]
if P == last['step']:     # P is the previous check's N: the same checkpoint measured again
    dd = max([abs(fresh[P]['share'][k] - last['share'][k]) for k in last['share']] +
             [abs(fresh[P][q][k] - last[q][k]) for q in ('doc_sink', 'qk_bound', 'attn_max') for k in ATT] +
             [abs(fresh[P]['out_max'] - last['out_max'])])
    print('P = %d is the previous row: largest difference of the values measured again %.6f (expected 0 up to print rounding)' % (P, dd))
elif P not in NEW:
    print('P = %d is not a row (rows %s): used only by the scripts that compare (P, N) or (P, H, N)' % (P, list(ROWS)))
rows = prev['rows'] + [fresh[s] for s in NEW]
assert [r['step'] for r in rows] == list(ROWS)
Rst = {int(k): v for k, v in prev['R'].items()}


def rises(get):         # adjacent-row rises per 1000 steps; None where a value is missing
    out = []
    for a, b in zip(rows, rows[1:]):
        x, y = get(a), get(b)
        out.append(None if x is None or y is None else (y - x) * 1000.0 / (b['step'] - a['step']))
    return out


def fmt(v, f='%.4f'):
    return 'n/a' if v is None else f % v


def show(r, f='%.4f'):  # rises with their segments; a segment starting before COUNT_FROM is marked descriptive
    return ' '.join('%d->%d %s%s' % (a['step'], b['step'], fmt(v, f), ' (descriptive)' if a['step'] < COUNT_FROM else '')
                    for (a, b), v in zip(zip(rows, rows[1:]), r))


spans = ['%d->%d (%d steps)' % (a['step'], b['step'], b['step'] - a['step']) for a, b in zip(rows, rows[1:])]
print('rows %s; intervals %s; rises below are per 1000 steps (x 1000 / spacing)' % ([r['step'] for r in rows], spans))
J = {}
# ---------------------------------------------------------------------------------------------- watched layer-0 heads
print('== layer-0 watched heads (floor2 shares; 0.95 procedure 03:10 item 2; single-head lines 07:05 item 2 / 00:50)')
over = [h for h in WATCH if rows[-1]['share'][str(h)] > 0.95]
print('heads above 0.95 at %d: %s (the 0.95 procedure runs; chain C b095 picks the extra variants)' % (N, over))
reach, reach_desc, desc_rise = [], [], {}
for h in WATCH:
    r = rises(lambda x: x['share'][str(h)])
    for (a, b), v in zip(zip(rows, rows[1:]), r):
        if b['step'] not in NEW or v is None:
            continue
        if a['step'] < COUNT_FROM:
            desc_rise[h] = max(desc_rise.get(h, v), v)
            print('   h%d: %d->%d %+.4f per 1000 steps, %s: not used for R or the line'
                  % (h, a['step'], b['step'], v, DESC % (b['step'] - a['step'])))
        elif v > Rst[h]:
            print('   h%d: larger 1000-step rise %+.4f (%d->%d) than the registered %.4f: line recomputed 0.95 - %.4f = %.4f'
                  % (h, v, a['step'], b['step'], Rst[h], v, 0.95 - v))
            Rst[h] = v
    line = 0.95 - Rst[h]
    sh = rows[-1]['share'][str(h)]
    if sh >= line:
        reach.append(h)
    elif h in desc_rise and sh >= 0.95 - max(Rst[h], desc_rise[h]):
        reach_desc.append(h)
        print('   h%d: share %.4f reaches 0.95 - %.4f = %.4f only by the descriptive segment: its baselines run for this check '
              'only (not saved as R or line)' % (h, sh, desc_rise[h], 0.95 - desc_rise[h]))
    print('h%d shares %s | rises %s | largest counted rise %.4f, line %.4f, share %.4f: %s | A %s' % (
        h, ' '.join('%d %.4f' % (x['step'], x['share'][str(h)]) for x in rows), show(r), Rst[h], line, sh,
        'at or above its line' if sh >= line else 'below its line', ' '.join('%.1f' % x['A'][str(h)] for x in rows)))
ab6 = ','.join('floorall_h%d,zero_h%d' % (h, h) for h in sorted(set(KEEP_AB6) | set(reach) | set(reach_desc)))
print('single-head baseline set: %s (h0, h5 always; at their counted lines %s; for this check only, from the descriptive '
      'segment: %s)' % (ab6, reach, reach_desc))
J['watched'] = {'above_095': over, 'at_line': reach, 'R': dict(Rst), 'ab6': ab6,
                'descriptive': {'rises': desc_rise, 'added_this_check_only': reach_desc}}
# ---------------------------------------------------------------------------------------------- sinks
print('== sinks (doc_sink, sink20; 03:10 item 5: level above 0.75, or a rise >= 0.03 per 1000 steps twice in a row)')
J['sinks'] = {}
counted2 = len(rows) >= 3 and rows[-3]['step'] >= COUNT_FROM     # both of the last two segments start at or after 23000
for k in ATT:
    r = rises(lambda x: x['doc_sink'][k])
    two = len(r) >= 2 and None not in r[-2:] and r[-2] >= 0.03 and r[-1] >= 0.03
    lev = rows[-1]['doc_sink'][k]
    hi = lev is not None and lev > 0.75
    tw = ('%s' % two) if counted2 else ('needs two counted segments, descriptive only this time (%s)' % two)
    flag = hi or (two and counted2)
    print('%s %s | rises %s | level %s, two in a row %s%s' % (k, ' '.join(fmt(x['doc_sink'][k], '%.3f') for x in rows), show(r),
          'n/a' if lev is None else ('ABOVE 0.75' if hi else 'ok'), tw, ' -> FLAG (measurement only: 03:10 item 5 follow-ups)' if flag else ''))
    J['sinks'][k] = {'level_flag': hi, 'two_in_a_row': two if counted2 else None, 'two_in_a_row_descriptive': None if counted2 else two}
# ---------------------------------------------------------------------------------------------- QK
print('== QK layer bounds (qkchan2) and (4b): bound up > 5% per 1000 steps and 5-fixed-sequence max >= 30 (07:05 item 4b; default record only, 08:41)')
J['qk'] = {}
for k in ATT:
    r = rises(lambda x: x['qk_bound'][k])
    rel = [(None if v is None else 100.0 * v / a['qk_bound'][k]) for v, a in zip(r, rows)]
    b4 = rel[-1] is not None and rel[-1] > 5.0 and rows[-1]['attn_max'][k] >= 30.0
    print('%s bounds %s | rises %s | last %s per 1000 steps, fixed max %.1f: (4b) %s' % (k, ' '.join('%.3f' % x['qk_bound'][k] for x in rows),
          show(rel, '%+.2f%%'), fmt(rel[-1], '%+.2f%%'), rows[-1]['attn_max'][k], 'ENTERS' if b4 else 'no'))
    J['qk'][k] = {'enters_4b': b4}
print('(4a) is the flag column of logit6_%s.log (07:05 item 4a: extra measurement when it flags)' % L)
# ---------------------------------------------------------------------------------------------- fixed sequences
print('== fixed sequences (ext_diag, 5 sequences; 14:40: per sequence <= +3 per 1000 steps and every layer <= 40 is normal)')
a, b = rows[-2], rows[-1]
sc = 1000.0 / (b['step'] - a['step'])
ch = [((b['attn_dom'][d][k] - a['attn_dom'][d][k]) * sc, d, k) for d in b['attn_dom'] for k in ATT]
big = max(ch)
six = sorted({d for v, d, k in ch if v > 6})
top = max((b['attn_dom'][d][k], d, k) for d in b['attn_dom'] for k in ATT)
cls = 'tell the user' if (top[0] >= 50 or len(six) >= 2) else ('act' if (big[0] > 3 or top[0] > 40) else 'normal')
print('largest rise %d->%d %+.2f per 1000 steps (%s %s); sequences above +6: %s; largest level %.1f (%s %s): %s' % (
    a['step'], b['step'], big[0], big[1], big[2], six, top[0], top[1], top[2], cls))
for k in ATT:
    print('%s max over the 5 sequences %s' % (k, ' '.join('%.1f' % x['attn_max'][k] for x in rows)))
print('positive output logit max %s | logitsplit %s | math top position %s' % (
    ' '.join('%.1f' % x['out_max'] for x in rows), ' '.join('%.2f' % max(x['logitsplit_max'].values()) for x in rows),
    ' '.join('%d:%s' % (x['step'], '%d %.2f' % (x['math_top1']['pos'], x['math_top1']['logit'])) for x in rows)))
J['fixed'] = {'class': cls, 'largest_rise': big[0], 'largest_level': top[0]}
# ---------------------------------------------------------------------------------------------- training records
recs = []
mp = R + '/runs/a800x2_anneal/metrics.jsonl'
if os.path.exists(mp):
    for l in open(mp):
        try:
            r = json.loads(l)
        except ValueError:
            continue    # the line being written
        if 'train/loss' in r and PR < r.get('step', 0) <= N:
            recs.append(r)


def win100(key):        # 100-step means over complete windows (N - 100 k - 100, N - 100 k] above PR
    out = []
    hi = N
    while hi - 100 >= PR:
        x = [r[key] for r in recs if hi - 100 < r['step'] <= hi and key in r]
        if x:
            out.append((hi, sum(x) / len(x)))
        hi -= 100
    return out


# ---------------------------------------------------------------------------------------------- L23 pre_mlp_norm
print('== L23 pre_mlp_norm conditions (12-27 18:45 item 5; measurement only during the anneal, 00:55 item 1)')
pv = [x for x in rows[:-1] if x['norm_v'] is not None]
c2 = None
if pv and rows[-1]['norm_v'] is not None:
    q = pv[-1]
    c2 = 100.0 * (rows[-1]['norm_v'] / q['norm_v'] - 1) * 1000.0 / (N - q['step'])
pm, fn = TOP.get('blocks.23.pre_mlp_norm.weight'), TOP.get('final_norm.weight')
c1 = (pm > fn) if (pm is not None and fn is not None) else (False if fn is not None else (True if pm is not None else None))
g = win100('train/grad_norm')
gmax = max(g, key=lambda t: t[1]) if g else None
print('(1) sqrt(v) pre_mlp_norm %s vs final_norm %s (top 3 of the norm group): %s' % (fmt(pm, '%.3e'), fmt(fn, '%.3e'), {True: 'met', False: 'not met', None: 'n/a'}[c1]))
print('(2) norm group sqrt(sum v) %s at %d vs %s at %s: %s per 1000 steps (line +25%%): %s' % (
    fmt(rows[-1]['norm_v'], '%.3e'), N, fmt(pv[-1]['norm_v'] if pv else None, '%.3e'), pv[-1]['step'] if pv else 'n/a',
    fmt(c2, '%+.1f%%'), 'n/a' if c2 is None else ('met' if c2 > 25 else 'not met')))
print('(3) largest 100-step grad-norm mean in (%d, %d]: %s (line 0.2): %s' % (PR, N, 'n/a (no anneal records)' if gmax is None else '%.4f ending %d' % (gmax[1], gmax[0]),
      'n/a' if gmax is None else ('met' if gmax[1] > 0.2 else 'not met')))
J['l23'] = {'c1': c1, 'c2_pct_per_1000': c2, 'c3_max_grad100': gmax}
# ---------------------------------------------------------------------------------------------- z-loss
print('== z-loss conditions (12-27; measurement only): (1) train/logz back above 12, (2) fixed-sequence positive max logit > 25, (3) val residual > +0.003 twice')
lz = [r['train/logz'] for r in recs if r['step'] > N - 300 and 'train/logz' in r]
lw = win100('train/logz')
z1 = (sum(lz) / len(lz)) if lz else None
print('(1) train/logz mean over (%d, %d] %s (%d records); largest 100-step mean since %d %s: %s' % (
    N - 300, N, fmt(z1, '%.2f'), len(lz), PR, 'n/a' if not lw else '%.2f' % max(v for _, v in lw), 'n/a' if z1 is None else ('met' if z1 > 12 else 'not met')))
z2 = max(rows[-1]['out_max'], max(rows[-1]['logitsplit_max'].values()))
print('(2) positive output logit max at %d: %.1f (ext) / %.2f (logitsplit): %s' % (N, rows[-1]['out_max'], max(rows[-1]['logitsplit_max'].values()), 'met' if z2 > 25 else 'not met'))
print('(3) not computed: the val residual is against the stage-1 2000-6000 fit, which does not apply to anneal steps (02:45 item 1)')
J['zloss'] = {'c1_logz300': z1, 'c2_out_max': z2, 'c3': None}
# ---------------------------------------------------------------------------------------------- outputs
out = {'N': N, 'P': P, 'H': H, 'label': L, 'prev_label': PL, 'rows': rows, 'R': {str(h): v for h, v in Rst.items()},
       'lines': {str(h): 0.95 - v for h, v in Rst.items()}, 'judgments': J}
with open(D + 'track_%s.json' % L, 'x') as fh:
    json.dump(out, fh, indent=1, sort_keys=True)
cols = (['step'] + ['share_h%d' % h for h in WATCH] + ['A_h%d' % h for h in WATCH] + ['doc_sink_%s' % k for k in ATT] +
        ['norm_sqrt_sum_v'] + ['qk_bound_%s' % k for k in ATT] + ['fixed_attn_max_%s' % k for k in ATT] + ['fixed_out_max'])
with open(D + 'track_%s.tsv' % L, 'x') as fh:
    fh.write('\t'.join(cols) + '\n')
    for x in rows:
        v = ([str(x['step'])] + ['%.4f' % x['share'][str(h)] for h in WATCH] + ['%.2f' % x['A'][str(h)] for h in WATCH] +
             [fmt(x['doc_sink'][k], '%.4f') for k in ATT] + [fmt(x['norm_v'], '%.4e')] + ['%.3f' % x['qk_bound'][k] for k in ATT] +
             ['%.1f' % x['attn_max'][k] for k in ATT] + ['%.1f' % x['out_max']])
        fh.write('\t'.join(v) + '\n')
vf = D + 'ab6_%s_vars.txt' % L
if os.path.exists(vf):
    have = open(vf).read().strip()
    print('ab6_%s_vars.txt already exists (%s); kept%s' % (L, have, '' if have == ab6 else '; it DIFFERS from the lines (%s)' % ab6))
else:
    with open(vf, 'x') as fh:
        fh.write(ab6 + '\n')
    print('wrote ab6_%s_vars.txt: %s' % (L, ab6))
print('wrote track_%s.json and track_%s.tsv (%d rows)' % (L, L, len(rows)))
'''


def derive_track(pl):
    if pl['first']:
        h0 = '# %s: derived for the first anneal measurement check (N = %d) by mk_anneal.py as a new file.' % (pl['stamp'], pl['N'])
    else:
        h0 = '# %s: derived for the anneal measurement check N = %d by mk_anneal.py as a new file.' % (pl['stamp'], pl['N'])
    hdr = [h0, '# New file (no source): the small table of the 00:55 decision, item 1.']
    t = TRACK
    rep = {'@@HEADER@@': '\n'.join(hdr), '@@MAP@@': '\n'.join(MAP_BLOCK), '@@N@@': str(pl['N']), '@@P@@': str(pl['P']),
           '@@H@@': str(pl['H']), '@@L@@': pl['L'], '@@PL@@': pl['PL'], '@@PR@@': str(pl['prev']),
           '@@ROWS@@': repr(tuple(pl['rows'])), '@@NEW@@': repr(tuple(pl['new']))}
    for k, v in rep.items():
        assert t.count(k) >= 1, k
        t = t.replace(k, v)
    assert '@@' not in t
    t = t.rstrip('\n') + '\n'
    name = 'check_%s_track.py' % pl['L']
    allow = [l for l in t.split('\n') if ('22889' in l or '2240' in l) and not l.lstrip().startswith('#')
             and l not in MAP_BLOCK]
    # the only code lines with 22889 or 2240: the seed branch of the first check and the ROWS constant
    expect = {"if PL == '2240':      # first anneal check: the 22889 row from the 22:40 outputs, then the R seed of 00:50",
              "    A0, n0, _ = ckpt('ckpt_2240.log')",
              "    prev = {'rows': [row(22889, floor2('floor2_2240.log'), 'floor2_2240.log', A0, 'ckpt_2240.log (one decimal)',",
              "                         sink20('sink20_2240.json', 22889), 'sink20_2240.json', n0, 'ckpt_2240.log',",
              "                         qkchan2('qkchan2_2240.log'), 'qkchan2_2240.log', ext('ext_2240.log'), 'ext_2240.log',",
              "                         logitsplit('logitsplit_2240.json', 22889), 'logitsplit_2240.json')],",
              "ROWS = %s                         # the table's rows after this check" % repr(tuple(pl['rows']))}
    if pl['first']:
        expect.add("L, PL, PR = '%s', '%s', %d     # this check's label, the previous check's label and N" % (pl['L'], pl['PL'], pl['prev']))
    assert set(allow) <= expect, set(allow) - expect
    check_py(name, t, 1, allow)
    return name, t


# --------------------------------------------------------------------------------------------- chains
WAIT_A = [   # chain C: wait for chain A's done line, at most 90 minutes; stop when chain A has exited without it
    'T0=$(date +%s)',
    "while ! grep -q '^done' chainA_@@L@@.log 2>/dev/null; do",
    r"  if ! pgrep -f 'check_@@L@@_chainA\.sh' > /dev/null; then",
    '    sleep 5',
    "    if grep -q '^done' chainA_@@L@@.log 2>/dev/null; then break; fi",
    '    echo "chain A exited without its done line: chain C stops $(date +%T)"; exit 1',
    '  fi',
    '  if [ $(( $(date +%s) - T0 )) -ge 5400 ]; then echo "no done line from chain A in 90 minutes: chain C stops $(date +%T)"; exit 1; fi',
    '  sleep 10',
    'done']
WAIT_ALL = [   # launcher: wait for the three chains, at most 180 minutes, logging each exit
    'LEFT="A:$PA B:$PB C:$PC"',
    'while [ -n "$LEFT" ]; do',
    '  NEXT=""',
    '  for e in $LEFT; do',
    '    c=${e%%:*}; p=${e#*:}',
    '    if kill -0 "$p" 2>/dev/null; then NEXT="$NEXT $e"; continue; fi',
    '    wait "$p"; rc=$?',
    "    if grep -q '^done' \"chain${c}_@@L@@.log\" 2>/dev/null; then echo \"chain $c exit $rc $(date +%T)\"; else echo \"chain $c exited (rc $rc) without its done line $(date +%T)\"; fi",
    '  done',
    '  LEFT=${NEXT# }',
    '  if [ -n "$LEFT" ] && [ $(( $(date +%s) - T0 )) -ge 10800 ]; then echo "still running after 180 minutes: $LEFT; gpu_end is written now $(date +%T)"; break; fi',
    '  if [ -n "$LEFT" ]; then sleep 10; fi',
    'done']


def gpu_fn(L):
    return ('gpu() { { echo "# $(date \'+%%F %%T\') $1"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } '
            '> "gpu_$1_%s.txt" 2>&1; }' % L)


def guard(outputs, inputs, globs=()):
    s = ['for f in %s; do' % ' '.join(outputs),
         '  if [ -e "$f" ]; then echo "exists: $f (no output is overwritten)"; exit 1; fi',
         'done']
    for g in globs:
        s.append('if ls %s > /dev/null 2>&1; then echo "exists: %s (no output is overwritten)"; exit 1; fi' % (g, g))
    if inputs:
        s += ['for f in %s; do' % ' '.join(inputs),
              '  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi',
              'done']
    return s


def ck(step, f='model.pt'):
    run = 'a800x2_s1' if step <= S1_END else 'a800x2_anneal'
    return '/root/autodl-tmp/runs/%s/ckpt/step_%08d/%s' % (run, step, f)


def derive_chains(pl):
    N, P, H, L, PL, PR = pl['N'], pl['P'], pl['H'], pl['L'], pl['PL'], pl['prev']
    st = pl['stamp']
    head = ('# %s: derived for the first anneal measurement check (N = %d) by mk_anneal.py.' % (st, N) if pl['first']
            else '# %s: derived for the anneal measurement check N = %d by mk_anneal.py.' % (st, N))
    env = ["cd /root/autodl-tmp/lm05b_agents || exit 1",
           "export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3",
           "set -C"]
    x = 'check_%s_' % L
    py = 'nice -n 19 python3 '
    d3 = ' '.join(map(str, pl['diag3']))
    # ---------------------------------------------------------------- chain A
    a_runs = [
        (py + x + 'ckpt.py %d %d > ckpt_%s.log 2>&1' % (N, P, L), 'ckpt_%s.log' % L),
        (py + x + 'floor.py %d > floor_%s.log 2>&1' % (N, L), 'floor_%s.log' % L),
        ('echo "floor done $(date +%T)"', None),
        (py + x + 'wq.py %d > wq_%s.log 2>&1' % (N, L), 'wq_%s.log' % L),
        (py + x + 'qkchan2.py %d %d > qkchan2_%s.log 2>&1' % (P, N, L), 'qkchan2_%s.log' % L),
        (py + x + 'qkchan.py %d %d > qkchan_%s.log 2>&1' % (P, N, L), 'qkchan_%s.log' % L),
        (py + x + 'gain23.py > gain23_%s.log 2>&1' % L, 'gain23_%s.log' % L),
        (py + x + 'qkall.py %d %d %d > qkall_%s.log 2>&1' % (P, H, N, L), 'qkall_%s.log' % L),
        ('echo "ckpt done $(date +%T)"', None),
        (py + x + 'floor2.py 7671 %d %d > floor2_%s.log 2>&1' % (P, N, L), 'floor2_%s.log' % L),
        ('echo "floor2 done $(date +%T)"', None),
        (py + x + 'ext_diag.py %d %d > ext_%s.log 2>&1' % (P, N, L), 'ext_%s.log' % L),
        (py + 'check_0200_extsum.py ext_%s.log > extsum_%s.log 2>&1' % (L, L), 'extsum_%s.log' % L),
        ('echo "ext done $(date +%T)"', None),
        (py + x + 'diag3.py %s > diag3_%s.log 2>&1' % (d3, L), 'diag3_%s.log' % L),
        ('echo "diag3 done $(date +%T)"', None),
        (py + x + 'sink20.py %d %d > sink20_%s.log 2>&1' % (P, N, L), 'sink20_%s.log' % L),
        ('echo "sink20 done $(date +%T)"', None),
        (py + x + 'logit6.py %d %d > logit6_%s.log 2>&1' % (P, N, L), 'logit6_%s.log' % L),
        ('echo "logit6 done $(date +%T)"', None),
        (py + x + 'logitsplit.py %d %d > logitsplit_%s.log 2>&1' % (P, N, L), 'logitsplit_%s.log' % L),
        ('echo "logitsplit done $(date +%T)"', None),
        (py + x + 'l23.py 23 19 %d %d > l23p19_%s.log 2>&1' % (P, N, L), 'l23p19_%s.log' % L),
        (py + x + 'l23.py 3 17 %d %d > l03p17_%s.log 2>&1' % (P, N, L), 'l03p17_%s.log' % L),
    ]
    if pl['first']:
        a_runs.append((py + x + 'l23.py 23 17 %d %d > l23p17_%s.log 2>&1' % (P, N, L), 'l23p17_%s.log' % L))
    a_runs += [
        (py + x + 'qkpair.py %d %d %d > qkpair_%s.log 2>&1' % (P, H, N, L), 'qkpair_%s.log' % L),
        ('echo "qkpair done $(date +%T)"', None),
        (py + x + 'track.py > track_%s.log 2>&1' % L, 'track_%s.log' % L),
        ('echo "track done $(date +%T)"', None),
    ]
    a_json = (['floor2_%d.json' % N] + ['floor_all_%d.json' % s for s in pl['diag3']] +
              ['sink20_%s.json' % L, 'logit6_%d_%d.json' % (P, N), 'logitsplit_%s.json' % L,
               'track_%s.json' % L, 'track_%s.tsv' % L])
    a_out = [o for _, o in a_runs if o] + a_json
    a_in = [ck(P), ck(H), ck(N), ck(N, 'meta.json'), ck(7671)]
    if pl['first']:
        a_in += ['floor2_2240.log', 'ckpt_2240.log', 'sink20_2240.json', 'qkchan2_2240.log', 'ext_2240.log',
                 'logitsplit_2240.json']
    else:
        a_in += ['track_%s.json' % PL]
    iP, iN = GRID.index(P), GRID.index(N)
    p_del = ('deleted at the %d save' % GRID[iP + 4]) if iP + 4 < len(GRID) else 'kept to the end of the anneal'
    o_del = ('removed at the %d save' % GRID[iN + 1]) if iN + 1 < len(GRID) else 'kept (last save)'
    optim_warn = ['if [ ! -e %s ]; then echo "warning: %s missing (only the newest checkpoint keeps it): ckpt prints no AdamW block, the norm-group value is n/a"; fi'
                  % (ck(N, 'optim.pt'), ck(N, 'optim.pt'))]
    A = (['#!/bin/bash', head,
          '# Chain A (follows check_2240_chainA.sh): checkpoint reads, QK, layer-0 shares, fixed sequences, sinks, logits and the',
          '# small table, on P = %d (%s), H = %d and N = %d (its optim.pt is %s), so it starts first,' % (P, p_del, H, N, o_del),
          '# together with chain B (at most two heavy jobs). logitsplit (chain E at 22:40) runs here because it reads P;',
          "# chain D (duplicate-document tests) and chain F (l03p16, l03c117) are not part of the anneal set (00:55 item 1).",
          '# CPU only (CUDA_VISIBLE_DEVICES empty), nice 19, 3 threads; noclobber and the guard below keep every output new.',
          '# Started by check_%s_start.sh (or: (set -C; bash check_%s_chainA.sh > chainA_%s.log 2>&1 < /dev/null &)).' % (L, L, L)]
         + env + guard(a_out, a_in) + optim_warn + ['echo "start $(date +%T)"'] + [c for c, _ in a_runs]
         + ['echo "done $(date +%T)"'])
    # ---------------------------------------------------------------- chain B
    b_runs = [
        (py + x + 'ablate3.py %d base,zero,zeroctl 8 > ablate3_%s.log 2>&1' % (N, L), 'ablate3_%s.log' % L),
        ('echo "ablate3 done $(date +%T)"', None),
        (py + x + 'ablate4.py %d cf,pos 8 > ablate4_%s.log 2>&1' % (N, L), 'ablate4_%s.log' % L),
        ('echo "ablate4 done $(date +%T)"', None),
        (py + 'check_0235_cfpos.py %d %d > cfpos_%s.log 2>&1' % (PR, N, L), 'cfpos_%s.log' % L),
        ('echo "cfpos done $(date +%T)"', None),
        (py + x + 'ablate5.py %d floorall_h0,floorall5 8 > ablate5_%s.log 2>&1' % (N, L), 'ablate5_%s.log' % L),
        ('echo "ablate5 done $(date +%T)"', None),
        (py + x + 'swap.py 7671 %d > swap_%s.log 2>&1' % (N, L), 'swap_%s.log' % L),
    ]
    b_out = [o for _, o in b_runs if o] + ['ablate3_%d.json' % N, 'ablate4v2_%d_cf-pos.json' % N,
                                           'ablate5_%d_floorall_h0-floorall5.json' % N]
    b_in = [ck(N), ck(7671), 'ablate4v2_%d_cf-pos.json' % PR]
    B = (['#!/bin/bash', head,
          '# Chain B (follows check_2240_chainB.sh): the layer-0 ablations of the 0.95 procedure (zero, control, cf, pos, floorall)',
          '# and the swap on N = %d, 7671 from runs/a800x2_s1; cf <= pos also for the previous check\'s step %d (its ablate4 file).' % (N, PR),
          '# The 64-document duplicate DiD (dupnll, did) is not part of the anneal set (00:55 item 1). Runs with chain A.',
          '# CPU only (CUDA_VISIBLE_DEVICES empty), nice 19, 3 threads; noclobber and the guard below keep every output new.',
          '# Started by check_%s_start.sh (or: (set -C; bash check_%s_chainB.sh > chainB_%s.log 2>&1 < /dev/null &)).' % (L, L, L)]
         + env + guard(b_out, b_in) + ['echo "start $(date +%T)"'] + [c for c, _ in b_runs] + ['echo "done $(date +%T)"'])
    # ---------------------------------------------------------------- chain C
    c_out = ['heads_%s.log' % L, 'flip_%s.log' % L, 'ablate6_%s.log' % L, 'ablate6_b095_%s.log' % L,
             'heads_%s_flags.txt' % L, 'a_cache_%s.json' % L, 'b095_%s.txt' % L, 'gpu_longest_%s.txt' % L]
    c_glob = ['ablate6_%d_*.json' % N]
    c_in_late = ['floor_all_%d.json' % s for s in pl['FS']]
    c_in = ([ck(s) for s in pl['AS'] if s not in pl['cached']] + [ck(P)] +
            (['a_cache_%s.json' % PL] if pl['cached'] else []))
    C = (['#!/bin/bash', head,
          '# Chain C (follows check_2240_chainC.sh): heads outside layer 0 (11:15 rules, judged on the rows %s, (iii) scaled per'
          % '/'.join(map(str, pl['FS'][-3:])),
          '# 1000 steps), the flip analysis for flagged heads on (P, N), the single-head baselines (check_0600_ablate6.py) for the',
          '# set in ab6_%s_vars.txt (written by chain A\'s table script unless it already exists) and the 0.95 branch (b095).' % L,
          '# Waits for chain A (at most two heavy jobs: B and C): at most 90 minutes for its done line, and it stops with one line',
          '# when chain A has exited without it. Saves the compute-apps reading about 60 s after the longest job (the single-head',
          '# baselines) starts.',
          '# CPU only (CUDA_VISIBLE_DEVICES empty), nice 19, 3 threads; noclobber and the guard below keep every output new.',
          '# Started by check_%s_start.sh (or: (set -C; bash check_%s_chainC.sh > chainC_%s.log 2>&1 < /dev/null &)).' % (L, L, L)]
         + env + [gpu_fn(L)] + guard(c_out, c_in, c_glob)
         + [l.replace('@@L@@', L) for l in WAIT_A]
         + ['for f in %s; do' % ' '.join(c_in_late + c_in),
            '  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi',
            'done',
            'echo "start $(date +%T)"',
            py + x + 'heads.py > heads_%s.log 2>&1' % L,
            'FL=$(cat heads_%s_flags.txt 2>/dev/null)' % L,
            'if [ -n "$FL" ]; then %s%sflip.py "$FL" %d %d > flip_%s.log 2>&1; fi' % (py, x, P, N, L),
            'echo "flip done $(date +%T) flags [$FL]"',
            'if [ ! -e ab6_%s_vars.txt ]; then echo "ab6_%s_vars.txt missing (see track_%s.log): no single-head baselines"; fi' % (L, L, L),
            'AB=$(cat ab6_%s_vars.txt 2>/dev/null)' % L,
            'if [ -n "$AB" ]; then',
            '  %s%sablate6.py %d "$AB" 8 > ablate6_%s.log 2>&1 &' % (py, x, N, L),
            '  J=$!; sleep 60; gpu longest; wait $J',
            'fi',
            'B95=$(%s%sb095.py); RC=$?' % (py, x),
            'if [ "$RC" -ne 0 ]; then echo "b095 FAIL $(date +%%T) rc=$RC: the 0.95 branch is left for a manual verdict"; elif [ -n "$B95" ]; then %s%sablate6.py %d "$B95" 8 > ablate6_b095_%s.log 2>&1; fi' % (py, x, N, L),
            'echo "b095 done $(date +%T) [$B95] rc=$RC"',
            'echo "done $(date +%T) ablate6 [$AB]"'])
    # ---------------------------------------------------------------- launcher
    logs = ['chainA_%s.log' % L, 'chainB_%s.log' % L, 'chainC_%s.log' % L]
    s_out = (a_out + b_out + c_out + logs + ['gpu_before_%s.txt' % L, 'gpu_after2m_%s.txt' % L, 'gpu_end_%s.txt' % L])
    s_in = sorted(set(a_in + b_in + c_in + [f for f in c_in_late if int(re.findall(r'\d+', f)[0]) not in pl['diag3']]))
    S = (['#!/bin/bash', head,
          '# Launcher of the anneal measurement check N = %d (P = %d, H = %d; rows %s): refuses to start if any output exists or'
          % (N, P, H, '/'.join(map(str, pl['rows']))),
          '# an input is missing or the code is not the v3.1 code (21:10 item 1: lm05b/config.py, model/gdn.py, data/loader.py,',
          '# train.py), then saves the compute-apps reading before the chains, starts chains A and B together and chain C (it',
          '# waits for chain A), saves the reading about 2 minutes after the start and, when the chains have ended or after at',
          '# most 180 minutes, the one after them (gpu_end is written in any case). Each chain exit is logged, with a line when',
          '# a chain ended without its done line.',
          '# Run: cd /root/autodl-tmp/lm05b_agents && (set -C; nohup setsid bash check_%s_start.sh > start_%s.log 2>&1 < /dev/null &)' % (L, L)]
         + env + [gpu_fn(L)] + guard(s_out, s_in, c_glob) + optim_warn
         + ['( cd /root/autodl-tmp/lm05b/lm05b && sha256sum config.py model/gdn.py data/loader.py train.py ) > /dev/null || exit 1',
            "for e in 'config.py 915b43eef8b31e5a' 'model/gdn.py d135de36e2a4db15' 'data/loader.py 700d1ff483b2a982' 'train.py bc5f138b2b11ead7'; do",
            '  set -- $e',
            '  h=$(cd /root/autodl-tmp/lm05b/lm05b && sha256sum "$1" | cut -c1-16)',
            '  if [ "$h" != "$2" ]; then echo "code state: $1 is $h, not the v3.1 $2: no script that imports lm05b starts"; exit 1; fi',
            'done',
            'echo "start $(date +%T)"',
            'gpu before',
            'bash check_%s_chainA.sh > chainA_%s.log 2>&1 < /dev/null &' % (L, L),
            'PA=$!',
            'bash check_%s_chainB.sh > chainB_%s.log 2>&1 < /dev/null &' % (L, L),
            'PB=$!',
            'bash check_%s_chainC.sh > chainC_%s.log 2>&1 < /dev/null &' % (L, L),
            'PC=$!',
            'T0=$(date +%s)',
            'echo "chains A $PA, B $PB, C $PC started $(date +%T)"',
            'sleep 120',
            'gpu after2m']
         + [l.replace('@@L@@', L) for l in WAIT_ALL]
         + ['gpu end',
            'echo "done $(date +%T)"'])
    files = {}
    cfpos_line = py + 'check_0235_cfpos.py %d %d > cfpos_%s.log 2>&1' % (PR, N, L)
    for name, lines_ in (('chainA', A), ('chainB', B), ('chainC', C), ('start', S)):
        t = '\n'.join(lines_) + '\n'
        fn = 'check_%s_%s.sh' % (L, name)
        # code lines that may name stage-1 steps or 22:40 files: the input lists of the guards (stage-1 checkpoints
        # 7671/22000/22889, floor_all of stage-1 rows, 22:40 outputs read by the table) and, at N = 24000, cfpos on 22889
        allow = {l for l in lines_ if l.startswith('for f in ') and l.endswith('; do')}
        if PR == S1_END and name == 'chainB':
            allow.add(cfpos_line)
        check_sh(fn, t, allow)
        files[fn] = t
    return files


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--N', type=int)
    ap.add_argument('--out')
    ap.add_argument('--src', default='.')
    ap.add_argument('--prev', type=int, default=None)
    ap.add_argument('--stamp', default=None)
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        ns = {}
        exec('\n'.join(MAP_BLOCK), ns)
        assert map_tests(ns)
        for n in CHECKS:
            p = plan(n)
            print('N %d P %d H %d kept %s prev %d rows %s new %s AS %s cached %s diag3 %s' % (
                n, p['P'], p['H'], p['kept'], p['prev'], p['rows'], p['new'], p['AS'], p['cached'], p['diag3']))
        p = plan(28612)
        assert (p['P'], p['H']) == (27500, 28000)
        p = plan(26000, prev=24000)
        assert p['new'] == (25000, 26000) and p['rows'] == (22889, 23000, 24000, 25000, 26000) and p['cached'] == (23000, 24000)
        for bad in (23000, 23500, 24250, 29000, 22889):
            try:
                plan(bad)
                raise AssertionError('accepted N = %d' % bad)
            except SystemExit:
                pass
        print('selftest ok')
        return
    if a.N is None or a.out is None:
        ap.error('--N and --out are required')
    pl = plan(a.N, a.prev)
    if a.stamp is None:
        if a.N != CHECKS[0]:
            ap.error('--stamp is required for N != 24000 (the check that writes the derivation)')
        a.stamp = FIRST_STAMP
    pl['stamp'] = a.stamp
    src = {}
    for f, h in SRC_SHA.items():
        b = open(os.path.join(a.src, f), 'rb').read()
        assert sha16(b) == h, 'source %s has sha256 %s, expected %s' % (f, sha16(b), h)
        src[f] = b.decode('utf-8')
    # the 22:40 calls that the anneal chains map (22000 -> P, 22889 -> N, the qkpair/qkall triple -> P, H, N, 7671 kept)
    calls_2240 = {
        'check_2240_chainA.sh': ('check_1340_ckpt.py 22889 22000 ', 'check_0940_floor.py 22889 ', 'check_1750_wq.py 22889 ',
                                 'check_2155_qkchan2.py 22000 22889 ', 'check_2155_qkchan.py 22000 22889 ',
                                 'check_2240_gain23.py > ', 'check_2240_qkall.py 21000 22000 22889 ',
                                 'check_0200_floor2.py 7671 22000 22889 ', 'check_1750_ext_diag.py 22000 22889 ',
                                 'check_0200_extsum.py ext_2240.log ', 'check_2155_diag3.py 22889 ',
                                 'check_2240_sink20.py 22000 22889 ', 'check_0850_logit6.py 22000 22889 ',
                                 'check_0200_l23.py 23 19 22000 22889 ', 'check_0200_l23.py 3 17 22000 22889 ',
                                 'check_0640_qkpair.py 21000 22000 22889 '),
        'check_2240_chainB.sh': ('check_2155_ablate3.py 22889 base,zero,zeroctl 8 ', 'check_1415_ablate4.py 22889 cf,pos 8 ',
                                 'check_0235_cfpos.py 22000 22889 ', 'check_0200_ablate5.py 22889 floorall_h0,floorall5 8 ',
                                 'check_0200_swap.py 7671 22889 '),
        'check_2240_chainC.sh': ('check_2240_heads.py > ', 'check_1010_flip.py "$FL" 22000 22889 ',
                                 'check_0600_ablate6.py 22889 "$AB" 8 ', 'check_2240_b095.py)', 'check_0600_ablate6.py 22889 "$B95" 8 '),
    }
    for f, needs in calls_2240.items():
        for need in needs:
            assert src[f].count(need) == 1, (f, need)
    files = {}
    for f in WRAP:
        name = 'check_%s_%s.py' % (pl['L'], OUTNAME[f])
        body = src[f].rstrip('\n')
        full = derive_py(pl, f, body) + src[f][len(body):]          # keep the source's trailing newlines
        assert diff_lines(src[f], full) == diff_lines(body, full[:len(full) - (len(src[f]) - len(body))]), f
        files[name] = (full, f)
    tn, tt = derive_track(pl)
    files[tn] = (tt, None)
    for fn, t in derive_chains(pl).items():
        files[fn] = (t, None)
    for fn, (t, _) in files.items():
        for bad in FORBIDDEN:
            assert bad not in t, (fn, bad)
        assert not re.search(r'https?://', t), fn
    os.makedirs(a.out, exist_ok=True)
    for fn in files:
        assert not os.path.exists(os.path.join(a.out, fn)), 'exists: ' + fn
    man = ['# MANIFEST of the files mk_anneal.py wrote for the anneal measurement check N = %d (label %s; P %d, H %d, rows %s)'
           % (pl['N'], pl['L'], pl['P'], pl['H'], '/'.join(map(str, pl['rows']))),
           '# name  sha256[:16]  bytes  source  source-sha256[:16]']
    for fn in sorted(files):
        t, s = files[fn]
        b = t.encode('utf-8')
        with open(os.path.join(a.out, fn), 'xb') as fh:
            fh.write(b)
        man.append('%s  %s  %d  %s  %s' % (fn, sha16(b), len(b), s or '(new)', SRC_SHA[s] if s else '-'))
    man.append('# reused unchanged by the chains: check_0200_extsum.py %s, check_0235_cfpos.py %s'
               % (SRC_SHA['check_0200_extsum.py'], SRC_SHA['check_0235_cfpos.py']))
    print('\n'.join(man))
    if a.manifest:
        with open(a.manifest, 'x') as fh:
            fh.write('\n'.join(man) + '\n')
    print('made %d files' % len(files))


if __name__ == '__main__':
    main()
