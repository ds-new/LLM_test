# 2026-12-29 stage-1 end check (step 22889): writes check_2240_heads.py, check_2240_b095.py, check_2240_tput.py and
# check_2240_reread2.py from the 19:00 versions (exact replacements). Written at the 19:00 check (21:10 decision).
import ast, os
for f in ('check_2240_heads.py', 'check_2240_b095.py', 'check_2240_tput.py', 'check_2240_reread2.py'):
    assert not os.path.exists(f), 'exists: ' + f
s = open('check_1900_heads.py').read()
i0 = s.index("AC19 = json.load(open(D + 'a_cache_1450.json'))")
i1 = s.index("print('14:50 comparison of a_cache_1450.json with checkpoint 19000 (heads_1450.log):', line14)")
i1 = i1 + len("print('14:50 comparison of a_cache_1450.json with checkpoint 19000 (heads_1450.log):', line14)")
s = s[:i0] + "AS = (20000, 21000, 22000, 22889)\nA = {}" + s[i1:]
R = [
 ("import json, re, torch\n", "import json, re, torch\n# 2026-12-29 stage-1 end check (step 22889): FS has 14 checkpoints (22889 added); A at 20000/21000/22000/22889, all from the checkpoints (the step-22889 save deleted none, so the 19000 cache and its comparison with heads_1450.log are not needed). The last interval (22000 -> 22889) is 889 steps: the (iii) flags compare that rise scaled by 1000/889 with +0.03 (17:05 decision); (ii) (A up at three consecutive checkpoints, >= 5% in total) is cumulative and is applied as it is. Every head with a floored position at any checkpoint is printed.\n"),
 ("FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000)", "FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 22889)"),
 ("for s in (20000, 21000, 22000):\n    sd = torch.load", "for s in AS:\n    sd = torch.load"),
 ("print('A at 19000 from a_cache_1450.json, 20000/21000/22000 from the checkpoints (%d layer reads)' % nl)",
  "print('A at 20000/21000/22000/22889 from the checkpoints (%d layer reads)' % nl)"),
 ("layers = sorted({l for (s, l) in A if s == 22000})", "layers = sorted({l for (s, l) in A if s == 22889})"),
 ("    g0, g1 = b5(7671, l, h), b5(22000, l, h)", "    g0, g1 = b5(7671, l, h), b5(22889, l, h)"),
 ("    f3 = (s[-2] - s[-3] >= 0.03) and (s[-1] - s[-2] >= 0.03)", "    f3 = (s[-2] - s[-3] >= 0.03) and ((s[-1] - s[-2]) * 1000 / 889 >= 0.03)"),
 ("    f4 = (l, h) == (5, 12) and s[-1] - s[-2] >= 0.03", "    f4 = (l, h) == (5, 12) and (s[-1] - s[-2]) * 1000 / 889 >= 0.03"),
 ("        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f 20000 %.4f 21000 %.4f 22000 %.4f | g<-5 7671 %s 21000 %s 22000 %s | A 19000/20000/21000/22000 %s (%+.1f%%)%s' % (\n            l, h, *s, fmt(g0), fmt(b5(21000, l, h)), fmt(g1),",
  "        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f 20000 %.4f 21000 %.4f 22000 %.4f 22889 %.4f | g<-5 7671 %s 22000 %s 22889 %s | A 20000/21000/22000/22889 %s (%+.1f%%)%s' % (\n            l, h, *s, fmt(g0), fmt(b5(22000, l, h)), fmt(g1),"),
 ("print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in sorted(elig) if sh(22000, l, h) > sh(7671, l, h) + 0.05],\n      '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in sorted(elig) if sh(7671, l, h) < 0.01 and sh(22000, l, h) > 0.01])",
  "print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in sorted(elig) if sh(22889, l, h) > sh(7671, l, h) + 0.05],\n      '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in sorted(elig) if sh(7671, l, h) < 0.01 and sh(22889, l, h) > 0.01])"),
 ("print('heads with any floored position at 22000:', sum(1 for t in allheads if sh(22000, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(22000, *t) > 0.01))",
  "print('heads with any floored position at 22889:', sum(1 for t in allheads if sh(22889, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(22889, *t) > 0.01))"),
 ("print('largest A outside layer 0 at 22000:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(22000, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])",
  "print('largest A outside layer 0 at 22889:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(22889, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])"),
 ("open(D + 'heads_1900_flags.txt', 'w')", "open(D + 'heads_2240_flags.txt', 'w')"),
]
for a, b in R:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
code = '\n'.join(l for l in s.split('\n') if not l.startswith('#'))
assert 'a_cache_1450' not in code and 'AC19' not in code and 'heads_1450' not in code and 'heads_1900' not in code and 'P14' not in code
assert code.count('22889') >= 10, code.count('22889')
assert '@@' not in s, 'unfilled @@ placeholder: check_2240_heads.py'
open('check_2240_heads.py', 'w').write(s)
s = open('check_1900_b095.py').read()
R = [
 ("# 2026-12-29 19:00 check: the conditional step", "# 2026-12-29 stage-1 end check: the conditional step"),
 ("# the step-22000 layer-0 floored shares", "# the step-22889 layer-0 floored shares"),
 ("S, WATCH = 22000, (0, 4, 5, 11, 14)", "S, WATCH = 22889, (0, 4, 5, 11, 14)"),
]
for a, b in R:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
n = s.count('1900')
assert n == 12, n
s = s.replace('1900', '2240')
assert '1900' not in s and '22000' not in s
assert '@@' not in s, 'unfilled @@ placeholder: check_2240_b095.py'
open('check_2240_b095.py', 'w').write(s)
s = open('check_1900_tput.py').read()
a0 = s[s.index('# 2026-12-29 19:00 check, item 1'):s.index("if len(sys.argv) > 1:")]
b0 = """# 2026-12-29 stage-1 end check, item 1: throughput (perf/tokens_per_sec, one record per 10 steps) in wall-clock windows
# over the whole 19:00 check period and up to the end of stage 1, to see whether the 19:00 check chains (A-F, two nice-19
# jobs), chain D alone and the red team's read-only GETs slowed training. Windows in instance local time (month-day
# h:m:s), records after step 22040 (the end of the 19:00 export). The quiet window starts after the red team's period
# (left out) and ends at the last stage-1 record. Window medians are compared with a two-sided Mann-Whitney test (normal
# approximation with tie correction) against the quiet window; neighbouring records are autocorrelated, so z and p are a
# reference only (06:40 red-team minor 10).
W = [('12-29 19:00:00', '12-29 19:08:23', 'pre', '19:00 check light reads (val, rec, tput)'),
     ('12-29 19:08:23', '12-29 20:01:39', 'two', '19:00 chains A-F (two nice-19 jobs)'),
     ('12-29 20:01:39', '12-29 20:20:39', 'one', 'chain D alone (did201, clean32, reread, reread2)'),
     ('12-29 20:20:39', '12-29 20:33:15', 'post', 'no side job (light terminal commands only)'),
     ('12-29 20:33:15', '12-29 20:48:40', 'rt', 'red team read-only GETs 20:33:15-20:48:40 (not in the quiet window)'),
     ('12-29 20:48:40', '12-29 22:40:00', 'quiet', 'no side job (light terminal commands only; decisions sync about 21:10)'),
     ('12-29 22:40:00', '12-29 23:59:59', 'now', 'stage-1 end check jobs')]
"""
s = s.replace(a0, b0)
for a, b in [("r['step'] > 21050]", "r['step'] > 22040]"), ("print('all after 21050:", "print('all after 22040:")]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
assert '21050' not in s and '1450' not in s and '14:50 check' not in s
assert '@@' not in s, 'unfilled @@ placeholder: check_2240_tput.py'
open('check_2240_tput.py', 'w').write(s)
s = open('check_1900_reread2.py').read()
R = [
 ("import numpy as np\n", "import numpy as np\n# 2026-12-29 stage-1 end check (step 22889): check_1900_reread2.py with two changes registered at the 19:00 check before any step-22889 score existed: (a) runs over consecutive scored checkpoints (x, y) with y - x <= 1000 instead of (x, x + 1000), so that the last pair (22000, 22889), 889 steps, is the registered primary test when y == S (the 1000-step pairs before it are unchanged); the exploratory interval split uses the previous scored checkpoint instead of S - 1000 (the same for 1000-step spacing). Cache name reread2_cache_2240.json.\n"),
 ("    for a2, b2 in [(x, x + 1000) for x in SCORED if x + 1000 in SCORED and x + 1000 <= S and x - 500 >= B0]:",
  "    for a2, b2 in [(x, y) for x, y in zip(SCORED, SCORED[1:]) if y - x <= 1000 and y <= S and x - 500 >= B0]:"),
 ("    a_ = S - 1000\n    if str(a_) in R:", "    a_ = max([x for x in SCORED if x < S], default=None)\n    if a_ is not None and str(a_) in R:"),
]
for a, b in R:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
n = s.count('reread2_cache_1900.json')
assert n == 2, n
s = s.replace('reread2_cache_1900.json', 'reread2_cache_2240.json')
assert '@@' not in s, 'unfilled @@ placeholder: check_2240_reread2.py'
open('check_2240_reread2.py', 'w').write(s)
for f in ('check_2240_heads.py', 'check_2240_b095.py', 'check_2240_tput.py', 'check_2240_reread2.py'):
    t = open(f).read(); ast.parse(t)
    print(f, len(t.encode()), chr(96) in t, '$' + '{' in t, t.count(chr(92)), '@@' in t)
