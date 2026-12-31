# 2026-12-29 14:50 check: writes check_1450_heads.py, check_1450_b095.py and check_1450_tput.py from the 10:45 versions (exact replacements)
import ast, os
for f in ('check_1450_heads.py', 'check_1450_b095.py', 'check_1450_tput.py'):
    assert not os.path.exists(f), 'exists: ' + f
s = open('check_1045_heads.py').read()
R = [
 ("import json, torch\n", "import json, torch\n# 2026-12-29 14:50 check (step 21000): FS has 12 checkpoints (21000 added); A at 18000/19000/20000/21000: 18000 from a_cache_1045.json (checkpoint 18000 was deleted by the 21000 save; cached 10:52), 19000/20000/21000 from the checkpoints; a_cache_1450.json (19000, cached at this check because the 22000 save deletes 19000) is compared with checkpoint 19000 here. Every head with a floored position at any checkpoint is printed.\n"),
 ("FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000)", "FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 21000)"),
 ("AC17 = json.load(open(D + 'a_cache_0640.json'))\nAC18 = json.load(open(D + 'a_cache_1045.json'))\nAS = (17000, 18000, 19000, 20000)\nA = {}\nfor l, v in AC17['17000'].items():\n    if int(l) > 0:\n        A[(17000, int(l))] = v['A']",
  "AC18 = json.load(open(D + 'a_cache_1045.json'))\nAC19 = json.load(open(D + 'a_cache_1450.json'))\nAS = (18000, 19000, 20000, 21000)\nA = {}\nfor l, v in AC18['18000'].items():\n    if int(l) > 0:\n        A[(18000, int(l))] = v['A']"),
 ("for s in (18000, 19000, 20000):\n    sd = torch.load", "for s in (19000, 20000, 21000):\n    sd = torch.load"),
 ("            if s == 18000:\n                worst = max(worst, max(abs(x - y) for x, y in zip(A[(s, l)], AC18['18000'][str(l)]['A']))); nl += 1",
  "            if s == 19000:\n                worst = max(worst, max(abs(x - y) for x, y in zip(A[(s, l)], AC19['19000'][str(l)]['A']))); nl += 1"),
 ("print('A at 17000 from a_cache_0640.json, 18000/19000/20000 from the checkpoints; a_cache_1045.json (18000) vs checkpoint 18000: max |A difference| %.2e over %d layers' % (worst, nl))",
  "print('A at 18000 from a_cache_1045.json, 19000/20000/21000 from the checkpoints; a_cache_1450.json (19000) vs checkpoint 19000: max |A difference| %.2e over %d layers' % (worst, nl))"),
 ("layers = sorted({l for (s, l) in A if s == 20000})", "layers = sorted({l for (s, l) in A if s == 21000})"),
 ("    g0, g1 = b5(7671, l, h), b5(20000, l, h)", "    g0, g1 = b5(7671, l, h), b5(21000, l, h)"),
 ("        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f 20000 %.4f | g<-5 7671 %s 19000 %s 20000 %s | A 17000/18000/19000/20000 %s (%+.1f%%)%s' % (\n            l, h, *s, fmt(g0), fmt(b5(19000, l, h)), fmt(g1),",
  "        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f 20000 %.4f 21000 %.4f | g<-5 7671 %s 20000 %s 21000 %s | A 18000/19000/20000/21000 %s (%+.1f%%)%s' % (\n            l, h, *s, fmt(g0), fmt(b5(20000, l, h)), fmt(g1),"),
 ("print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in sorted(elig) if sh(20000, l, h) > sh(7671, l, h) + 0.05],\n      '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in sorted(elig) if sh(7671, l, h) < 0.01 and sh(20000, l, h) > 0.01])",
  "print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in sorted(elig) if sh(21000, l, h) > sh(7671, l, h) + 0.05],\n      '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in sorted(elig) if sh(7671, l, h) < 0.01 and sh(21000, l, h) > 0.01])"),
 ("print('heads with any floored position at 20000:', sum(1 for t in allheads if sh(20000, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(20000, *t) > 0.01))",
  "print('heads with any floored position at 21000:', sum(1 for t in allheads if sh(21000, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(21000, *t) > 0.01))"),
 ("print('largest A outside layer 0 at 20000:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(20000, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])",
  "print('largest A outside layer 0 at 21000:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(21000, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])"),
 ("open(D + 'heads_1045_flags.txt', 'w')", "open(D + 'heads_1450_flags.txt', 'w')"),
]
for a, b in R:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
code = '\n'.join(l for l in s.split('\n') if not l.startswith('#'))
assert 'a_cache_0640' not in code and 'AC17' not in code and 'heads_1045' not in code and 'A[(17000' not in code
open('check_1450_heads.py', 'w').write(s)
s = open('check_1045_b095.py').read()
R = [
 ("# 2026-12-29 10:45 check: the conditional step", "# 2026-12-29 14:50 check: the conditional step"),
 ("# the step-20000 layer-0 floored shares", "# the step-21000 layer-0 floored shares"),
 ("S, WATCH = 20000, (0, 4, 5, 11, 14)", "S, WATCH = 21000, (0, 4, 5, 11, 14)"),
]
for a, b in R:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
n = s.count('1045')
assert n == 12, n
s = s.replace('1045', '1450')
assert '1045' not in s and '20000' not in s
open('check_1450_b095.py', 'w').write(s)
s = open('check_1045_tput.py').read()
a0 = s[s.index('# 2026-12-29 10:45 check, item 1'):s.index("if len(sys.argv) > 1:")]
b0 = """# 2026-12-29 14:50 check, item 1: throughput (perf/tokens_per_sec, one record per 10 steps) in wall-clock windows over the
# whole 10:45 check period and up to now, to see whether the 10:45 check chains (A-F, two nice-19 jobs), chain D alone and
# the red team's read-only GETs slowed training. Windows in instance local time (month-day h:m:s), records after step 20030
# (the end of the 10:45 export, so the first window may hold no record). Window medians are compared with a two-sided
# Mann-Whitney test (normal approximation with tie correction) against the quiet window, which leaves out the red team's
# period; neighbouring records are autocorrelated, so z and p are a reference only (06:40 red-team minor 10).
W = [('12-29 10:46:00', '12-29 10:53:13', 'pre', '10:45 check light reads (val, rec, tput; the 18000 cache at 10:52:55)'),
     ('12-29 10:53:13', '12-29 11:40:29', 'two', '10:45 chains A-F (two nice-19 jobs)'),
     ('12-29 11:40:29', '12-29 12:07:02', 'one', 'chain D alone (did201 to 12:06:26, clean32, reread, reread2)'),
     ('12-29 12:07:02', '12-29 12:15:59', 'post', 'no side job (light terminal commands only)'),
     ('12-29 12:15:59', '12-29 12:39:23', 'rt', 'red team read-only GETs 12:15:59-12:39:23 (not in the quiet window)'),
     ('12-29 12:39:23', '12-29 14:56:00', 'quiet', 'no side job (light terminal commands only; decisions sync about 12:50)'),
     ('12-29 14:56:00', '12-29 23:59:59', 'now', '14:50 check jobs')]
"""
s = s.replace(a0, b0)
for a, b in [("r['step'] > 19050]", "r['step'] > 20030]"), ("print('all after 19050:", "print('all after 20030:")]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
assert '19050' not in s and '1045' not in s
open('check_1450_tput.py', 'w').write(s)
for f in ('check_1450_heads.py', 'check_1450_b095.py', 'check_1450_tput.py'):
    t = open(f).read(); ast.parse(t)
    print(f, len(t.encode()), chr(96) in t, '$' + '{' in t, t.count(chr(92)))
