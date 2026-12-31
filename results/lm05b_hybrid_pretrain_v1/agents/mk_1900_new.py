# 2026-12-29 19:00 check: writes check_1900_heads.py, check_1900_b095.py and check_1900_tput.py from the 14:50 versions (exact replacements)
import ast, os
for f in ('check_1900_heads.py', 'check_1900_b095.py', 'check_1900_tput.py'):
    assert not os.path.exists(f), 'exists: ' + f
s = open('check_1450_heads.py').read()
NEWAC = r"""AC19 = json.load(open(D + 'a_cache_1450.json'))
AS = (19000, 20000, 21000, 22000)
A = {}
for l, v in AC19['19000'].items():
    if int(l) > 0:
        A[(19000, int(l))] = v['A']
P14, line14 = {}, None
for ln in open(D + 'heads_1450.log'):
    m_ = re.match(r'L(\d+) h(\d+) share .*\| A 18000/19000/20000/21000 (\S+) (\S+) (\S+) (\S+) \(', ln)
    if m_:
        P14[(int(m_.group(1)), int(m_.group(2)))] = m_.group(4)
    elif 'vs checkpoint 19000: max |A difference|' in ln:
        line14 = ln.strip()
bad = [(l, h) for (l, h), t in sorted(P14.items()) if '%.2f' % A[(19000, l)][h] != t]
print('a_cache_1450.json 19000 A vs the 19000 values printed in heads_1450.log (two decimals): %d heads compared, %d differ %s' % (len(P14), len(bad), bad[:5]))
print('14:50 comparison of a_cache_1450.json with checkpoint 19000 (heads_1450.log):', line14)"""
R = [
 ("import json, torch\n", "import json, re, torch\n# 2026-12-29 19:00 check (step 22000): FS has 13 checkpoints (22000 added); A at 19000/20000/21000/22000: 19000 from a_cache_1450.json (checkpoint 19000 was deleted by the 22000 save; cached 15:03), 20000/21000/22000 from the checkpoints; with no checkpoint 19000 left, the cache is checked against the 19000 A values that check_1450_heads.py printed from the checkpoint at 14:50 (two decimals, heads_1450.log), and that run's direct comparison of the cache with checkpoint 19000 is reprinted. The step-22889 save deletes no checkpoint, so nothing is cached here. Every head with a floored position at any checkpoint is printed.\n"),
 ("FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 21000)", "FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000)"),
 ("AC18 = json.load(open(D + 'a_cache_1045.json'))\nAC19 = json.load(open(D + 'a_cache_1450.json'))\nAS = (18000, 19000, 20000, 21000)\nA = {}\nfor l, v in AC18['18000'].items():\n    if int(l) > 0:\n        A[(18000, int(l))] = v['A']", NEWAC),
 ("for s in (19000, 20000, 21000):\n    sd = torch.load", "for s in (20000, 21000, 22000):\n    sd = torch.load"),
 ("            if s == 19000:\n                worst = max(worst, max(abs(x - y) for x, y in zip(A[(s, l)], AC19['19000'][str(l)]['A']))); nl += 1",
  "            nl += 1"),
 ("print('A at 18000 from a_cache_1045.json, 19000/20000/21000 from the checkpoints; a_cache_1450.json (19000) vs checkpoint 19000: max |A difference| %.2e over %d layers' % (worst, nl))",
  "print('A at 19000 from a_cache_1450.json, 20000/21000/22000 from the checkpoints (%d layer reads)' % nl)"),
 ("layers = sorted({l for (s, l) in A if s == 21000})", "layers = sorted({l for (s, l) in A if s == 22000})"),
 ("    g0, g1 = b5(7671, l, h), b5(21000, l, h)", "    g0, g1 = b5(7671, l, h), b5(22000, l, h)"),
 ("        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f 20000 %.4f 21000 %.4f | g<-5 7671 %s 20000 %s 21000 %s | A 18000/19000/20000/21000 %s (%+.1f%%)%s' % (\n            l, h, *s, fmt(g0), fmt(b5(20000, l, h)), fmt(g1),",
  "        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f 20000 %.4f 21000 %.4f 22000 %.4f | g<-5 7671 %s 21000 %s 22000 %s | A 19000/20000/21000/22000 %s (%+.1f%%)%s' % (\n            l, h, *s, fmt(g0), fmt(b5(21000, l, h)), fmt(g1),"),
 ("print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in sorted(elig) if sh(21000, l, h) > sh(7671, l, h) + 0.05],\n      '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in sorted(elig) if sh(7671, l, h) < 0.01 and sh(21000, l, h) > 0.01])",
  "print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in sorted(elig) if sh(22000, l, h) > sh(7671, l, h) + 0.05],\n      '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in sorted(elig) if sh(7671, l, h) < 0.01 and sh(22000, l, h) > 0.01])"),
 ("print('heads with any floored position at 21000:', sum(1 for t in allheads if sh(21000, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(21000, *t) > 0.01))",
  "print('heads with any floored position at 22000:', sum(1 for t in allheads if sh(22000, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(22000, *t) > 0.01))"),
 ("print('largest A outside layer 0 at 21000:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(21000, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])",
  "print('largest A outside layer 0 at 22000:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(22000, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])"),
 ("open(D + 'heads_1450_flags.txt', 'w')", "open(D + 'heads_1900_flags.txt', 'w')"),
]
for a, b in R:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
code = '\n'.join(l for l in s.split('\n') if not l.startswith('#'))
assert 'a_cache_1045' not in code and 'AC18' not in code and 'heads_1450_flags' not in code and 'A[(18000' not in code and 'worst = max' not in code
open('check_1900_heads.py', 'w').write(s)
s = open('check_1450_b095.py').read()
R = [
 ("# 2026-12-29 14:50 check: the conditional step", "# 2026-12-29 19:00 check: the conditional step"),
 ("# the step-21000 layer-0 floored shares", "# the step-22000 layer-0 floored shares"),
 ("S, WATCH = 21000, (0, 4, 5, 11, 14)", "S, WATCH = 22000, (0, 4, 5, 11, 14)"),
]
for a, b in R:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
n = s.count('1450')
assert n == 12, n
s = s.replace('1450', '1900')
assert '1450' not in s and '21000' not in s
open('check_1900_b095.py', 'w').write(s)
s = open('check_1450_tput.py').read()
a0 = s[s.index('# 2026-12-29 14:50 check, item 1'):s.index("if len(sys.argv) > 1:")]
b0 = """# 2026-12-29 19:00 check, item 1: throughput (perf/tokens_per_sec, one record per 10 steps) in wall-clock windows over the
# whole 14:50 check period and up to now, to see whether the 14:50 check chains (A-F, two nice-19 jobs), chain D alone and
# the red team's read-only GETs slowed training. Windows in instance local time (month-day h:m:s), records after step 21050
# (the end of the 14:50 export; the step-21050 record is at 15:02:21 and the next, 21060, at 15:04:48, so the first window
# holds no record). The quiet window starts after the red team's period (16:27:11-16:50:57, left out); 16:17:32-16:27:11
# held only a light throughput read (16:21) and is kept as a window of its own. Window medians are compared with a two-sided
# Mann-Whitney test (normal approximation with tie correction) against the quiet window; neighbouring records are
# autocorrelated, so z and p are a reference only (06:40 red-team minor 10).
W = [('12-29 14:56:00', '12-29 15:04:03', 'pre', '14:50 check light reads (val, rec, tput; the 19000 cache at 15:03:47)'),
     ('12-29 15:04:03', '12-29 15:57:18', 'two', '14:50 chains A-F (two nice-19 jobs)'),
     ('12-29 15:57:18', '12-29 16:17:32', 'one', 'chain D alone (did201, clean32, reread, reread2)'),
     ('12-29 16:17:32', '12-29 16:27:11', 'post', 'no side job (a light throughput read at 16:21)'),
     ('12-29 16:27:11', '12-29 16:50:57', 'rt', 'red team read-only GETs 16:27:11-16:50:57 (not in the quiet window)'),
     ('12-29 16:50:57', '12-29 19:00:00', 'quiet', 'no side job (light terminal commands only; decisions sync about 17:06)'),
     ('12-29 19:00:00', '12-29 23:59:59', 'now', '19:00 check jobs')]
"""
s = s.replace(a0, b0)
for a, b in [("r['step'] > 20030]", "r['step'] > 21050]"), ("print('all after 20030:", "print('all after 21050:")]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
assert '20030' not in s and '1450' not in s and '10:45 check' not in s
open('check_1900_tput.py', 'w').write(s)
for f in ('check_1900_heads.py', 'check_1900_b095.py', 'check_1900_tput.py'):
    t = open(f).read(); ast.parse(t)
    print(f, len(t.encode()), chr(96) in t, '$' + '{' in t, t.count(chr(92)))
