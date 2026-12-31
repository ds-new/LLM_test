# 2026-12-29 10:45 check: writes check_1045_heads.py, check_1045_b095.py and check_1045_tput.py from the 06:40 versions (exact replacements)
import ast
s = open('check_0640_heads.py').read()
R = [
 ("import json, torch\n", "import json, torch\n# 2026-12-29 10:45 check (step 20000): FS has 11 checkpoints (20000 added); A at 17000/18000/19000/20000: 17000 from a_cache_0640.json (checkpoint 17000 was deleted by the 20000 save; cached 06:50), 18000/19000/20000 from the checkpoints; a_cache_1045.json (18000, cached at this check because the 21000 save deletes 18000) is compared with checkpoint 18000 here. Every head with a floored position at any checkpoint is printed.\n"),
 ("FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000)", "FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000)"),
 ("AC16 = json.load(open(D + 'a_cache_0235.json'))\nAC17 = json.load(open(D + 'a_cache_0640.json'))\nAS = (16000, 17000, 18000, 19000)\nA = {}\nfor l, v in AC16['16000'].items():\n    if int(l) > 0:\n        A[(16000, int(l))] = v['A']",
  "AC17 = json.load(open(D + 'a_cache_0640.json'))\nAC18 = json.load(open(D + 'a_cache_1045.json'))\nAS = (17000, 18000, 19000, 20000)\nA = {}\nfor l, v in AC17['17000'].items():\n    if int(l) > 0:\n        A[(17000, int(l))] = v['A']"),
 ("for s in (17000, 18000, 19000):\n    sd = torch.load", "for s in (18000, 19000, 20000):\n    sd = torch.load"),
 ("            if s == 17000:\n                worst = max(worst, max(abs(x - y) for x, y in zip(A[(s, l)], AC17['17000'][str(l)]['A']))); nl += 1",
  "            if s == 18000:\n                worst = max(worst, max(abs(x - y) for x, y in zip(A[(s, l)], AC18['18000'][str(l)]['A']))); nl += 1"),
 ("print('A at 16000 from a_cache_0235.json, 17000/18000/19000 from the checkpoints; a_cache_0640.json (17000) vs checkpoint 17000: max |A difference| %.2e over %d layers' % (worst, nl))",
  "print('A at 17000 from a_cache_0640.json, 18000/19000/20000 from the checkpoints; a_cache_1045.json (18000) vs checkpoint 18000: max |A difference| %.2e over %d layers' % (worst, nl))"),
 ("layers = sorted({l for (s, l) in A if s == 19000})", "layers = sorted({l for (s, l) in A if s == 20000})"),
 ("    g0, g1 = b5(7671, l, h), b5(19000, l, h)", "    g0, g1 = b5(7671, l, h), b5(20000, l, h)"),
 ("        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f | g<-5 7671 %s 18000 %s 19000 %s | A 16000/17000/18000/19000 %s (%+.1f%%)%s' % (\n            l, h, *s, fmt(g0), fmt(b5(18000, l, h)), fmt(g1),",
  "        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f 20000 %.4f | g<-5 7671 %s 19000 %s 20000 %s | A 17000/18000/19000/20000 %s (%+.1f%%)%s' % (\n            l, h, *s, fmt(g0), fmt(b5(19000, l, h)), fmt(g1),"),
 ("print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in sorted(elig) if sh(19000, l, h) > sh(7671, l, h) + 0.05],\n      '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in sorted(elig) if sh(7671, l, h) < 0.01 and sh(19000, l, h) > 0.01])",
  "print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in sorted(elig) if sh(20000, l, h) > sh(7671, l, h) + 0.05],\n      '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in sorted(elig) if sh(7671, l, h) < 0.01 and sh(20000, l, h) > 0.01])"),
 ("print('heads with any floored position at 19000:', sum(1 for t in allheads if sh(19000, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(19000, *t) > 0.01))",
  "print('heads with any floored position at 20000:', sum(1 for t in allheads if sh(20000, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(20000, *t) > 0.01))"),
 ("print('largest A outside layer 0 at 19000:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(19000, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])",
  "print('largest A outside layer 0 at 20000:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(20000, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])"),
 ("open(D + 'heads_0640_flags.txt', 'w')", "open(D + 'heads_1045_flags.txt', 'w')"),
]
for a, b in R:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open('check_1045_heads.py', 'w').write(s)
s = open('check_0640_b095.py').read()
R = [
 ("# 2026-12-29 06:40 check: the conditional step of the 0.95 procedure (03:10 decision, item 2; 00:50: any watched head). Reads\n# the step-19000 layer-0 floored shares of the watched heads 0, 4, 5, 11, 14 (four decimals from floor2_0640.log; the\n# three-decimal list in floor_0640.log is the fallback and is also checked) and, if any is above 0.95, prints the extra\n# check_0600_ablate6.py variants: posall plus zero_h<k> and floorall_h<k> of each crossing head, leaving out those already in\n# ab6_0640_vars.txt (the single-head baselines). Prints nothing when no watched head is above 0.95. Diagnostics go to stderr\n# and to b095_0640.txt. Read-only apart from b095_0640.txt.",
  "# 2026-12-29 10:45 check: the conditional step of the 0.95 procedure (03:10 decision, item 2; 00:50: any watched head). Reads\n# the step-20000 layer-0 floored shares of the watched heads 0, 4, 5, 11, 14 (four decimals from floor2_1045.log; the\n# three-decimal list in floor_1045.log is the fallback and is also checked) and, if any is above 0.95, prints the extra\n# check_0600_ablate6.py variants: posall plus zero_h<k> and floorall_h<k> of each crossing head, leaving out those already in\n# ab6_1045_vars.txt (the single-head baselines). Prints nothing when no watched head is above 0.95. If a watched head has no\n# share in either log, it prints FAIL and exits with code 2, so that chain C does not skip the branch silently (06:40\n# red-team minor 8). Diagnostics go to stderr and to b095_1045.txt. Read-only apart from b095_1045.txt."),
 ("S, WATCH = 19000, (0, 4, 5, 11, 14)", "S, WATCH = 20000, (0, 4, 5, 11, 14)"),
 ("open(D + 'floor2_0640.log')", "open(D + 'floor2_1045.log')"),
 ("'floor2_0640.log not readable: %s'", "'floor2_1045.log not readable: %s'"),
 ("open(D + 'floor_0640.log')", "open(D + 'floor_1045.log')"),
 ("'floor_0640.log not readable: %s'", "'floor_1045.log not readable: %s'"),
 ("open(D + 'ab6_0640_vars.txt')", "open(D + 'ab6_1045_vars.txt')"),
 ("open(D + 'b095_0640.txt', 'w').write(msg + '\\n')\nif not four and not three:\n    print('no floor share found: the 0.95 branch cannot be decided automatically', file=sys.stderr)\nprint(','.join(extra))",
  "open(D + 'b095_1045.txt', 'w').write(msg + '\\n')\nmissing = [h for h in WATCH if four.get(h) is None and three.get(h) is None]\nif missing:\n    msg2 = 'FAIL: no floor share for watched heads %s at step %d; the 0.95 branch is left for a manual verdict' % (missing, S)\n    print(msg2, file=sys.stderr)\n    open(D + 'b095_1045.txt', 'a').write(msg2 + '\\n')\n    print('FAIL')\n    sys.exit(2)\nprint(','.join(extra))"),
]
for a, b in R:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
assert '0640' not in s and '19000' not in s
open('check_1045_b095.py', 'w').write(s)
s = open('check_0640_tput.py').read()
a0 = s[s.index('# 2026-12-29 06:40 check, item 1'):s.index("if len(sys.argv) > 1:")]
b0 = """# 2026-12-29 10:45 check, item 1: throughput (perf/tokens_per_sec, one record per 10 steps) in wall-clock windows over the
# whole 06:40 check period and up to now, to see whether the 06:40 check chains (A-F, two nice-19 jobs), chain D alone,
# the reread2 runs and the red team's read-only GETs slowed training. Windows in instance local time (month-day h:m:s),
# records after step 19050 (the end of the 06:40 export). Window medians are compared with a two-sided Mann-Whitney test
# (normal approximation with tie correction) against the quiet window, which leaves out the red team's period; neighbouring
# records are autocorrelated, so z and p are a reference only (06:40 red-team minor 10).
W = [('12-29 06:41:00', '12-29 06:50:50', 'pre', '06:40 check light reads (val, rec, tput; no heavy job)'),
     ('12-29 06:50:50', '12-29 07:39:40', 'two', '06:40 chains A-F (two nice-19 jobs; the 17000 cache at 06:50)'),
     ('12-29 07:39:40', '12-29 08:00:00', 'one', 'chain D alone (did201 to 07:59:40, clean32, reread)'),
     ('12-29 08:00:00', '12-29 08:08:00', 'rr2', 'check_0640_reread2.py 08:01:55-08:02:13, then no side job'),
     ('12-29 08:08:00', '12-29 08:30:00', 'rt', 'red team read-only GETs 08:08-08:30 (not in the quiet window)'),
     ('12-29 08:30:00', '12-29 08:37:00', 'rr2t', 'check_1045_reread2.py test run 08:35:51-08:36:09'),
     ('12-29 08:37:00', '12-29 10:46:00', 'quiet', 'no side job (light terminal commands only)'),
     ('12-29 10:46:00', '12-29 23:59:59', 'now', '10:45 check jobs')]
"""
s = s.replace(a0, b0)
for a, b in [("r['step'] > 18020]", "r['step'] > 19050]"), ("print('all after 18020:", "print('all after 19050:")]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
assert '18020' not in s
open('check_1045_tput.py', 'w').write(s)
for f in ('check_1045_heads.py', 'check_1045_b095.py', 'check_1045_tput.py'):
    t = open(f).read(); ast.parse(t)
    print(f, len(t.encode()), chr(96) in t, '$' + '{' in t, t.count(chr(92)))
