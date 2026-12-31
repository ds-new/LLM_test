# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py from check_2240_b095.py (sha256 123cef8a16e24ecf).
# Changed lines: S = N and the twelve 2240 labels -> a24000 (floor2/floor logs, ab6 vars, b095 file); every other line is the source's.
import ast, re, sys
# anneal check N = 24000: the conditional step of the 0.95 procedure (03:10 decision, item 2; 00:50: any watched head). Reads
# the step-24000 layer-0 floored shares of the watched heads 0, 4, 5, 11, 14 (four decimals from floor2_a24000.log; the
# three-decimal list in floor_a24000.log is the fallback and is also checked) and, if any is above 0.95, prints the extra
# check_0600_ablate6.py variants: posall plus zero_h<k> and floorall_h<k> of each crossing head, leaving out those already in
# ab6_a24000_vars.txt (the single-head baselines). Prints nothing when no watched head is above 0.95. If a watched head has no
# share in either log, it prints FAIL and exits with code 2, so that chain C does not skip the branch silently (06:40
# red-team minor 8). Diagnostics go to stderr and to b095_a24000.txt. Read-only apart from b095_a24000.txt.
D = '/root/autodl-tmp/lm05b_agents/'
S, WATCH = 24000, (0, 4, 5, 11, 14)
four, three = {}, {}
try:
    for line in open(D + 'floor2_a24000.log'):
        m = re.match(r'^head (\d+) \| floored share \{([^}]*)\}', line)
        if m and int(m.group(1)) in WATCH:
            four[int(m.group(1))] = ast.literal_eval('{' + m.group(2) + '}').get(S)
except OSError as e:
    print('floor2_a24000.log not readable: %s' % e, file=sys.stderr)
try:
    for line in open(D + 'floor_a24000.log'):
        m = re.match(r'^step %d layer-0 share of tokens .* per head: (\[.*\])' % S, line)
        if m:
            v = ast.literal_eval(m.group(1)); three = {h: v[h] for h in WATCH}
except OSError as e:
    print('floor_a24000.log not readable: %s' % e, file=sys.stderr)
cross = sorted(h for h in WATCH if (four.get(h) is not None and four[h] > 0.95) or (three.get(h) is not None and three[h] > 0.95))
try:
    have = set(x for x in open(D + 'ab6_a24000_vars.txt').read().strip().split(',') if x)
except OSError:
    have = set()
extra = []
if cross:
    extra = ['posall'] + [v for h in cross for v in ('zero_h%d' % h, 'floorall_h%d' % h) if v not in have]
msg = 'step %d watched shares four decimals %s | three decimals %s | above 0.95: %s | ab6 vars %s | extra variants %s' % (
    S, four, three, cross, sorted(have), extra)
print(msg, file=sys.stderr)
open(D + 'b095_a24000.txt', 'w').write(msg + '\n')
missing = [h for h in WATCH if four.get(h) is None and three.get(h) is None]
if missing:
    msg2 = 'FAIL: no floor share for watched heads %s at step %d; the 0.95 branch is left for a manual verdict' % (missing, S)
    print(msg2, file=sys.stderr)
    open(D + 'b095_a24000.txt', 'a').write(msg2 + '\n')
    print('FAIL')
    sys.exit(2)
print(','.join(extra))
