import ast, re, sys
# 2026-12-29 06:40 check: the conditional step of the 0.95 procedure (03:10 decision, item 2; 00:50: any watched head). Reads
# the step-19000 layer-0 floored shares of the watched heads 0, 4, 5, 11, 14 (four decimals from floor2_0640.log; the
# three-decimal list in floor_0640.log is the fallback and is also checked) and, if any is above 0.95, prints the extra
# check_0600_ablate6.py variants: posall plus zero_h<k> and floorall_h<k> of each crossing head, leaving out those already in
# ab6_0640_vars.txt (the single-head baselines). Prints nothing when no watched head is above 0.95. Diagnostics go to stderr
# and to b095_0640.txt. Read-only apart from b095_0640.txt.
D = '/root/autodl-tmp/lm05b_agents/'
S, WATCH = 19000, (0, 4, 5, 11, 14)
four, three = {}, {}
try:
    for line in open(D + 'floor2_0640.log'):
        m = re.match(r'^head (\d+) \| floored share \{([^}]*)\}', line)
        if m and int(m.group(1)) in WATCH:
            four[int(m.group(1))] = ast.literal_eval('{' + m.group(2) + '}').get(S)
except OSError as e:
    print('floor2_0640.log not readable: %s' % e, file=sys.stderr)
try:
    for line in open(D + 'floor_0640.log'):
        m = re.match(r'^step %d layer-0 share of tokens .* per head: (\[.*\])' % S, line)
        if m:
            v = ast.literal_eval(m.group(1)); three = {h: v[h] for h in WATCH}
except OSError as e:
    print('floor_0640.log not readable: %s' % e, file=sys.stderr)
cross = sorted(h for h in WATCH if (four.get(h) is not None and four[h] > 0.95) or (three.get(h) is not None and three[h] > 0.95))
try:
    have = set(x for x in open(D + 'ab6_0640_vars.txt').read().strip().split(',') if x)
except OSError:
    have = set()
extra = []
if cross:
    extra = ['posall'] + [v for h in cross for v in ('zero_h%d' % h, 'floorall_h%d' % h) if v not in have]
msg = 'step %d watched shares four decimals %s | three decimals %s | above 0.95: %s | ab6 vars %s | extra variants %s' % (
    S, four, three, cross, sorted(have), extra)
print(msg, file=sys.stderr)
open(D + 'b095_0640.txt', 'w').write(msg + '\n')
if not four and not three:
    print('no floor share found: the 0.95 branch cannot be decided automatically', file=sys.stderr)
print(','.join(extra))
