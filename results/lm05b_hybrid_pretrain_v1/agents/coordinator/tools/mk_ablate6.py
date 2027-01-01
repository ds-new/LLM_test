import sys
# Make check_0600_ablate6.py from check_0200_ablate5.py: single-head variants floorall_h<k> and zero_h<k> for any head k (03:10 decision, item 2).
src, dst = sys.argv[1], sys.argv[2]
t = open(src, encoding='utf-8').read()
reps = [
    ("    elif ST['v'] in ('floorall_h0', 'floorall5'):\n        hs = [0] if ST['v'] == 'floorall_h0' else WATCH\n",
     "    elif ST['v'].startswith('floorall'):\n        hs = WATCH if ST['v'] == 'floorall5' else [int(ST['v'][len('floorall_h'):])]\n"),
    ("    if ST['v'] == 'zero_h0':\n        o = o.clone(); o[:, :, [0]] = 0.0\n",
     "    if ST['v'].startswith('zero_h'):\n        o = o.clone(); o[:, :, [int(ST['v'][len('zero_h'):])]] = 0.0\n"),
    ("floorall_h0 / floorall5 = every position of head 0 / heads 0,4,5,11,14 set to the -20 floor",
     "floorall_h<k> / floorall5 = every position of head k / heads 0,4,5,11,14 set to the -20 floor"),
    ("zero_h0 = head 0 output zeroed", "zero_h<k> = head k output zeroed"),
    ("'/root/autodl-tmp/lm05b_agents/ablate5_%d_%s.json'", "'/root/autodl-tmp/lm05b_agents/ablate6_%d_%s.json'"),
]
for a, b in reps:
    assert t.count(a) == 1, a
    t = t.replace(a, b)
open(dst, 'w', encoding='utf-8').write(t)
print(dst, 'written')
