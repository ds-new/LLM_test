# 2026-12-30 12:45 check: derived for the anneal measurement check N = 26000 by mk_anneal.py from check_2240_heads.py (sha256 7ecf34425cddd9c1).
# Changed lines: the checkpoint path literal wrapped by the path map; FS and AS with the anneal rows, the A cache, N as the current step, (iii) scaled by the row spacing and descriptive on a segment starting before 23000 (12-30 04:30 decision (2)), labels and heads_a26000_flags.txt; every other line is the source's.
# >>> checkpoint path map (mk_anneal.py)
# Steps <= 22889 are stage 1 (runs/a800x2_s1), later steps the anneal (runs/a800x2_anneal, same model config and
# checkpoint format); '%' on the wrapped path literal picks the directory by the step it formats.
class _CkptPath(str):
    def __mod__(self, arg):
        path = str.__mod__(self, arg)
        step = int(arg[0] if isinstance(arg, tuple) else arg)
        if step <= 22889:
            return path
        assert path.count('/runs/a800x2_s1/') == 1, path
        return path.replace('/runs/a800x2_s1/', '/runs/a800x2_anneal/')
# <<< checkpoint path map
import json, re, torch
# 2026-12-29 stage-1 end check (step 22889): FS has 14 checkpoints (22889 added); A at 20000/21000/22000/22889, all from the checkpoints (the step-22889 save deleted none, so the 19000 cache and its comparison with heads_1450.log are not needed). The last interval (22000 -> 22889) is 889 steps: the (iii) flags compare that rise scaled by 1000/889 with +0.03 (17:05 decision); (ii) (A up at three consecutive checkpoints, >= 5% in total) is cumulative and is applied as it is. Every head with a floored position at any checkpoint is printed.
# 2026-12-29 19:00 check (step 22000): FS has 13 checkpoints (22000 added); A at 19000/20000/21000/22000: 19000 from a_cache_1450.json (checkpoint 19000 was deleted by the 22000 save; cached 15:03), 20000/21000/22000 from the checkpoints; with no checkpoint 19000 left, the cache is checked against the 19000 A values that check_1450_heads.py printed from the checkpoint at 14:50 (two decimals, heads_1450.log), and that run's direct comparison of the cache with checkpoint 19000 is reprinted. The step-22889 save deletes no checkpoint, so nothing is cached here. Every head with a floored position at any checkpoint is printed.
# 2026-12-29 14:50 check (step 21000): FS has 12 checkpoints (21000 added); A at 18000/19000/20000/21000: 18000 from a_cache_1045.json (checkpoint 18000 was deleted by the 21000 save; cached 10:52), 19000/20000/21000 from the checkpoints; a_cache_1450.json (19000, cached at this check because the 22000 save deletes 19000) is compared with checkpoint 19000 here. Every head with a floored position at any checkpoint is printed.
# 2026-12-29 10:45 check (step 20000): FS has 11 checkpoints (20000 added); A at 17000/18000/19000/20000: 17000 from a_cache_0640.json (checkpoint 17000 was deleted by the 20000 save; cached 06:50), 18000/19000/20000 from the checkpoints; a_cache_1045.json (18000, cached at this check because the 21000 save deletes 18000) is compared with checkpoint 18000 here. Every head with a floored position at any checkpoint is printed.
# 2026-12-29 06:40 check (step 19000): FS has 10 checkpoints (19000 added); A at 16000/17000/18000/19000: 16000 from a_cache_0235.json (checkpoint 16000 was deleted by the 19000 save; cached 02:58), 17000/18000/19000 from the checkpoints; a_cache_0640.json (17000, cached at this check because the 20000 save deletes 17000) is compared with checkpoint 17000 here. Every head with a floored position at any checkpoint is printed (03:10 item (3); 02:35 printed 11 of 25 by an inherited threshold).
# 2026-12-29 02:35 check (step 18000): FS has 9 checkpoints (18000 added); A at 15000/16000/17000/18000, all read from the checkpoints (a_cache_1010.json holds none of these steps and is only kept for the comparison line).
# 2026-12-28 22:30 check (step 17000): FS has 8 checkpoints (17000 added); A at 14000/15000/16000/17000, the 14000 values from a_cache_1010.json (checkpoint 14000 was deleted by the 17000 save); f3, f4 and the print condition use the last checkpoints by negative index.
# Outside layer 0 at 15000 (11:15 decision, rule 1). Measurement-only flags:
# (i)   g < -5 share >= its 7671 value + 0.05;
# (ii)  A up at three consecutive checkpoints 1000 steps apart (12000, 13000, 14000, 15000) with >= 5% in total, checked only
#       for heads that have a floored position at any checkpoint or a g < -5 share >= 1% at any checkpoint. 12000 was deleted by
#       the 15000 save, so its A comes from a_cache_1010.json (13000 and 14000 are checked against their checkpoints);
# (iii) floored share up >= 0.03 at two consecutive checkpoints (13000 -> 14000 -> 15000).
# Writes the flagged heads to heads_1415_flags.txt as L:H,L:H (empty when none) for check_1010_flip.py.
D = '/root/autodl-tmp/lm05b_agents/'
C = _CkptPath('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt')
FS = (7671, 11000, 12000, 13000, 14000, 15000, 16000, 17000, 18000, 19000, 20000, 21000, 22000, 22889, 23000, 24000, 25000, 26000)
F = {s: json.load(open(D + 'floor_all_%d.json' % s)) for s in FS}
print('below_minus5_share present at', [s for s in FS if 'below_minus5_share' in F[s]])
AS = (23000, 24000, 25000, 26000)
A = {}
# anneal (00:55 item 1): A at an AS step whose checkpoint was deleted (keep_last 4) comes from the previous
# check's cache; every step's A is cached for the next check in a_cache_a26000.json
ACACHE, CACHED = 'a_cache_a25000.json', (23000, 24000)
for s in CACHED:
    A.update({(s, int(l)): v for l, v in json.load(open(D + ACACHE))[str(s)].items()})
worst, nl = 0.0, 0
for s in AS:
    if s in CACHED:
        continue
    sd = torch.load(C % s, map_location='cpu', weights_only=True, mmap=True)
    for l in range(1, 24):
        k = 'blocks.%d.mixer.A_log' % l
        if k in sd:
            A[(s, l)] = sd[k].float().exp().tolist()
            nl += 1
    del sd
print('A at 23000/24000/25000/26000: from the checkpoints except %s (from %s) (%d layer reads)' % (list(CACHED), ACACHE, nl))
json.dump({str(s): {str(l): A[(t, l)] for (t, l) in A if t == s} for s in AS}, open(D + 'a_cache_a26000.json', 'w'))
sh = lambda s, l, h: F[s]['floored_share'].get(str(l), [0.0] * 16)[h]
def b5(s, l, h):
    v = F[s].get('below_minus5_share', {}).get(str(l))
    return None if v is None else v[h]
fmt = lambda x: 'n/a' if x is None else '%.4f' % x
layers = sorted({l for (s, l) in A if s == 26000})
print('layers with A at all four steps:', all((s, l) in A for s in AS for l in layers), layers)
allheads = [(l, h) for l in layers for h in range(16)]
elig = {(l, h) for l, h in allheads if any(sh(s, l, h) > 0 for s in FS) or any((b5(s, l, h) or 0.0) >= 0.01 for s in FS)}
print('heads checked for (ii): %d of %d (a floored position or a g < -5 share >= 1%% at any of %s)' % (len(elig), len(allheads), list(FS)))
flags = []
npr = 0
for l, h in allheads:
    s = [sh(x, l, h) for x in FS]
    a = [A[(x, l)][h] for x in AS]
    g0, g1 = b5(7671, l, h), b5(26000, l, h)
    f1 = g0 is not None and g1 is not None and g1 >= g0 + 0.05
    f2 = (l, h) in elig and a[1] > a[0] and a[2] > a[1] and a[3] > a[2] and a[3] / a[0] - 1 >= 0.05
    f3 = ((s[-2] - s[-3]) * 1000 / (FS[-2] - FS[-3]) >= 0.03) and ((s[-1] - s[-2]) * 1000 / (FS[-1] - FS[-2]) >= 0.03)
    f3d = f3 and FS[-3] < 23000   # 12-30 04:30 decision (2): a (iii) segment starting before 23000 is descriptive only; flip still runs
    f4 = (l, h) == (5, 12) and (s[-1] - s[-2]) * 1000 / (FS[-1] - FS[-2]) >= 0.03
    if f1 or f2 or f3 or f4:
        flags.append((l, h, [n for n, f in (('(i) g<-5 share +5 points vs 7671', f1), ('(ii) A up three times, >= 5% in total', f2), ('(iii) share +3 points twice' + (' (descriptive: %d steps across the switch; 12-30 04:30 decision (2))' % (FS[-2] - FS[-3]) if f3d else ''), f3), ('(iii) L5 h12 +3 points again', f4)) if f]))
    if any(x > 0 for x in s) or f1 or f2 or f3 or f4 or (l, h) == (5, 12):
        npr += 1
        print('L%d h%d share 7671 %.4f 11000 %.4f 12000 %.4f 13000 %.4f 14000 %.4f 15000 %.4f 16000 %.4f 17000 %.4f 18000 %.4f 19000 %.4f 20000 %.4f 21000 %.4f 22000 %.4f 22889 %.4f 23000 %.4f 24000 %.4f 25000 %.4f 26000 %.4f | g<-5 7671 %s 25000 %s 26000 %s | A 23000/24000/25000/26000 %s (%+.1f%%)%s' % (
            l, h, *s, fmt(g0), fmt(b5(25000, l, h)), fmt(g1), ' '.join('%.2f' % x for x in a), (a[3] / a[0] - 1) * 100, ' FLAG' if (f1 or f2 or (f3 and not f3d) or f4) else (' descriptive (iii)' if f3d else '')))
print('printed %d heads (every head with a floored position at any of the %d checkpoints, plus flags and L5 h12)' % (npr, len(FS)))
print('rule of 22:50 (vs 7671): any head > its 7671 share + 0.05:', [(l, h) for l, h in sorted(elig) if sh(26000, l, h) > sh(7671, l, h) + 0.05],
      '| heads < 1% at 7671 now > 1%:', [(l, h) for l, h in sorted(elig) if sh(7671, l, h) < 0.01 and sh(26000, l, h) > 0.01])
print('heads with any floored position at 26000:', sum(1 for t in allheads if sh(26000, *t) > 0), '| above 1%:', sum(1 for t in allheads if sh(26000, *t) > 0.01))
print('measurement-only flags (11:15 rules):', flags)
print('largest A outside layer 0 at 26000:', [(round(v, 1), l, h) for v, l, h in sorted(((A[(26000, l)][h], l, h) for l in layers for h in range(16)), reverse=True)[:4]])
open(D + 'heads_a26000_flags.txt', 'w').write(','.join('%d:%d' % (l, h) for l, h, _ in flags))
