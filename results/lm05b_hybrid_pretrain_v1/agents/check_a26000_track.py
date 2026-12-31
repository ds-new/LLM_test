# 2026-12-30 12:45 check: derived for the anneal measurement check N = 26000 by mk_anneal.py as a new file.
# New file (no source): the small table of the 00:55 decision, item 1.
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
import argparse, ast, json, os, re, sys
N, P, H = 26000, 25000, 25500
L, PL, PR = 'a26000', 'a25000', 25000     # this check's label, the previous check's label and N
ROWS = (22889, 23000, 24000, 25000, 26000)                         # the table's rows after this check
NEW = (26000,)                           # rows this check adds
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
