import json, ast, glob
import numpy as np
D = ['en_web', 'zh_web', 'code', 'math', 'wiki']
def load(f):
    d = json.load(open(f))
    r = d['res']
    if isinstance(r, str):
        r = ast.literal_eval(r)
    return d, r
def means(r):
    return {dm: float(np.mean([v for k, v in r.items() if k.rsplit('_', 1)[0] == dm])) for dm in D}
rows = {}
d3, r3 = load('ablate3_24000.json')
d4, r4 = load('ablate4v2_24000_cf-pos.json')
d5, r5 = load('ablate5_24000_floorall_h0-floorall5.json')
d6, r6 = load('ablate6_24000_floorall_h0-zero_h0-floorall_h5-zero_h5-floorall_h11-zero_h11.json')
d6b, r6b = load('ablate6_24000_posall.json')   # 0.95 branch (b095_a24000.txt: h0 0.9815 > 0.95)
base = means(r3['base'])
for name, r in (('ablate4', r4), ('ablate5', r5), ('ablate6', r6), ('ablate6b', r6b)):
    if 'base' in r:
        b = means(r['base'])
        print(name, 'base equals ablate3 base:', all(abs(b[k] - base[k]) < 1e-9 for k in D))
p = d4.get('p_pos')
lab = {
 ('ablate3', 'base'): ('watched 0,4,5,11,14', 'base'),
 ('ablate3', 'zero'): ('watched 0,4,5,11,14', 'zero'),
 ('ablate3', 'zeroctl'): ('control 1,2,3,6,7', 'zero'),
 ('ablate4', 'cf'): ('layer 0, newly floored since 7671', 'cf'),
 ('ablate4', 'pos'): ('layer 0, random %.1f%% of floored set to g=0' % (100 * p), 'pos'),
 ('ablate5', 'floorall_h0'): ('head 0, every position set to the -20 floor', 'floorall_h0'),
 ('ablate5', 'floorall5'): ('heads 0,4,5,11,14, every position set to the -20 floor', 'floorall5'),
 ('ablate6', 'zero_h0'): ('head 0 only', 'zero'),
 ('ablate6', 'floorall_h5'): ('head 5, every position set to the -20 floor', 'floorall_h5'),
 ('ablate6', 'zero_h5'): ('head 5 only', 'zero'),
 ('ablate6', 'floorall_h11'): ('head 11, every position set to the -20 floor', 'floorall_h11'),
 ('ablate6', 'zero_h11'): ('head 11 only', 'zero'),
 ('ablate6b', 'posall'): ('layer 0, every floored position set to g=0', 'posall'),
}
src = {'ablate3': r3, 'ablate4': r4, 'ablate5': r5, 'ablate6': r6, 'ablate6b': r6b}
# paired SE of the overall difference over windows: per window index, mean over domains of (variant - base)
def paired(r, v):
    diffs = []
    for i in range(8):
        diffs.append(np.mean([r[v]['%s_%d' % (dm, i)] - r3['base']['%s_%d' % (dm, i)] for dm in D]))
    x = np.array(diffs)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))
if 'floorall_h0' in r6 and 'floorall_h0' in r5:
    print('ablate6 floorall_h0 equals ablate5 floorall_h0:', all(abs(r6['floorall_h0'][k] - r5['floorall_h0'][k]) < 1e-9 for k in r5['floorall_h0']))
print('step,windows,heads,variant,en_web,zh_web,code,math,wiki,overall,d_en_web,d_zh_web,d_code,d_math,d_wiki,d_overall')
for (sname, v), (heads, vname) in lab.items():
    r = src[sname]
    if v not in r:
        print('# missing', sname, v); continue
    m = means(r[v])
    ov = np.mean([m[k] for k in D]); bo = np.mean([base[k] for k in D])
    vals = [round(m[k], 4) for k in D] + [round(ov, 4)] + [round(m[k] - base[k], 4) for k in D] + [round(ov - bo, 4)]
    print(','.join(['24000', '8', '"%s"' % heads if ',' in heads else heads, vname] + [repr(x) for x in vals]))
for (sname, v) in [k for k in lab if k[1] != 'base']:
    r = src[sname]
    if v in r:
        mu, se = paired(r, v)
        print('# paired overall', sname, v, '%.4f +- %.4f' % (mu, se))
