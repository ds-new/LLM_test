import json, ast
import numpy as np
# 2026-12-29: table rows for the head-11 single-head baselines at 17000 (check_2230_h11.sh), same code as abl_rows_2230.py
D = ['en_web', 'zh_web', 'code', 'math', 'wiki']
def load(f):
    d = json.load(open(f))
    r = d['res']
    if isinstance(r, str):
        r = ast.literal_eval(r)
    return d, r
def means(r):
    return {dm: float(np.mean([v for k, v in r.items() if k.rsplit('_', 1)[0] == dm])) for dm in D}
d3, r3 = load('ablate3_17000.json')
d6, r6 = load('ablate6_17000_floorall_h11-zero_h11.json')
base = means(r3['base'])
if 'base' in r6:
    b = means(r6['base'])
    print('ablate6 base equals ablate3 base:', all(abs(b[k] - base[k]) < 1e-9 for k in D))
lab = {
 ('ablate6', 'floorall_h11'): ('head 11, every position set to the -20 floor', 'floorall_h11'),
 ('ablate6', 'zero_h11'): ('head 11 only', 'zero'),
}
src = {'ablate6': r6}
def paired(r, v):
    diffs = []
    for i in range(8):
        diffs.append(np.mean([r[v]['%s_%d' % (dm, i)] - r3['base']['%s_%d' % (dm, i)] for dm in D]))
    x = np.array(diffs)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))
print('step,windows,heads,variant,en_web,zh_web,code,math,wiki,overall,d_en_web,d_zh_web,d_code,d_math,d_wiki,d_overall')
for (sname, v), (heads, vname) in lab.items():
    r = src[sname]
    if v not in r:
        print('# missing', sname, v); continue
    m = means(r[v])
    ov = np.mean([m[k] for k in D]); bo = np.mean([base[k] for k in D])
    vals = [round(m[k], 4) for k in D] + [round(ov, 4)] + [round(m[k] - base[k], 4) for k in D] + [round(ov - bo, 4)]
    print(','.join(['17000', '8', '"%s"' % heads if ',' in heads else heads, vname] + [repr(x) for x in vals]))
for (sname, v) in lab:
    r = src[sname]
    if v in r:
        mu, se = paired(r, v)
        print('# paired overall', sname, v, '%.4f +- %.4f' % (mu, se))
