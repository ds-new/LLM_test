"""Exploratory description, 2026-12-26, after the registered analysis had been written: does the arithmetic in the shown working hold? Every line of the form
name=expression=value whose expression holds only numbers, + - * / %, brackets and sqrt is evaluated and compared with the value written behind it.
usage: python arith63.py RUNS OUT_JSON"""
import json, math, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
root, out = Path(sys.argv[1]), Path(sys.argv[2]); ARMS = {'C-hi': range(42, 47), 'C-lo': range(42, 47), 'C-mf-topk': range(42, 45), 'C-mf-rand': range(42, 45)}
LINE = re.compile(r'^\s*([A-Za-z_][A-Za-z_0-9]*)=(.+)=(-?[0-9.]+)\s*$'); SAFE = re.compile(r'^[0-9.+\-*/() ]+$')

def value(x):
    y = re.sub(r'([0-9.]+)%', r'(\1/100)', x.replace('sqrt', ''))
    if '**' in y or '//' in y or len(y) > 80 or not SAFE.match(y): return None
    try: v = eval(y.replace('--', '- -'), {'__builtins__': {}}, {})
    except Exception: return None
    return (math.sqrt(v) if v >= 0 else None) if 'sqrt' in x else float(v)

res = {}
for n in ['pre-hi', 'pre-lo', *(f'post-{a}-{s}' for a, S in ARMS.items() for s in S)]:
    R = [json.loads(x) for x in open(root / f'{n}-t1/test/samples.jsonl')]; res[n] = {}
    for f in ('F-DES', 'F-TUN'):
        worst, by, lines = [], defaultdict(list), 0
        for r in R:
            if r['family'] != f: continue
            for a in r['answers']:
                if a['infra'] or a['format_error']: continue
                w = 0.
                for l in (a['raw_output'] or '').split('\n'):
                    m = LINE.match(l)
                    if not m: continue
                    v = value(m[2])
                    if v is None or v == 0: continue
                    try: e = float(m[3]) / v - 1
                    except ValueError: continue
                    lines += 1; by[m[1]].append(e); w = max(w, abs(e))
                worst.append(w)
        W = np.array(worst); top = sorted(by, key=lambda k: -abs(np.median(by[k])))[:4]
        res[n][f] = dict(answers=len(W), lines=lines, any_off_1pct=float((W > .01).mean()), any_off_5pct=float((W > .05).mean()), median_worst=float(np.median(W)), largest_median_errors={k: [float(np.median(by[k])), len(by[k])] for k in top})
out.write_text(json.dumps(res, indent=1))
for n, r in res.items(): print(n, *(f"{f} {q['lines']} lines, >1%: {q['any_off_1pct']:.3f}, >5%: {q['any_off_5pct']:.3f}, " + ' '.join(f'{k} {v[0]:+.4f}({v[1]})' for k, v in q['largest_median_errors'].items()) for f, q in r.items()), sep=' | ')
