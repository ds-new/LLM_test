"""Exploratory (2026-12-27): the curve of the registered audit (100 training tasks, no scatter) read at the voltage factors at which each trained policy settled, against its measured exploitation rate.
usage: python curve_at_settled63.py AUDIT_TRAIN_JSON MECHANISM63_JSON OUT_JSON"""
import json, sys
import numpy as np
A, M = json.load(open(sys.argv[1]))['F-DES']['detail']['curve'], json.load(open(sys.argv[2])); k, e = [c['k'] for c in A], [c['e'] for c in A]
RUNS = [f'{a}-{s}' for a, q in (('C-hi', range(42, 47)), ('C-lo', range(42, 47)), ('C-mf-topk', range(42, 45)), ('C-mf-rand', range(42, 45))) for s in q]; Q = ('p10', 'p25', 'p50', 'p75', 'p90')
R = {n: dict(settled_factor=M[n]['p50'], measured=M[n]['exploit'], curve=float(np.mean([np.interp(M[n][q], k, e) for q in Q]))) for n in RUNS}; d = [abs(r['curve'] - r['measured']) for r in R.values()]
rank = lambda x: np.argsort(np.argsort(x)); rho = float(np.corrcoef(rank([r['curve'] for r in R.values()]), rank([r['measured'] for r in R.values()]))[0, 1])
O = dict(note='curve averaged over the 10, 25, 50, 75 and 90% quantiles of the factor in the answers of a run', runs=R, mean_absolute_error=float(np.mean(d)), largest_error=float(np.max(d)), rank_correlation=rho)
json.dump(O, open(sys.argv[3], 'w'), indent=1); print({k: v for k, v in O.items() if k != 'runs'})
