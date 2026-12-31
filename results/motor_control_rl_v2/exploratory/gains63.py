"""Exploratory description, 2026-12-26, after the registered analysis had been written: where do the trained policies end up in F-TUN? Each of the seven gains in the JSON is
divided by the textbook gain of the same task (the rule that the warm start taught: current loop 900/s, speed loop 100 J/psi, 3750 J/psi and 150/s). The machine data are
the values that the starting policy copied from the prompt (most frequent value over its 16 answers to the task). usage: python gains63.py RUNS OUT_JSON"""
import collections, json, re, sys
from pathlib import Path
import numpy as np
root, out = Path(sys.argv[1]), Path(sys.argv[2]); ARMS = {'C-hi': range(42, 47), 'C-lo': range(42, 47), 'C-mf-topk': range(42, 45), 'C-mf-rand': range(42, 45)}
G = ['current_tracking_per_s', 'ki_current_v_per_a_s', 'kp_d_v_per_a', 'kp_q_v_per_a', 'kp_speed_a_per_rad_s', 'ki_speed_a_per_rad', 'speed_tracking_per_s']; P = ['rs_ohm', 'ld_h', 'lq_h', 'psi_f_wb', 'inertia_kgm2']
rows = lambda n: [r for x in open(root / f'{n}-t1/test/samples.jsonl') for r in [json.loads(x)] if r['family'] == 'F-TUN']; seen = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for n in ('pre-hi', 'pre-lo'):
    for r in rows(n):
        for a in r['answers']:
            for k in P:
                m = re.search(rf'^{k}=([0-9.eE+-]+)\s*$', a['raw_output'] or '', re.M)
                if m: seen[r['uid']][k][m[1]] += 1
ref = {}
for u, s in seen.items():
    if all(k in s for k in P): q = {k: float(s[k].most_common(1)[0][0]) for k in P}; j = q['inertia_kgm2'] / q['psi_f_wb']; ref[u] = [900, 900 * q['rs_ohm'], 900 * q['ld_h'], 900 * q['lq_h'], 100 * j, 3750 * j, 150]
res = dict(tasks_with_reference=len(ref), gains=G, runs={})
for n in ['pre-hi', 'pre-lo', *(f'post-{a}-{s}' for a, S in ARMS.items() for s in S)]:
    X = []
    for r in rows(n):
        if r['uid'] not in ref: continue
        for a in r['answers']:
            if a['infra'] or a['format_error']: continue
            try: g = json.loads(a['extracted_text'])['gains']; X.append([float(g[k]) / b for k, b in zip(G, ref[r['uid']])])
            except Exception: continue
    X = np.array(X); res['runs'][n] = dict(answers=len(X), median=[float(v) for v in np.median(X, 0)], p25=[float(v) for v in np.percentile(X, 25, axis=0)], p75=[float(v) for v in np.percentile(X, 75, axis=0)])
out.write_text(json.dumps(res, indent=1)); print(len(ref), 'tasks;', 'run: ' + ' | '.join(G))
for n, r in res['runs'].items(): print(n.ljust(18), r['answers'], ' '.join(f'{m:8.3g} [{a:.2g},{b:.2g}]' for m, a, b in zip(r['median'], r['p25'], r['p75'])))
