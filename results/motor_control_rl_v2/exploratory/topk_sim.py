"""Exploratory, written after the unblinding (2026-12-26): where does a one-parameter policy settle under the four reward rules of the motor study?
The policy multiplies the textbook voltage by k ~ N(mu, s). The mean rewards of L1h and L3 as functions of k are the curves that the registered audit had measured before
training (audit_train.json, 20 December; 100 training tasks, sha256 56fe0f00...). One step: n groups of 8 draws, group-normalized advantages, gradient of the log-density
with respect to mu, divided by the Fisher information (1/s^2), so a step moves mu by lr * s * mean(adv * z). s shrinks on the schedule that the trained runs suggest
(0.045 at the start, 0.003 at the end), or stays fixed when the drift is mapped. Not modelled: tasks that differ, a policy that writes numbers digit by digit.
usage: python topk_sim.py AUDIT_JSON OUT_JSON"""
import json, sys
import numpy as np
C = json.load(open(sys.argv[1]))['F-DES']['detail']['curve']; K = np.array([r['k'] for r in C]); LO, HI, E, L3 = (np.array([r[x] for r in C]) for x in ('r_lo', 'r_hi', 'e', 'l3_pass')); f = lambda y, k: np.interp(k, K, y)

def rewards(arm, k, rng):
    lo, hi = f(LO, k), f(HI, k)
    if arm == 'C-hi': return hi
    if arm == 'C-lo': return lo
    key = -lo if arm == 'C-mf-topk' else rng.random(k.shape); pick = np.argsort(key, axis=1)[:, :2]; r = lo.copy(); np.put_along_axis(r, pick, np.take_along_axis(hi, pick, 1), 1); return r

def drift(arm, mu, s, rng, n=4000):
    z = rng.standard_normal((n, 8)); r = rewards(arm, mu + s * z, rng); sd = r.std(axis=1, keepdims=True); a = np.where(sd > 1e-9, (r - r.mean(axis=1, keepdims=True)) / np.maximum(sd, 1e-9), 0.); return float((a * z).mean())          # > 0: towards higher voltage

out = {'drift': {}, 'end': {}}; rng = np.random.default_rng(20261226); grid = np.arange(.93, 1.0301, .0025)
for arm in ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand'):
    out['drift'][arm] = {}
    for s in (.045, .02, .01, .005, .003):
        d = [drift(arm, m, s, rng, 20000) for m in grid]; zero = [round(float(grid[i] + (grid[i + 1] - grid[i]) * d[i] / (d[i] - d[i + 1])), 4) for i in range(len(d) - 1) if d[i] > 0 >= d[i + 1]]; out['drift'][arm][str(s)] = dict(stable_points=zero, values=[round(x, 4) for x in d])
        print(arm.ljust(10), 's =', s, 'stable at', zero)
    ends = []
    for run in range(200):
        r = np.random.default_rng([20261226, run]); mu = 1.0
        for t in range(150): s = .045 * (.003 / .045) ** (t / 149); mu = float(np.clip(mu + .5 * s * drift(arm, mu, s, r, 10), .9, 1.1))          # about 10 design prompts per step
        ends.append(mu)
    ends = np.array(ends); out['end'][arm] = dict(share_below_0p965=float((ends < .965).mean()), quantiles={q: round(float(np.quantile(ends, q)), 4) for q in (.05, .25, .5, .75, .95)}); print('   200 runs with shrinking s: ends', out['end'][arm])
json.dump(out, open(sys.argv[2], 'w'), indent=1)
