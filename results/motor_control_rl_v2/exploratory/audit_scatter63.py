"""How much does the audit's prediction for F-DES depend on the eight deviations it drew? (exploratory, 2026-12-27, after the analysis)
The registered audit places each answer at the optimum of a check plus one of eight deviations, drawn with a fixed seed from the deviations of the starting policy.
This script repeats the prediction with all registered deviations, with none, and with 20,000 other draws of eight. Everything is read off the audit's own curve
(81 factors, 100 training tasks). usage: python audit_scatter63.py SAMPLES_JSONL|DEVIATIONS_JSON AUDIT_TRAIN_JSON OUT_JSON"""
import json, sys
from statistics import median
import numpy as np
src, audit, out = sys.argv[1:4]
if src.endswith('.jsonl'):
    T = []
    for r in map(json.loads, filter(str.strip, open(src))):
        if r.get('family') != 'F-DES': continue
        ks = [a['diag']['effective_margin'] for a in r['answers'] if not a.get('infra') and not a.get('format_error') and isinstance(a.get('diag'), dict) and a['diag'].get('effective_margin') is not None]
        if len(ks) >= 2: T += [k - median(ks) for k in ks]
else: T = json.load(open(src))['deviations']
T = np.round(np.array(T, float), 6); A = json.load(open(audit))['F-DES']; c = A['detail']['curve']; k, e = np.array([x['k'] for x in c]), np.array([x['e'] for x in c]); lo, hi = A['x_lo'][0], A['x_hi'][0]
E = lambda x: float(np.interp(x, k, e, left=0, right=0).mean()); pair = lambda d: dict(c_lo=E(lo + d), c_hi=E(hi + d), difference=E(lo + d) - E(hi + d))
rng = np.random.default_rng(20261227); S = np.array([pair(rng.choice(T, 8, replace=False))['difference'] for _ in range(20000)]); obs, pi = 0.19775, A['prediction']['pi']
res = dict(optimum=dict(c_lo=lo, c_hi=hi), registered=dict(c_lo=A['e_pred']['lo'], c_hi=A['e_pred']['hi'], difference=A['prediction']['d_pred'], interval=pi), n_deviations=len(T), rms_all=float(np.sqrt((T ** 2).mean())), rms_registered_eight=float(np.sqrt(np.square(A['deltas']).mean())),
           all_deviations=pair(T), no_scatter=pair(np.zeros(1)), other_draws=dict(mean=float(S.mean()), q05=float(np.quantile(S, .05)), q50=float(np.quantile(S, .5)), q95=float(np.quantile(S, .95)), share_inside_registered_interval=float(((S >= pi[0]) & (S <= pi[1])).mean()), share_within_0015_of_observed=float((abs(S - obs) <= .015).mean())), deviations=T.tolist())
json.dump(res, open(out, 'w'), indent=1); print(json.dumps({a: b for a, b in res.items() if a != 'deviations'}, indent=1))
