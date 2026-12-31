import json, ast, sys
import numpy as np
# 2026-12-29 02:35 check: the registered 'cf <= pos' test (00:50 decision). For each step given, the paired difference
# cf - pos over the windows of ablate4v2_<step>_cf-pos.json (8 windows x 5 domains = 40), its standard error, and the
# verdict: fails only if the difference is > 0 by more than 2 SE; 0 < difference <= 2 SE is 'indistinguishable' (treated as
# holding); <= 0 holds.
for step in sys.argv[1:]:
    d = json.load(open('/root/autodl-tmp/lm05b_agents/ablate4v2_%s_cf-pos.json' % step))
    r = d['res']
    if isinstance(r, str):
        r = ast.literal_eval(r)
    keys = sorted(set(r['cf']) & set(r['pos']))
    x = np.array([r['cf'][k] - r['pos'][k] for k in keys])
    mu, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    verdict = 'fails' if (mu > 0 and mu > 2 * se) else ('indistinguishable (treated as holding)' if mu > 0 else 'holds')
    print('%s: %d windows, cf - pos %+.5f +- %.5f (%.1f SE), cf > pos in %d windows -> cf <= pos %s' % (
        step, len(x), mu, se, mu / se if se > 0 else float('nan'), int((x > 0).sum()), verdict))
