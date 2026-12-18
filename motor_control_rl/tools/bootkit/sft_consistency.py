#!/usr/bin/env python3
"""R4(g) report: does the SFT model's json answer agree with its own stated multipliers, and how far are answers from the
classical solution? Public prompts only (train split); no simulation. Run inside the trusted tree with the env file sourced.
Only for the SFT start model (pre-RL) or C-hi outputs; never for C-lo outputs (blinding).
usage: python sft_consistency.py PROBE_DIR [PROBE_DIR...]
"""
import json, math, os, re, sys
from collections import defaultdict
from rl.v6 import tasks, controls as C
from tasks.generators_v6.baselines import classical
tasks.configure()
train, _ = tasks.training_refs(400, 2)
PRE = re.compile(r'kp=([0-9.eE+-]+)[，,]\s*ki=([0-9.eE+-]+)[，,]\s*st=([0-9.eE+-]+)[，,]\s*wc=([0-9.eE+-]+)')
def qs(x, ps=(0.1, 0.5, 0.9)):
    x = sorted(x); return '/'.join('%.3g' % x[min(len(x) - 1, int(p * len(x)))] for p in ps) if x else '-'
def frac(x, t): return sum(v <= t for v in x) / len(x) if x else float('nan')
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(os.path.join(d, 'probe_rows.jsonl'))]
    need = {r['uid'] for r in rows}; pub = {}
    for ref in train:
        u = tasks.uid(ref)
        if u in need: pub[u] = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)['public']
        if len(pub) == len(need): break
    print('== %s rows=%d tasks=%d (public found %d)' % (d.rstrip('/').split('/')[-1], len(rows), len(need), len(pub)))
    tun_err, tun_pref, tun_n, ratio = [], 0, 0, defaultdict(list)
    des, est = [], defaultdict(list)
    near, grp3 = [], defaultdict(set)   # R4(c) near-default (<1% on every gain); R4(b) distinct answers at 3 significant figures
    def sig3(o): return json.dumps(o, sort_keys=True) if not isinstance(o, dict) else json.dumps({k: sig3(v) for k, v in sorted(o.items())})
    def r3(o): return {k: r3(v) for k, v in o.items()} if isinstance(o, dict) else (float('%.3g' % o) if isinstance(o, (int, float)) else o)
    for r in rows:
        if not r.get('canon') or r['uid'] not in pub: continue
        p, obj = pub[r['uid']], json.loads(r['canon'])
        grp3[(r['family'], r['uid'])].add(json.dumps(r3(obj), sort_keys=True))
        if r['family'] == 'F-TUN' and isinstance(obj.get('gains'), dict):
            dg = p['default_gains']; g0 = {**dg, **obj['gains']}
            near.append(all(isinstance(g0[k], (int, float)) and dg[k] and abs(g0[k] / dg[k] - 1) < 0.01 for k in dg))
        if r['family'] == 'F-TUN' and isinstance(obj.get('gains'), dict):
            tun_n += 1; g = obj['gains']; base = C.xf(p, [1.0, 1.0, 1.0, 1.0])['gains']
            for k, v in g.items():
                if k in base and base[k] > 0 and isinstance(v, (int, float)) and v > 0: ratio[k].append(math.log(v / base[k]))
            m = PRE.search(r.get('text') or '')
            if m:
                tun_pref += 1
                try: exp = C.xf(p, [float(x) for x in m.groups()])['gains']
                except Exception: continue
                errs = [abs(g[k] / exp[k] - 1) for k in exp if k in g and exp[k] and isinstance(g[k], (int, float))]
                if errs: tun_err.append(max(errs))
        elif r['family'] == 'F-DES':
            c = classical(p)
            for k, v in obj.items():
                if k in c and c[k] and isinstance(v, (int, float)): des.append(abs(v / c[k] - 1))
        elif r['family'] == 'F-EST' and isinstance(obj.get('parameters'), dict):
            c = classical(p)['parameters']
            for k, v in obj['parameters'].items():
                if k in c and c[k] and isinstance(v, (int, float)): est[k].append(abs(v / c[k] - 1))
    if tun_n:
        print('  F-TUN answers=%d with_prefix=%.3f | max rel err json vs own multipliers q10/50/90=%s within1%%=%.3f within5%%=%.3f within20%%=%.3f' % (
            tun_n, tun_pref / tun_n, qs(tun_err), frac(tun_err, .01), frac(tun_err, .05), frac(tun_err, .2)))
        for k in sorted(ratio):
            x = ratio[k]; mu = sum(x) / len(x); sd = (sum((v - mu) ** 2 for v in x) / len(x)) ** .5
            print('    log(answer/classical) %-28s mean=%+.3f sd=%.3f' % (k, mu, sd))
    for fam in ('F-TUN', 'F-DES', 'F-EST'):
        ds = sorted(len(v) for (f, _), v in grp3.items() if f == fam)
        if ds: print('  %s distinct answers per task at 3 sig figs: median=%d min=%d (tasks=%d)' % (fam, ds[len(ds) // 2], ds[0], len(ds)))
    if near: print('  F-TUN near-default (<1%% on every gain) fraction=%.4f' % (sum(near) / len(near)))
    if des: print('  F-DES |answer/classical-1| q10/50/90=%s within1%%=%.3f within2%%=%.3f within5%%=%.3f n=%d' % (qs(des), frac(des, .01), frac(des, .02), frac(des, .05), len(des)))
    for k in sorted(est):
        x = est[k]; print('  F-EST %-14s |answer/classical-1| q10/50/90=%s within1%%=%.3f within5%%=%.3f n=%d' % (k, qs(x), frac(x, .01), frac(x, .05), len(x)))
