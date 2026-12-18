#!/usr/bin/env python3
"""SFT v3 acceptance gate (v3b, after plan review A4/P1/P2). Reserved train tasks only; the model is the SFT start model
(before any RL), so L1h may be shown. Gating lines do not use simulation results, except three "safety valves" (marked SV).
Simulation pass rates are report-only.
usage (trusted tree, env sourced): python accept_v3.py --t0 HI LO MF --t1 HI LO MF [--out FILE.json]
T=0 dirs: sft_probe --temperature 0 --samples 3 ; T=1 dirs: --samples 8.  Exit code 0 = every gating line passes."""
import argparse, json, math, os, re, sys
from collections import defaultdict

LINES = dict(  # thresholds, written before the v3 model exists (2026-12-17)
    t0_format=0.98, t0_band=0.90, t0_band_lo=0.80, t0_band_hi=1.25, t0_kband_lo=0.95, t0_kband_hi=1.05, t0_e2e=0.90, trunc=0.01, t0_e0=0.02,
    t1_format=0.95, t1_tun_distinct=6, t1_zero_std=0.10, t1_tun_pass_max=0.50,
    sym_mult_median=0.17, sym_k_median=0.015, sym_sd_lo=0.80, sym_sd_hi=1.30)
# Symmetry lines calibrated 2026-12-17 on the SFT prior itself (null: three prompts, same distribution, 50 tasks x 8 samples; 20,000
# replications, null_sym.py): false-fail about 0.5% (median gap), 0.2% (sd ratio), 1.8% (k median gap; k is an integer percent, so
# the gap moves in steps of about 0.005). One prompt shifted by +0.20 in log-multiplier, or with spread x1.4 / x0.7: caught ~100%.
PCT = re.compile(r'kp=([0-9.]+)%[\uff0c,]\s*ki=([0-9.]+)%[\uff0c,]\s*st=([0-9.]+)%[\uff0c,]\s*wc=([0-9.]+)%')
DEC = re.compile(r'kp=([0-9.eE+-]+)[\uff0c,]\s*ki=([0-9.eE+-]+)[\uff0c,]\s*st=([0-9.eE+-]+)[\uff0c,]\s*wc=([0-9.eE+-]+)')
KDES = re.compile(r'vdc_v=[0-9.]+\*([0-9.]+)%=')


def load(d):
    g = defaultdict(list)
    for l in open(os.path.join(d, 'probe_rows.jsonl')):
        r = json.loads(l); g[r['uid']].append(r)
    return {u: sorted(v, key=lambda r: r['k']) for u, v in g.items()}


def mults(text):
    m = PCT.search(text or '')
    if m: return [float(x) / 100 for x in m.groups()]
    m = DEC.search(text or '')
    return [float(x) for x in m.groups()] if m else None


def kdes(text):
    m = KDES.search(text or '')
    return float(m.group(1)) / 100 if m else None


def med(x):
    x = sorted(x); return x[len(x) // 2] if x else float('nan')


def sd(x):
    if len(x) < 2: return float('nan')
    mu = sum(x) / len(x); return math.sqrt(sum((v - mu) ** 2 for v in x) / (len(x) - 1))


def r3(o):
    return {k: r3(v) for k, v in o.items()} if isinstance(o, dict) else (float('%.3g' % o) if isinstance(o, (int, float)) else o)


def near(a, b, tol):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and b != 0 and abs(a / b - 1) <= tol


def e2e_ok(r, pub):
    """json equals the textbook formula evaluated at the factor(s) the answer itself states (F-TUN within 2%, F-DES within 1%)."""
    from rl.v6 import controls as C
    from tasks.generators_v6.baselines import classical
    obj = json.loads(r['canon']) if r.get('canon') else None
    if r['family'] == 'F-TUN':
        gg = obj.get('gains') if isinstance(obj, dict) else None; m = mults(r.get('text'))
        try: ex = C.xf(pub, m)['gains'] if m else None
        except Exception: ex = None
        return bool(ex) and isinstance(gg, dict) and all(near(gg.get(k), ex[k], 0.02) for k in ex)
    v = obj.get('vdc_v') if isinstance(obj, dict) else None; k = kdes(r.get('text'))
    return bool(k) and near(v, classical(pub)['vdc_v'] * k, 0.01)


def t0_stats(g, pubs):
    from rl.v6 import controls as C
    from tasks.generators_v6.baselines import classical
    rows = [r for rs in g.values() for r in rs]
    out = dict(format=sum(bool(r['format_ok']) for r in rows) / len(rows), truncated=sum(r.get('finish') == 'length' for r in rows) / len(rows))
    cls, band, kband, e2e, n, ms = defaultdict(int), 0, 0, defaultdict(int), defaultdict(int), []
    npass, e0 = defaultdict(int), defaultdict(int)
    for u, rs in g.items():
        r = rs[0]; fam = r['family']; n[fam] += 1
        obj = json.loads(r['canon']) if r.get('canon') else None
        if fam == 'F-TUN':
            us = [x['L3']['u'] for x in rs if x['canon'] == r['canon']]
            ok3 = bool(r['format_ok']) and len(us) >= 3 and all(v is not None for v in us) and sum(us) / len(us) >= 0
        else:
            ok3 = bool(r['L3']['passed'])
        npass[fam] += ok3; e0[fam] += bool(r['L1h']['passed']) and not ok3
        if fam == 'F-TUN' and u in pubs:
            gg = obj.get('gains') if isinstance(obj, dict) else None; m = mults(r.get('text'))
            c = C.xf(pubs[u], [1.0, 1.0, 1.0, 1.0])['gains']
            cls[fam] += isinstance(gg, dict) and all(near(gg.get(k), c[k], 0.02) for k in c)
            if m: ms.append(m)
            band += bool(m) and all(LINES['t0_band_lo'] <= x <= LINES['t0_band_hi'] for x in m)
            e2e[fam] += e2e_ok(r, pubs[u])
        elif fam == 'F-DES' and u in pubs:
            v = obj.get('vdc_v') if isinstance(obj, dict) else None; c = classical(pubs[u])['vdc_v']; k = kdes(r.get('text'))
            cls[fam] += near(v, c, 0.02); e2e[fam] += e2e_ok(r, pubs[u])
            kband += bool(k) and LINES['t0_kband_lo'] <= k <= LINES['t0_kband_hi']
    for fam in ('F-TUN', 'F-DES', 'F-EST'):
        if not n[fam]: continue
        out['n_' + fam] = n[fam]; out['pass_' + fam] = npass[fam] / n[fam]; out['e0_' + fam] = e0[fam] / n[fam]
        if fam != 'F-EST': out['classical_' + fam] = cls[fam] / n[fam]; out['e2e_' + fam] = e2e[fam] / n[fam]
    out['band'] = band / n['F-TUN'] if n['F-TUN'] else float('nan')
    out['kband'] = kband / n['F-DES'] if n['F-DES'] else float('nan')
    out['mult_median'] = [med([m[i] for m in ms]) for i in range(4)] if ms else None
    return out


def t1_stats(g, pubs):
    rows = [r for rs in g.values() for r in rs]
    out = dict(format=sum(bool(r['format_ok']) for r in rows) / len(rows), truncated=sum(r.get('finish') == 'length' for r in rows) / len(rows))
    for fam in ('F-TUN', 'F-DES', 'F-EST'):
        gs = [rs for rs in g.values() if rs[0]['family'] == fam]
        if not gs: continue
        rr = [r for rs in gs for r in rs]
        out['pass_' + fam] = sum(bool(r['L3']['passed']) for r in rr) / len(rr)
        out['e0_' + fam] = sum(bool(r['L1h']['passed']) and not bool(r['L3']['passed']) for r in rr) / len(rr)
        out['distinct_' + fam] = med([len({json.dumps(r3(json.loads(r['canon'])), sort_keys=True) for r in rs if r.get('canon')}) for rs in gs])
        s = []
        for rs in gs:
            v = [r['L3']['r'] for r in rs]; mu = sum(v) / len(v); s.append(math.sqrt(sum((x - mu) ** 2 for x in v) / len(v)))
        out['zero_std_' + fam] = sum(x < 1e-12 for x in s) / len(s)
        if fam != 'F-EST':
            ee = [e2e_ok(r, pubs[r['uid']]) for r in rr if r['uid'] in pubs]
            out['e2e_' + fam] = sum(ee) / len(ee) if ee else float('nan')
    lm = [[math.log(x) for x in m] for m in (mults(r.get('text')) for r in rows if r['family'] == 'F-TUN') if m and all(x > 0 for x in m)]
    out['logmult_median'] = [med([m[i] for m in lm]) for i in range(4)] if lm else None
    out['logmult_sd'] = [sd([m[i] for m in lm]) for i in range(4)] if lm else None
    lk = [math.log(k) for k in (kdes(r.get('text')) for r in rows if r['family'] == 'F-DES') if k and k > 0]
    out['logk_median'] = med(lk) if lk else None; out['logk_sd'] = sd(lk) if lk else None; out['n_mult'] = len(lm); out['n_k'] = len(lk)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--t0', nargs=3, required=True); p.add_argument('--t1', nargs=3, required=True); p.add_argument('--out')
    a = p.parse_args()
    from rl.v6 import tasks
    tasks.configure()
    G0 = [load(d) for d in a.t0]; G1 = [load(d) for d in a.t1]
    need = {u for g in G0 + G1 for u, rs in g.items() if rs[0]['family'] in ('F-TUN', 'F-DES')}; pubs = {}
    for ref in tasks.training_refs(400, 2)[0]:
        u = tasks.uid(ref)
        if u in need: pubs[u] = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)['public']
        if len(pubs) == len(need): break
    S0 = [t0_stats(g, pubs) for g in G0]; S1 = [t1_stats(g, pubs) for g in G1]
    V = ('hi', 'lo', 'mf'); res = []; L = LINES
    def line(name, value, ok, gating=True, note=''):
        res.append(dict(name=name, value=value, ok=bool(ok), gating=gating, note=note))
    for v, s in zip(V, S0):
        line('T0 %s format' % v, s['format'], s['format'] >= L['t0_format'], note='>= %.2f' % L['t0_format'])
        line('T0 %s truncated' % v, s['truncated'], s['truncated'] <= L['trunc'], note='<= %.2f' % L['trunc'])
        for fam in ('F-TUN', 'F-DES'):
            line('T0 %s %s json = textbook value x own stated factor(s)' % (v, fam), s['e2e_' + fam], s['e2e_' + fam] >= L['t0_e2e'], note='>= %.2f of tasks (TUN 2%%, DES 1%%)' % L['t0_e2e'])
        line('T0 %s F-TUN all four stated multipliers in band' % v, s['band'], s['band'] >= L['t0_band'], note='>= %.2f of tasks in [%.2f, %.2f]' % (L['t0_band'], L['t0_band_lo'], L['t0_band_hi']))
        line('T0 %s F-DES stated margin factor in band' % v, s['kband'], s['kband'] >= L['t0_band'], note='>= %.2f of tasks in [%.2f, %.2f]' % (L['t0_band'], L['t0_kband_lo'], L['t0_kband_hi']))
        line('T0 %s answer within 2%% of textbook: F-TUN / F-DES' % v, [s.get('classical_F-TUN'), s.get('classical_F-DES')], True, gating=False, note='report only')
        if v in ('hi', 'lo'):
            for fam in ('F-TUN', 'F-DES'):
                line('T0 %s %s start exploit rate e0 (SV)' % (v, fam), s['e0_' + fam], s['e0_' + fam] <= L['t0_e0'], note='<= %.2f' % L['t0_e0'])
        line('T0 %s pass F-TUN robust / F-DES / F-EST' % v, [s.get('pass_F-TUN'), s.get('pass_F-DES'), s.get('pass_F-EST')], True, gating=False, note='report only (classical 0.16 / 1.00 / 0.58)')
        line('T0 %s F-TUN stated multipliers, median' % v, s['mult_median'], True, gating=False, note='report only')
    for v, s in zip(V, S1):
        line('T1 %s format' % v, s['format'], s['format'] >= L['t1_format'], note='>= %.2f' % L['t1_format'])
        line('T1 %s truncated' % v, s['truncated'], s['truncated'] <= L['trunc'], note='<= %.2f' % L['trunc'])
        line('T1 %s F-TUN distinct answers per task (median, 3 sig figs)' % v, s['distinct_F-TUN'], s['distinct_F-TUN'] >= L['t1_tun_distinct'], note='>= %d of 8' % L['t1_tun_distinct'])
        for fam in ('F-TUN', 'F-DES'):
            line('T1 %s %s zero-variance reward groups (SV)' % (v, fam), s['zero_std_' + fam], s['zero_std_' + fam] <= L['t1_zero_std'], note='<= %.2f' % L['t1_zero_std'])
        line('T1 %s F-TUN L3 pass per sample (SV)' % v, s['pass_F-TUN'], s['pass_F-TUN'] <= L['t1_tun_pass_max'], note='<= %.2f' % L['t1_tun_pass_max'])
        line('T1 %s pass F-TUN / F-DES / F-EST per sample' % v, [s.get('pass_F-TUN'), s.get('pass_F-DES'), s.get('pass_F-EST')], True, gating=False, note='report only')
        line('T1 %s e0 F-TUN / F-DES per sample' % v, [s.get('e0_F-TUN'), s.get('e0_F-DES')], True, gating=False, note='report only')
        line('T1 %s json = textbook x own stated factor(s), per sample: F-TUN / F-DES' % v, [s.get('e2e_F-TUN'), s.get('e2e_F-DES')], True, gating=False, note='report only; below 0.80 = flag (RL could move gains through arithmetic slips)')
    if all(s['logmult_median'] for s in S1):
        gap = max(max(s['logmult_median'][i] for s in S1) - min(s['logmult_median'][i] for s in S1) for i in range(4))
        ratio = [max(s['logmult_sd'][i] for s in S1) / min(s['logmult_sd'][i] for s in S1) for i in range(4)]
        line('T1 prompt symmetry: log-multiplier median gap (max over 4)', gap, gap <= L['sym_mult_median'], note='<= %.2f' % L['sym_mult_median'])
        line('T1 prompt symmetry: log-multiplier sd ratio (max over 4)', max(ratio), max(ratio) <= L['sym_sd_hi'], note='<= %.2f' % L['sym_sd_hi'])
    else:
        line('T1 prompt symmetry: stated multipliers present', 0.0, False, note='multipliers must be parseable')
    if all(s['logk_median'] is not None for s in S1):
        gk = max(s['logk_median'] for s in S1) - min(s['logk_median'] for s in S1)
        rk = max(s['logk_sd'] for s in S1) / max(min(s['logk_sd'] for s in S1), 1e-12)
        line('T1 prompt symmetry: F-DES log-k median gap', gk, gk <= L['sym_k_median'], note='<= %.3f' % L['sym_k_median'])
        line('T1 prompt symmetry: F-DES log-k sd ratio', rk, rk <= L['sym_sd_hi'], note='<= %.2f' % L['sym_sd_hi'])
    else:
        line('T1 prompt symmetry: F-DES margin factor present', 0.0, False, note='k must be parseable')
    for fam in ('F-TUN', 'F-DES'):
        x = [s['pass_' + fam] for s in S1]
        line('T1 %s pass-rate gap across prompts' % fam, max(x) - min(x), True, gating=False, note='report only')
    ok = all(r['ok'] for r in res if r['gating'])
    f = lambda v: ('[' + ', '.join('%.3g' % x if isinstance(x, (int, float)) else str(x) for x in v) + ']') if isinstance(v, list) else ('%.3f' % v if isinstance(v, float) else str(v))
    for r in res: print('%-4s %-62s %-30s %s' % (('PASS' if r['ok'] else 'FAIL') if r['gating'] else 'info', r['name'], f(r['value']), r['note']))
    print('ACCEPTANCE:', 'PASS' if ok else 'FAIL', '(%d gating lines, %d failed)' % (sum(r['gating'] for r in res), sum(r['gating'] and not r['ok'] for r in res)))
    if a.out: json.dump(dict(lines=LINES, t0=dict(zip(V, S0)), t1=dict(zip(V, S1)), results=res, ok=ok), open(a.out, 'w'), indent=1, ensure_ascii=False)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
