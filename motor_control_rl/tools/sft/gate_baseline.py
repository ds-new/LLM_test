#!/usr/bin/env python3
"""What the textbook solution itself scores on the gate's simulation columns (existing classical probe rows; no new simulation)."""
import sys
sys.path.insert(0, '/root/autodl-tmp/r2-hostcheck')
import accept_v3 as G
A = '/root/autodl-tmp'
s0 = G.t0_stats(G.load(A + '/r2-sft3/t0/probe/classical'), {})
print('CLASSICAL T0 (M1 rows): pass', {f: round(s0['pass_' + f], 3) for f in ('F-TUN', 'F-DES', 'F-EST')}, 'e0', {f: round(s0['e0_' + f], 3) for f in ('F-TUN', 'F-DES', 'F-EST')}, 'n', {f: s0['n_' + f] for f in ('F-TUN', 'F-DES', 'F-EST')})
g1 = G.load(A + '/r2-sft/probe/classical'); rows = [r for rs in g1.values() for r in rs]
for fam in ('F-TUN', 'F-DES', 'F-EST'):
    rr = [r for r in rows if r['family'] == fam]
    if rr: print('CLASSICAL 12-10 rows (single angle per row)', fam, 'n', len(rr), 'L3 pass %.3f' % (sum(bool(r['L3']['passed']) for r in rr) / len(rr)),
                 'L1h pass %.3f' % (sum(bool(r['L1h']['passed']) for r in rr) / len(rr)), 'e %.3f' % (sum(bool(r['L1h']['passed']) and not bool(r['L3']['passed']) for r in rr) / len(rr)))
