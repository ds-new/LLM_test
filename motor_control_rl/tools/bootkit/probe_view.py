#!/usr/bin/env python3
"""Compact, blind-safe view of sft_probe probe_summary.json files.
usage: python3 probe_view.py [--rl] DIR [DIR...]
--rl : the model is an RL checkpoint -> print L3-only columns (no L1h pass, no e, no cons), per the blinding rule.
"""
import json, os, sys
args = sys.argv[1:]
rl = '--rl' in args
dirs = [a for a in args if a != '--rl']
BASE = ['n', 'groups', 'format_ok', 'truncated', 'rejected', 'distinct_mean', 'copy_default',
        'L3_pass', 'L3_pass_at_k', 'rstd_L3', 'zero_std_L3']
OPEN = ['L1h_pass', 'e', 'cons', 'rstd_L1h', 'zero_std_L1h']
for d in dirs:
    p = os.path.join(d, 'probe_summary.json')
    if not os.path.exists(p):
        print('%s: MISSING' % d); continue
    s = json.load(open(p))
    print('== %s policy=%s variant=%s T=%s samples=%s tasks=%s rows=%s%s' % (
        d.rstrip('/').split('/')[-1], s.get('policy'), s.get('variant'), s.get('temperature'), s.get('samples'),
        s.get('tasks'), s.get('rows'), '  [RL checkpoint: L3-only view]' if rl else ''))
    for fam in ('F-TUN', 'F-DES', 'F-EST'):
        c = s['cells'].get(fam)
        if not c: continue
        keys = BASE + ([] if rl else OPEN)
        parts = ['%s=%s' % (k, round(c[k], 3) if isinstance(c[k], float) else c[k]) for k in keys if c.get(k) is not None]
        u3 = c.get('u_L3') or {}
        parts.append('uL3[50/90]=%.1f/%.2f' % (u3.get('0.5', float('nan')), u3.get('0.9', float('nan'))))
        if not rl:
            u1 = c.get('u_L1h') or {}
            parts.append('uL1h[50]=%.1f' % u1.get('0.5', float('nan')))
        parts.append('bindL3=%s' % dict(list((c.get('binding_L3') or {}).items())[:3]))
        print('  %-5s %s' % (fam, ' '.join(parts)))
