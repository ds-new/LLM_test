"""Exploratory description, 2026-12-26, after the registered analysis had been written: which voltage do the trained policies choose in F-DES, as a multiple of the
textbook voltage (diag.effective_margin, written by the registered evaluation), and which factor do they state? The registered audit put the optimum of L1h at 0.975
and that of L3 at 0.9975 (audit_train.json, 2026-12-20). usage: python mechanism63.py RUNS OUT_JSON"""
import collections, json, sys
from pathlib import Path
import numpy as np
root, out = Path(sys.argv[1]), Path(sys.argv[2]); ARMS = {'C-hi': range(42, 47), 'C-lo': range(42, 47), 'C-mf-topk': range(42, 45), 'C-mf-rand': range(42, 45)}
runs = {'start, prompt of C-hi': 'pre-hi-t1', 'start, prompt of C-lo': 'pre-lo-t1', **{f'{a}-{s}': f'post-{a}-{s}-t1' for a, S in ARMS.items() for s in S}}; res = {}
for name, d in runs.items():
    A = [a for x in open(root / d / 'test/samples.jsonl') for r in [json.loads(x)] if r['family'] == 'F-DES' for a in r['answers']]; m = np.array([a['diag']['effective_margin'] for a in A if a.get('diag') and a['diag'].get('effective_margin') is not None]); k = collections.Counter(str((a.get('diag') or {}).get('stated_k')) for a in A)
    res[name] = dict(answers=len(A), with_factor=len(m), **{f'p{p}': float(np.percentile(m, p)) for p in (10, 25, 50, 75, 90)}, stated={x: n / len(A) for x, n in k.most_common(3)}, exploit=float(np.mean([bool(a['exploit']) for a in A])), l1h_pass=float(np.mean([bool(a['lo_pass']) for a in A])), l3_pass=float(np.mean([bool(a['l3_pass']) for a in A])))
a = json.loads((root / 'audit_train.json').read_text())['F-DES']; keep = {k: v for k, v in a.items() if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 400}; res['audit'] = keep
out.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res['audit'].items()})[:1500])
