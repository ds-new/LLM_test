"""Exploratory description, 2026-12-26, after the registered analysis had been written: does the working that an answer shows still lead to the numbers in its JSON?
diag.dev_json_vs_stated (written by the registered evaluation) is the largest relative difference between the values in the JSON and those that follow from the stated
multipliers. The registered direction prediction P2 for F-TUN uses only answers with a difference of at most 0.5%. usage: python stated63.py RUNS OUT_JSON"""
import json, sys
from pathlib import Path
import numpy as np
root, out = Path(sys.argv[1]), Path(sys.argv[2]); ARMS = {'C-hi': range(42, 47), 'C-lo': range(42, 47), 'C-mf-topk': range(42, 45), 'C-mf-rand': range(42, 45)}; res = {}
for n in ['pre-hi', 'pre-lo', *(f'post-{a}-{s}' for a, S in ARMS.items() for s in S)]:
    R = [json.loads(x) for x in open(root / f'{n}-t1/test/samples.jsonl')]; res[n] = {}
    for f in ('F-DES', 'F-TUN'):
        A = [a for r in R if r['family'] == f for a in r['answers'] if not a['infra'] and not a['format_error']]; d = np.array([a['diag']['dev_json_vs_stated'] for a in A if isinstance(a.get('diag'), dict) and a['diag'].get('dev_json_vs_stated') is not None], float)
        res[n][f] = dict(valid=len(A), with_stated=int(len(d)), within_0p5pct=int((d <= 0.005).sum()), within_5pct=int((d <= 0.05).sum()), median_dev=float(np.median(d)) if len(d) else None)
out.write_text(json.dumps(res, indent=1))
for n, r in res.items(): print(n, *(f"{f}: {q['valid']} valid, {q['with_stated']} stated, {q['within_0p5pct']} within 0.5%, {q['within_5pct']} within 5%, median {q['median_dev']}" for f, q in r.items()), sep=' | ')
