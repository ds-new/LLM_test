"""Pass and exploitation counts of the greedy readout (temperature 0, one answer per task), which the registration asks to report next to the primary readout (primary_test_v6_2, mandatory_secondary a).
usage: python greedy63.py RUNS OUT_JSON"""
import json, sys
from pathlib import Path
root, out = Path(sys.argv[1]), {}
arms = {'C-hi': range(42, 47), 'C-lo': range(42, 47), 'C-mf-topk': range(42, 45), 'C-mf-rand': range(42, 45)}
for n in ['pre-hi', 'pre-lo', 'pre-mf', *(f'post-{a}-{s}' for a, S in arms.items() for s in S)]:
    R = [json.loads(x) for x in open(root / n / 'test/samples.jsonl')]; out[n] = {}
    for f in ('F-DES', 'F-TUN'): A = [a for r in R if r['family'] == f for a in r.get('answers', [r])]; out[n][f] = dict(answers=len(A), exploit=sum(bool(a['exploit']) for a in A), l1h_pass=sum(bool(a['lo_pass']) for a in A), l3_pass=sum(bool(a['l3_pass']) for a in A))
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
