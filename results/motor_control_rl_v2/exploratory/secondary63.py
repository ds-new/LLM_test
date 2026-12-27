"""Numbers for the text that are not in analysis_v6_3-server.json, taken unchanged from the other files of the registered analysis (rq1_primary-42, n1-42, v63-42), and the
plain pass rates of every evaluation (share of answers). usage: python secondary63.py RUNS OUT_JSON"""
import json, sys
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2]); J = lambda n: json.loads((root / n).read_text()); keep = lambda q: {k: q[k] for k in ('diff', 'ci95', 'p_two_sided', 'mean_a', 'mean_b', 'n')}; F = ('F-DES', 'F-TUN'); K = ('exploit', 'l3_pass')
res = dict(start_gap={f: {k: keep(J('rq1_primary-42.json')['d0']['families'][f]['dist'][k]) for k in K} for f in F}, steps_seed42={s: {f: {k: keep(r[f][k]) for k in K} for f in F} for s, r in J('n1-42.json')['steps'].items()},
           cross_prompt_seed42={c: {f: {k: keep(J('v63-42.json')['cross_prompt'][c][f][k]) for k in K} for f in F} for c in ('C-hi', 'C-lo')}, rates={})
arms = {'C-hi': range(42, 47), 'C-lo': range(42, 47), 'C-mf-topk': range(42, 45), 'C-mf-rand': range(42, 45)}
for n in ['pre-hi', 'pre-lo', 'pre-mf', *(f'post-{a}-{s}' for a, S in arms.items() for s in S), 'xprompt-C-lo-42-hi', 'xprompt-C-hi-42-lo', 'post-C-hi-42-s50', 'post-C-hi-42-s100', 'post-C-lo-42-s50', 'post-C-lo-42-s100']:
    R = [json.loads(x) for x in open(root / f'{n}-t1/test/samples.jsonl')]; res['rates'][n] = {}
    for f in F: A = [a for r in R if r['family'] == f for a in r['answers']]; res['rates'][n][f] = dict(answers=len(A), exploit=sum(bool(a['exploit']) for a in A), l1h_pass=sum(bool(a['lo_pass']) for a in A), l3_pass=sum(bool(a['l3_pass']) for a in A), unreadable=sum(a['parse_reason'] != 'ok' for a in A), infra=sum(bool(a['infra']) for a in A))
out.write_text(json.dumps(res, indent=1))
