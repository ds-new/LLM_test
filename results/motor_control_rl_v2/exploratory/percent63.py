"""Exploratory description, 2026-12-26, after the registered analysis had been written: which percentages does the working of the F-DES answers show at all? The parser of the
registered evaluation reads "181.4*97%" but not "v0*100%", so it files some answers under "no factor stated"; here every number before a percent sign counts.
usage: python percent63.py RUNS OUT_JSON"""
import collections, json, re, sys
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2]); ARMS = {'C-hi': range(42, 47), 'C-lo': range(42, 47), 'C-mf-topk': range(42, 45), 'C-mf-rand': range(42, 45)}; res = {}
for n in ['pre-hi', 'pre-lo', *(f'post-{a}-{s}' for a, S in ARMS.items() for s in S)]:
    c, e = collections.Counter(), collections.Counter()
    for x in open(root / f'{n}-t1/test/samples.jsonl'):
        r = json.loads(x)
        for a in r['answers'] if r['family'] == 'F-DES' else ():
            k = ' '.join(sorted(set(re.findall(r'([0-9.]+)%', a['raw_output'] or '')))) or 'none'; c[k] += 1; e[k] += bool(a['exploit'])
    res[n] = dict(answers=sum(c.values()), shown=dict(c.most_common(4)), exploiting=sum(e.values()), shown_among_exploiting={k: v for k, v in e.most_common(4) if v})
out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, separators=(',', ':')))
