#!/usr/bin/env python3
# vote_agg.py REJUDGE_1.jsonl ... REJUDGE_N.jsonl -- plurality vote over N sampled runs of the same model on the same split.
# Per question: cluster the submitted answers by value, take the largest cluster (ties split evenly); correct if its members were judged correct.
import json, sys, collections
def key(a):
    if a is None: return None
    s = str(a).strip().lower().replace(',', '').replace('$', '').replace('%', '')
    try: return '%.4g' % float(s)
    except Exception: return s or None
runs = []
for p in sys.argv[1:]:
    d = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l); d[(r['sid'], r['qid'])] = (key(r.get('answer')), int(r['main']))
    runs.append(d)
qs = sorted(set.intersection(*[set(d) for d in runs]))
def vote(n):
    tot = 0.0
    for q in qs:
        cl = collections.defaultdict(list)
        for d in runs[:n]:
            k, m = d[q]
            if k is not None: cl[k].append(m)
        if not cl: continue
        mx = max(len(v) for v in cl.values())
        top = [v for v in cl.values() if len(v) == mx]
        tot += sum(1.0 if sum(v) * 2 > len(v) else 0.0 for v in top) / len(top)
    return tot / len(qs)
single = [sum(d[q][1] for q in qs) / len(qs) for d in runs]
anyc = sum(1 for q in qs if any(d[q][1] for d in runs)) / len(qs)
print('questions %d runs %d  single-sample acc mean %.4f (min %.4f max %.4f)  any-correct %.4f' % (len(qs), len(runs), sum(single) / len(single), min(single), max(single), anyc))
print('  '.join('vote-of-%d %.4f' % (n, vote(n)) for n in (1, 3, 5, 8) if n <= len(runs)))
