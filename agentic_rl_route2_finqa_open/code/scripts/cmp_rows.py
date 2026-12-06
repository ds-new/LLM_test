# cmp_rows.py A_dir B_dir -- same model evaluated twice (e.g. v1.0 env vs v1.1 env): where do the episodes diverge?
import json, sys
def load(p):
    d = {}
    for l in open(p + '/rows.jsonl'):
        r = json.loads(l); d[r['sid']] = r
    return d
def acts(r):
    return [(t.get('action'), t.get('tool'), json.dumps(t.get('args'), sort_keys=True)) for t in r['turns']]
a = load(sys.argv[1]); b = load(sys.argv[2])
same = 0; ca = cb = 0
cls = {'at_nontool': [0, 0, 0], 'elsewhere': [0, 0, 0]}
for sid, ra in a.items():
    rb = b[sid]
    xa, xb = acts(ra), acts(rb)
    ka = sum(q['correct'] for q in ra['per_question']); kb = sum(q['correct'] for q in rb['per_question'])
    ca += ka; cb += kb
    if xa == xb:
        same += 1; continue
    i = 0
    while i < len(xa) and i < len(xb) and xa[i] == xb[i]: i += 1
    # divergence right after a truncated / text turn of A (the env change) or at the end of A
    prev_nontool = i > 0 and i <= len(xa) and xa[i - 1][0] in ('truncated', 'text')
    here_nontool = i < len(xa) and xa[i][0] in ('truncated', 'text') and i < len(xb) and xb[i][0] in ('truncated', 'text')
    k = 'at_nontool' if (prev_nontool or here_nontool or i == len(xa)) else 'elsewhere'
    cls[k][0] += 1; cls[k][1] += max(0, kb - ka); cls[k][2] += max(0, ka - kb)
n = len(a)
print('sessions', n, 'identical', same, 'correct A', ca, 'B', cb, 'acc A %.3f B %.3f' % (ca / (3.0 * n), cb / (3.0 * n)))
for k, v in cls.items(): print(' diverge', k, 'sessions', v[0], 'questions gained', v[1], 'lost', v[2])
