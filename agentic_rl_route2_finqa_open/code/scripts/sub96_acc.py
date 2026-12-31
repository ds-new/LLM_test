# sub96_acc.py EVAL_DIR MODEL... -- accuracy of posteval rows restricted to the val_k3_sub96 sessions (checkpoint selection, deviation 5)
import json, sys
ids = set(); keys = None
for l in open('/root/autodl-tmp/arl/r2/data/finqa_open/val_k3_sub96.jsonl'):
    m = json.loads(l)['metadata']['finrl']
    keys = sorted(m.keys())
    ids.add(m.get('sid') or m.get('id') or m.get('session_id'))
print('sub96 sessions', len(ids), 'meta keys', keys[:12], 'example', sorted(x for x in ids if x)[:2])
root = sys.argv[1]
for m in sys.argv[2:]:
    c = n = ca = na = hit = 0
    for l in open('%s/%s/val_k3/rows.jsonl' % (root, m)):
        r = json.loads(l); k = sum(q['correct'] for q in r['per_question']); nq = len(r['per_question'])
        ca += k; na += nq
        if r['sid'] in ids: c += k; n += nq; hit += 1
    print('%s sub96 sessions %d acc %.4f (%d/%d)  full %.4f (%d/%d)' % (m, hit, c / max(n, 1), c, n, ca / max(na, 1), ca, na))
