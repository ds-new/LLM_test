# group_contrast.py RUN... -- per (rollout, session group of 8 samples, question): how many of the 8 samples were correct.
# all-wrong questions give no positive example to reinforce; all-correct give no contrast; only mixed ones carry a correctness signal.
import json, sys, collections
for name in sys.argv[1:]:
    g = collections.defaultdict(list)
    for l in open('/root/autodl-tmp/arl/r2/ckpt/%s/trace/trace.jsonl' % name):
        i = l.find('"per_question"'); j = l.find('"status"', i)
        head = json.loads(l[:l.find(', "sid"')] + '}')
        pq = json.loads('{' + l[i:j].rstrip().rstrip(',') + '}')['per_question']
        g[(head['rollout_id'], head['group_index'])].append([q['correct'] for q in pq])
    blocks = collections.defaultdict(collections.Counter)
    for (rid, gi), rows in g.items():
        b = rid // 10
        for qi in range(len(rows[0])):
            k = sum(r[qi] for r in rows); n = len(rows)
            blocks[b]['all_wrong' if k == 0 else 'all_correct' if k == n else 'mixed'] += 1
            blocks[b]['q'] += 1; blocks[b]['correct'] += k; blocks[b]['samples'] += n
            if 0 < k < n: blocks[b]['mixed_correct'] += k; blocks[b]['mixed_samples'] += n
    print(name)
    for b in sorted(blocks):
        c = blocks[b]; q = c['q']
        print(' rollouts %d-%d  questions %d  all_wrong %.3f  mixed %.3f  all_correct %.3f  acc %.3f  acc_within_mixed %.3f' % (b * 10, b * 10 + 9, q, c['all_wrong'] / q, c['mixed'] / q, c['all_correct'] / q, c['correct'] / c['samples'], c['mixed_correct'] / max(c['mixed_samples'], 1)))
