# vote_offline.py RUN LO HI -- offline plurality vote over the 8 sampled trajectories of each training session (no GPU):
# per question, cluster the submitted answers by value, take the largest cluster (ties split evenly), count it correct if its members were judged correct.
import json, sys, collections
name, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def key(a):
    if a is None: return None
    s = str(a).strip().lower().replace(',', '').replace('$', '').replace('%', '')
    try: return '%.4g' % float(s)
    except Exception: return s
g = collections.defaultdict(list)
for l in open('/root/autodl-tmp/arl/r2/ckpt/%s/trace/trace.jsonl' % name):
    i = l.find('"per_question"'); j = l.find('"status"', i)
    head = json.loads(l[:l.find(', "sid"')] + '}')
    if not (lo <= head['rollout_id'] <= hi): continue
    g[(head['rollout_id'], head['group_index'])].append(json.loads('{' + l[i:j].rstrip().rstrip(',') + '}')['per_question'])
nq = 0; single = 0.0; vote = 0.0; any_ok = 0
for rows in g.values():
    for qi in range(len(rows[0])):
        nq += 1; cl = collections.defaultdict(list)
        single += sum(r[qi]['correct'] for r in rows) / len(rows)
        any_ok += any(r[qi]['correct'] for r in rows)
        for r in rows:
            if r[qi]['submitted']: cl[key(r[qi]['answer'])].append(r[qi]['correct'])
        if not cl: continue
        top = max(len(v) for v in cl.values()); best = [v for v in cl.values() if len(v) == top]
        vote += sum(1.0 for v in best if sum(v) * 2 > len(v)) / len(best)
print('%s rollouts %d-%d questions %d  single-sample acc %.3f  plurality-of-8 acc %.3f  any-of-8 correct %.3f' % (name, lo, hi, nq, single / nq, vote / nq, any_ok / nq))
