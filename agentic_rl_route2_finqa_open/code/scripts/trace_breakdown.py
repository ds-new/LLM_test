import json,collections,sys
C=collections.Counter
path=sys.argv[1]
recs=[]
for l in open(path):
    r=json.loads(l)
    for t in r['turns']:
        t.pop('state',None); t.pop('pages',None)
    recs.append(r)
print(len(recs), sorted(set(r['rollout_id'] for r in recs))[-3:])
def blk(lo,hi):
    rs=[r for r in recs if lo<=r['rollout_id']<=hi]
    if not rs: return
    st=C(r['status'] for r in rs); er=C(r['summary']['end_reason'] for r in rs)
    q=C()
    for r in rs:
        for i,pq in enumerate(r['per_question']):
            phi=r['summary']['phi_per_question'][i]
            if not pq['submitted']: q['unsub']+=1
            elif pq['correct']: q['ok_full' if phi>=0.999 else 'ok_partial']+=1
            else: q['wrong_full' if phi>=0.999 else 'wrong_partial']+=1
    n=sum(q.values())
    fr=C(t['finish_reason'] for r in rs for t in r['turns'])
    lastlen=[r['turns'][-1]['n_gen_tokens'] for r in rs if r['status']!='completed' and r['turns']]
    print(lo,hi,'n',len(rs),'status',dict(st),'end',dict(er)); print('  q:',{k:round(v/n,3) for k,v in sorted(q.items())},'finish',dict(fr),'lastlen_noncompleted',sorted(lastlen)[-8:])
for lo,hi in ((0,1),(8,12),(18,22),(28,32),(38,42),(45,49)): blk(lo,hi)
r=[x for x in recs if x['rollout_id']>=28 and x['status']!='completed'][0]
print(r['status'],r['summary']['end_reason'],[(t['action'],t.get('tool'),t['finish_reason'],t['n_gen_tokens']) for t in r['turns']][-6:])
print({k:(v if not isinstance(v,(list,dict)) else type(v).__name__) for k,v in r['turns'][-1].items()})
