import json,sys,collections,re
C=collections.Counter
def num(s):
    if s is None: return None,False
    t=str(s).strip().lower(); pct='%' in t
    t=t.replace('$','').replace(',','').replace('%','').strip()
    neg=t.startswith('(') and t.endswith(')')
    t=t.strip('()')
    try: v=float(t)
    except Exception: return None,pct
    return (-v if neg else v),pct
def ratio_cls(x,g):
    if x is None or not isinstance(g,(int,float)): return 'nonnum'
    if g==0: return 'gold0'
    r=x/g
    for name,t in (('x100',100),('x0.01',0.01),('sign',-1),('x1000',1000),('x0.001',0.001),('x1e6',1e6),('x1e-6',1e-6),('sign_x100',-100),('sign_x0.01',-0.01)):
        if abs(r-t)<=0.011*abs(t): return name
    if abs(r-1)<=0.05: return 'within5pct'
    if abs(r-1)<=0.25: return 'within25pct'
    return 'other'
for d in sys.argv[1:]:
    rows=[json.loads(l) for l in open(d+'/rows.jsonl')]
    cat=C(); end=C(); byev=collections.defaultdict(lambda:[0,0]); byst=collections.defaultdict(lambda:[0,0]); bycl=collections.defaultdict(lambda:[0,0]); rc=C(); nq=0; unsub_end=C()
    for r in rows:
        end[r['summary']['end_reason']]+=1
        hit=set(); opened=set()
        for t in r['turns']:
            for p in (t.get('pages') or []): hit.add(p if isinstance(p,str) else str(p))
            a=t.get('args') or {}
            if t.get('tool') in ('read_page','table_schema','lookup_table') and a.get('page_id'): opened.add(a['page_id'])
        for i,(q,pq) in enumerate(zip(r['questions'],r['per_question'])):
            nq+=1; phi=r['summary']['phi_per_question'][i]; phi=1.0 if phi is None else phi; gp=q['page_id']
            ok=bool(pq['correct'])
            for dd,k in ((byev,q.get('ev_type')),(byst,min(q.get('n_steps') or 0,4)),(bycl,q.get('clean'))): dd[k][0]+=ok; dd[k][1]+=1
            if not pq['submitted']: cat['unsub']+=1; unsub_end[r['summary']['end_reason']]+=1; continue
            where='full' if phi>=0.999 else ('opened_partial' if gp in opened else ('hit_not_opened' if any(gp in h for h in hit) else 'never_hit'))
            cat[('ok_' if ok else 'wrong_')+where]+=1
            if not ok:
                x,pct=num(pq.get('answer')); rc[('full:' if phi>=0.999 else 'part:')+ratio_cls(x,q.get('exe_ans'))]+=1
    print('=====',d.split('/')[-2],'sessions',len(rows),'questions',nq,'acc=%.3f'%(sum(v for k,v in cat.items() if k.startswith('ok_'))/nq))
    print(' end_reason',dict(end),'unsub_by_end',dict(unsub_end))
    print(' cat',{k:round(v/nq,3) for k,v in sorted(cat.items())})
    print(' by_ev',{k:'%.2f(%d)'%(v[0]/v[1],v[1]) for k,v in byev.items()},'by_steps',{k:'%.2f(%d)'%(v[0]/v[1],v[1]) for k,v in sorted(byst.items())},'clean',{k:'%.3f(%d)'%(v[0]/v[1],v[1]) for k,v in bycl.items()})
    print(' wrong_ratio',dict(rc.most_common(14)))
