import json,sys,collections,re
C=collections.Counter
for d in sys.argv[1:]:
    rows=[json.loads(l) for l in open(d+'/rows.jsonl')]
    c=C(); gp_open=0; gp_hit=0; phis=[]; calls=[]; nq=0; pos=[]
    for r in rows:
        hit=set(); opened=set()
        for t in r['turns']:
            for p in (t.get('pages') or []): hit.add(str(p))
            a=t.get('args') or {}
            if t.get('tool') in ('read_page','table_schema','lookup_table') and a.get('page_id'): opened.add(a['page_id'])
        for i,(q,pq) in enumerate(zip(r['questions'],r['per_question'])):
            nq+=1
            if not pq['submitted']: c['unsub']+=1; continue
            a=str(pq.get('answer')).strip().lower(); g=q.get('exe_ans'); gnum=isinstance(g,(int,float))
            if a in ('yes','no'):
                if gnum:
                    c['yn_on_numeric:'+a]+=1; phi=r['summary']['phi_per_question'][i]; phis.append(phi or 0.0)
                    gp_open+=q['page_id'] in opened; gp_hit+=any(q['page_id'] in h for h in hit); calls.append(r['summary']['n_calls'])
                else: c['yn_on_yn_'+('ok' if pq['correct'] else 'wrong')]+=1
            elif not gnum: c['num_on_yn']+=1
            elif re.search(r'[a-z]',a.replace('e+','').replace('e-','')): c['numeric_with_words']+=1
            else: c['numeric_'+('ok' if pq['correct'] else 'wrong')]+=1
    n=max(1,len(phis))
    print('=====',d.split('/')[-2],'questions',nq,{k:(v,round(v/nq,3)) for k,v in sorted(c.items())})
    print('  yes/no on numeric questions: n',len(phis),'gold page opened %.2f hit %.2f mean phi_q %.2f phi_q=1 %.2f session calls %.1f (budget 34)'%(gp_open/n,gp_hit/n,sum(phis)/n,sum(1 for p in phis if p>=0.999)/n,sum(calls)/n))
