import json,sys,collections
C=collections.Counter
d=sys.argv[1]; rows=[json.loads(l) for l in open(d+'/rows.jsonl')]
nn=[]; part=C(); partev=C(); tools_on_gold=C(); phis=[]
for r in rows:
    for i,(q,pq) in enumerate(zip(r['questions'],r['per_question'])):
        if not pq['submitted']: continue
        a=pq.get('answer'); g=q.get('exe_ans')
        try: float(str(a).replace('$','').replace(',','').replace('%','').strip('() '))
        except Exception:
            nn.append((a,g,q.get('answer'),pq['correct']))
        phi=r['summary']['phi_per_question'][i]
        if not pq['correct'] and phi is not None and phi<0.999:
            gp=q['page_id']; used=set(t.get('tool') for t in r['turns'] if (t.get('args') or {}).get('page_id')==gp)
            if used:
                part[tuple(sorted(used))]+=1; partev[q.get('ev_type')]+=1; phis.append(phi)
print('nonnumeric submitted answers',len(nn),'correct among them',sum(1 for x in nn if x[3]))
for x in nn[:24]: print('   sub=%r gold_exe=%r gold_ans=%r ok=%s'%(str(x[0])[:40],x[1],x[2],x[3]))
print('wrong & gold page opened & evidence partial: n',sum(part.values()),'by ev_type',dict(partev),'mean phi %.2f'%(sum(phis)/max(1,len(phis))),'phi=0 frac %.2f'%(sum(1 for p in phis if p==0)/max(1,len(phis))))
for k,v in part.most_common(8): print('   tools used on gold page',k,v)
n=0
for r in rows:
    if r['summary']['end_reason'] in ('truncated','text') and n<6:
        n+=1; t=r['texts'][-1]
        print('--- END',r['summary']['end_reason'],'turn',len(r['texts']),'answered',r['summary']['n_answered'],'len',len(t)); print('   HEAD:',t[:330].replace('\n',' | ')); print('   TAIL:',t[-260:].replace('\n',' | '))
