import json,sys,re
for d in sys.argv[1:]:
    n=ok=0; ex=[]
    for l in open(d+'/rows.jsonl'):
        r=json.loads(l)
        for q,pq in zip(r['questions'],r['per_question']):
            if not pq['submitted']: continue
            a=str(pq.get('answer')).strip().lower()
            if a in ('yes','no','yes.','no.'): continue
            if re.search(r'[a-z]',a.replace('e+','').replace('e-','')):
                n+=1; ok+=int(bool(pq['correct'])); ex.append((a[:28],q.get('exe_ans'),pq['correct']))
    print(d.split('/')[-2],'answers with words',n,'judged correct',ok,ex[:6])
