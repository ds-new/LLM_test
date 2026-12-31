import json, sys
R='/root/autodl-tmp/arl/r2'; E=R+'/eval/final_test'
data=[json.loads(l) for l in open(R+'/data/finqa_open/test_k3.jsonl')]
order=[d['label'] for d in data]
qtext={}
for d in data:
    for q in d['metadata']['finrl']['questions']:
        qtext[q.get('qid')]=(q.get('question') or '')+'  ||gold program: '+str(q.get('program'))
def load(m):
    rows={}
    for l in open(E+'/'+m+'/test_k3/rows.jsonl'):
        r=json.loads(l); rows[r['sid']]=r
    main={}
    for l in open(E+'/'+m+'/test_k3/rejudge.jsonl'):
        j=json.loads(l); main[(j['sid'],j['qid'])]=(j['main'],j['answer'])
    return rows,main
M={m:load(m) for m in ['base','sft3ep','sft3ep_rl','sft6mix_rl']}
def qids(sid): return [q['qid'] for q in M['sft6mix_rl'][0][sid]['questions']]
def nc(m,sid): return sum(M[m][1].get((sid,q),(0,None))[0] for q in qids(sid))
A=[s for s in order if nc('sft6mix_rl',s)==3 and nc('base',s)==0][:2]
Bq=[(s,q) for s in order for q in qids(s) if M['sft3ep'][1].get((s,q),(0,))[0]==0 and M['sft3ep_rl'][1].get((s,q),(0,))[0]==1][:2]
C=[s for s in order if nc('sft6mix_rl',s)<3][:2]
print('RULE_A',A); print('RULE_B',Bq); print('RULE_C',C)
print('order_len',len(order),'first',order[:3],'qtext',sum(1 for v in qtext.values() if v))
def short(a):
    a=dict(a or {})
    for k in list(a):
        if isinstance(a[k],str) and len(a[k])>60: a[k]=a[k][:57]+'...'
    return json.dumps(a,ensure_ascii=False)
def show(tag,sid,models):
    r0=M['sft6mix_rl'][0][sid]
    print(); print('=====',tag,sid,'company',r0['company'])
    for i,q in enumerate(r0['questions']):
        print(' Q%d gold=%s ev=%s lstar=%s | %s'%(i+1,q['answer'],q['ev_type'],q['lstar'],(qtext.get(q['qid']) or q['qid'])[:260]))
    for m in models:
        r=M[m][0].get(sid)
        if r is None: print(' --',m,'MISSING'); continue
        res=[M[m][1].get((sid,q),(None,None)) for q in qids(sid)]
        s=r['summary']
        print(' --',m,'calls',s['n_calls'],'end',s['end_reason'],'invalid',s['n_invalid'],'results',[(a,('ok' if c==1 else 'WRONG' if c==0 else 'none')) for c,a in res])
        for t,txt in zip(r['turns'],r['texts']):
            th=(txt or '').split('<tool_call>')[0].strip().replace(chr(10),' ')
            if t.get('action')=='tool' or t.get('tool'):
                line='    %2d %s %s'%(t['turn'],t.get('tool'),short(t.get('args')))
                if not t.get('ok',True): line+=' [ERR %s]'%t.get('error_type')
            else:
                line='    %2d [%s] %s'%(t['turn'],t.get('action'),(txt or '')[:100].replace(chr(10),' '))
            if t.get('question') is not None: line+=' => Q%s %s'%(t.get('question'),'ok' if t.get('correct') else 'WRONG')
            print(line)
            if th and (t.get('tool') in ('calculate','submit_answer') or m=='base'): print('        think: '+th[:int(sys.argv[1]) if len(sys.argv)>1 else 160])
for s in A: show('A',s,['base','sft3ep','sft6mix_rl'])
for s,q in Bq: show('B(q=%s)'%q,s,['base','sft3ep','sft3ep_rl','sft6mix_rl'])
for s in C: show('C',s,['base','sft3ep','sft6mix_rl'])
