import json,re,sys
from collections import Counter
D="/root/autodl-tmp/arl/analysis_cmp_1129/"
s=json.load(open(D+'base_text_samples.json'))
c=Counter()
for d in s:
    t=d['text'];tl=t.lower().lstrip()
    sq=bool(re.search(r'select\b.+\bfrom', tl, re.S))
    so=tl.startswith('select') or tl.startswith('```sql')
    c['n']+=1
    c['mentions_submit_sql']+= 'submit_sql' in tl
    c['codeblock']+= '```' in t
    c['sql_only_start']+= so
    c['nl_no_sql']+= (not sq)
    c['nl_plus_sql']+= sq and not so
    c['final_answer_phrase']+= 'final answer' in tl
    c['empty_words']+= bool(re.search(r'no such|empty|no (results|rows|records)|there are no|there is no|returned no', tl))
    c['tool_call_tag']+= '<tool_call>' in t
    c['lastphi1']+= (d['last_phi'] or 0)>=0.999
    c['lastphi1_nl_no_sql']+= (d['last_phi'] or 0)>=0.999 and not sq
    c['lastphi1_sql_only']+= (d['last_phi'] or 0)>=0.999 and so
print(dict(c))
e=json.load(open(D+'cmp_examples.json'))
for k in sys.argv[1:]:
    v=e.get(k)
    if not v: print(k,'none'); continue
    print('==',k,'ok',v['ok'],'nt',v['nt'],'phi',v['phi'])
    for t in v['turns']: print('   ',t['a'],t['ok'],t['rows'],t['g'],t['err'][:80],'|',t['sql'][:220])
    print('   TEXT:',v['last_text'][:300].replace('\n',' / '))
