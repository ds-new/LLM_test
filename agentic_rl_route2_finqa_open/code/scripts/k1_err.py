import json,sys,re
TC=re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>',re.S)
def call(t):
    m=TC.search(str(t) or '')
    if not m: return None
    try:
        d=json.loads(m.group(1)); return json.dumps(d,sort_keys=True)
    except Exception: return m.group(1).strip()
def kind(c):
    s=' '.join(c) if isinstance(c,list) else str(c)
    s=s.strip()
    if s.startswith('Duplicate call'): return 'dup'
    if s.startswith('Error: unknown page_id'): return 'badid'
    if s.startswith('Error'): return 'err'
    return None
for arg in sys.argv[1:]:
    name,d=arg.split('=',1)
    rows=[json.loads(l) for l in open(d+'/rows.jsonl')]
    n=len(rows); ne=0; ce=0; c0=0; n0=0; ev=0; newcall=0; fixed_next=0; evk={'dup':0,'badid':0,'err':0}
    for r in rows:
        tx=r['texts']; tc=r['tool_contents']; ok=bool(r['correct']) if not isinstance(r['correct'],float) or r['correct'] in (0.0,1.0) else r['correct']>=0.999
        calls=[call(t) for t in tx]; has=False
        for i,c in enumerate(tc):
            k=kind(c)
            if not k: continue
            has=True; ev+=1; evk[k]+=1
            if i+1<len(calls):
                nxt=calls[i+1]
                if nxt is not None and nxt not in calls[:i+1]: newcall+=1
                if i+1<len(tc) and kind(tc[i+1]) is None and nxt is not None: fixed_next+=1
        if has: ne+=1; ce+=ok
        else: n0+=1; c0+=ok
    print(json.dumps({'model':name,'n':n,'episodes_with_error':ne,'frac':round(ne/n,3),'correct_given_error':round(ce/max(1,ne),3),'correct_given_no_error':round(c0/max(1,n0),3),'error_events':ev,'by_kind':evk,'next_call_is_new':round(newcall/max(1,ev),3),'next_call_succeeds':round(fixed_next/max(1,ev),3)}))
