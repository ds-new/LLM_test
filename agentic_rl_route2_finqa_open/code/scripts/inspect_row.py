import json,sys
r=json.loads(open(sys.argv[1]).readline())
def sh(o,d=0,pre=''):
    if isinstance(o,dict):
        for k,v in list(o.items())[:60]:
            t=type(v).__name__
            print(pre+str(k), t, (len(v) if hasattr(v,'__len__') else str(v)[:50]))
            if d<1 and isinstance(v,(dict,list)) and k in('summary','per_question','turns','texts','tool_contents','item','info','questions','meta'): sh(v,d+1,pre+'  ')
    elif isinstance(o,list) and o:
        if isinstance(o[0],dict): sh(o[0],d+1,pre+'[0] ')
        else: print(pre+'[0]', str(o[0])[:300].replace('\n',' | '))
sh(r)
