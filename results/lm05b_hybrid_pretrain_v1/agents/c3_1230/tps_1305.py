
import json,statistics as st,sys
for r in sys.argv[1:]:
    v=[]
    for l in open('/root/autodl-tmp/runs/'+r+'/metrics.jsonl'):
        d=json.loads(l)
        if 'perf/tokens_per_sec' in d and 1000<=d.get('step',0)<=7630: v.append(d['perf/tokens_per_sec'])
    print(r, len(v), round(st.median(v)) if v else None)
