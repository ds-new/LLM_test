import json, sys
rows = [json.loads(l) for l in open('/root/autodl-tmp/runs/a800x2_s1/metrics.jsonl')]
v = [r for r in rows if any(k.startswith('val') or k.startswith('eval') for k in r)]
print('val rows', len(v), 'steps', [r.get('step') for r in v[-4:]])
for r in v[-2:]:
    print(json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in r.items()}, ensure_ascii=False)[:1500])

