import sys
s=open('extract.py').read()
old="        cnt = collections.Counter()\n        for r in pq.read_table(os.path.join(R, 'run/data', f), columns=['data_source', 'reward_model', 'extra_info']).to_pylist():\n            ds = r['data_source']\n            out.append(dict(ds=ds, q=r['extra_info']['question'], gt=str(r['reward_model']['ground_truth']), idx=cnt[ds]))\n            cnt[ds] += 1\n"
new="        seen = {}\n        for r in pq.read_table(os.path.join(R, 'run/data', f), columns=['data_source', 'reward_model', 'extra_info']).to_pylist():\n            ds = r['data_source']\n            q = r['extra_info']['question']\n            if (ds, q) in seen:\n                continue\n            seen[(ds, q)] = 1\n            out.append(dict(ds=ds, q=q, gt=str(r['reward_model']['ground_truth']), idx=sum(1 for k in seen if k[0] == ds) - 1))\n"
assert old in s
open('extract.py','w').write(s.replace(old,new))
print('patched')
