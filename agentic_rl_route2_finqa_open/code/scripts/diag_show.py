import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507')
rows = [json.loads(l) for i, l in enumerate(open('/root/autodl-tmp/arl/r2/data/finqa_open/sft_tok_full_k3.jsonl')) if i in (3, 700)]
for r in rows:
    d = r['metadata']['finrl_sft']
    t, m = d['tokens'], d['loss_mask']
    pl = d['prompt_len']
    resp = t[pl:]
    print('=== SID', d['sid'], 'calls', d.get('n_calls'), 'tokens', len(t))
    seg, k = [], 0
    for x, f in zip(resp, m):
        if f: seg.append(x)
        elif seg:
            k += 1
            s = tok.decode(seg); seg = []
            if k <= 9 or k % 6 == 0: print('[%d]' % k, ' '.join(s.split())[:420])
    if seg: print('[last]', ' '.join(tok.decode(seg).split())[:420])
