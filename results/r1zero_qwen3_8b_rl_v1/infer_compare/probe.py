import json, os
P=['/root/r1zero_valgen/42.jsonl','/root/r1zero_valgen/final_final_eval_r3_frontier_last/156.jsonl','/root/autodl-tmp/r1zero/f/eval_s20/gen_0.jsonl','/root/autodl-tmp/r1zero/sft/eval_full/gen_0.jsonl','/root/r1zero_valgen/final_final_eval_r2_best_v2/46.jsonl']
for p in P:
    with open(p) as f:
        d=json.loads(f.readline())
    print('##',p, {k:(str(v)[:160]) for k,v in d.items()})
