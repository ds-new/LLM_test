import json,sys
rows=[json.loads(l) for l in open('/root/autodl-tmp/arl/r2/ckpt/%s/metrics_all.jsonl'%sys.argv[1])]
b=[r for r in rows if r['step']>=10 and 'eval/val' not in r and (r['step']%10)!=0]
m=lambda k:sum(r.get(k,0) or 0 for r in b)/len(b)
print(len(rows),'n',len(b),' '.join(k.split('/')[-1]+'=%.1f'%m(k) for k in ('perf/step_time','perf/rollout_time','perf/train_time','perf/actor_train_time','perf/train_wait_time','perf/update_weights_time','perf/sleep_time','perf/wake_up_time','rollout/fin_gen_tokens','rollout/fin_obs_tokens','rollout/fin_train_tokens','rollout/fin_n_turns','rollout/fin_tokens_p50','rollout/prefix_cache_hit_rate','perf/actor_train_tok_per_s','perf/tokens_per_gpu_per_sec')))
print(' eval:',' '.join('%d:%.3f'%(r['step']+1 if r['step'] else 0,r['eval/val']) for r in rows if 'eval/val' in r))
