import json,sys
for name in sys.argv[1:]:
    rows=[json.loads(l) for l in open('/root/autodl-tmp/arl/r2/ckpt/%s/metrics_all.jsonl'%name)]
    print(name,len(rows))
    for a in range(0,len(rows),5):
        b=rows[a:a+5]; m=lambda k:sum(r.get(k,0) or 0 for r in b)/len(b)
        print(' steps %d-%d'%(a,a+len(b)-1),'trunc=%.3f text_end=%.3f sub=%.3f acc=%.3f gen_tok=%.0f turns=%.1f rep=%.4f ent=%.3f calls=%.1f gold_open=%.3f blind=%.3f'%(m('rollout/fin_truncated'),m('rollout/fin_text_end'),m('rollout/fin_submitted'),m('rollout/fin_acc'),m('rollout/fin_gen_tokens'),m('rollout/fin_n_turns'),m('rollout/repetition_frac'),m('train/entropy_loss'),m('rollout/fin_n_calls'),m('rollout/fin_gold_page_open_rate'),m('rollout/fin_blind_submit')))
    print(' eval:',' '.join('%d:%.3f'%(r['step']+1 if r['step'] else 0,r['eval/val']) for r in rows if 'eval/val' in r))
