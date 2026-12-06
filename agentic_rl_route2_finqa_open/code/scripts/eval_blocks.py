import json,sys
for name in sys.argv[1:]:
    rows=[json.loads(l) for l in open('/root/autodl-tmp/arl/r2/ckpt/%s/metrics_all.jsonl'%name)]
    ks=sorted({k for r in rows for k in r if k.startswith('eval/')})
    if name==sys.argv[1]: print('keys',[k.replace('eval/fin_val/','') for k in ks])
    print(name)
    for r in rows:
        if 'eval/val' in r:
            g=lambda k:r.get('eval/fin_val/'+k)
            f=lambda v:('%.3f'%v if isinstance(v,float) else str(v))
            print(' step',r['step']+1 if r['step'] else 0,' '.join(k+'='+f(g(k)) for k in ('acc','submitted','truncated','text_end','n_calls','excess_calls','phi_final','gold_page_open_rate','dup_rate','invalid_rate','blind_submit','budget_exhausted','gen_tokens','tokens_p95') if g(k) is not None))
