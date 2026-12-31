
import json,statistics as st
o=json.load(open('/root/autodl-tmp/lm05b_agents/c3_1230/c3sel_1230.json'))
print('top', {k:o[k] for k in ('seed','n_sel','maxlen','head_tokens','pygments','python','numpy','script_sha16','seconds','peak_rss_gib','time','tokenizer_sha16')})
print('train_tokens', sum(v['train_tokens'] for v in o['sources_info'].values()), 'shards', sum(v['shards'] for v in o['sources_info'].values()))
for n,D in o['domains'].items():
    rows=D['selected']
    print(n, {k:v for k,v in D.items() if k not in ('selected','distribution','copies_by_source','head_copies_by_source')})
    ts=[r['tokens_scored'] for r in rows]
    print(n,'n',len(rows),'tok min/med/max',min(ts),st.median(ts),max(ts),'at1024',sum(t==1024 for t in ts),'bytes/tok',round(sum(r['bytes'] for r in rows)/sum(ts),3),'repl_docs',sum(r['replacement_chars']>0 for r in rows),'repl_total',sum(r['replacement_chars'] for r in rows),'end_repl',sum(bool(r['ends_with_replacement']) for r in rows))
    if n=='code': print(n, 'code_line_share_median', D['distribution']['code_line_share_median'], 'over_half', D['distribution']['docs_code_lines_over_half'])
