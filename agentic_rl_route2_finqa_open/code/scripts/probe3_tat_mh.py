"""TAT-QA + MultiHiertt probe. python probe3_tat_mh.py RAWDIR OUT"""
import json, sys, re, collections, random
RAW, OUT = sys.argv[1], sys.argv[2]
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507/tokenizer.json')
rng = random.Random(0)
q = lambda v: (lambda v: {'n': len(v), 'mean': round(sum(v)/len(v), 2), 'p10': v[len(v)//10], 'p50': v[len(v)//2], 'p90': v[9*len(v)//10], 'max': v[-1]})(sorted(v)) if v else None
out = {'tatqa': {}, 'mh': {}}
T = f"{RAW}/tatqa_evalscope"
for sp, fn in [('train', 'tatqa_dataset_train.json'), ('dev', 'tatqa_dataset_dev.json'), ('test_gold', 'tatqa_dataset_test_gold.json')]:
    d = json.load(open(f"{T}/{fn}"))
    C = collections.Counter(); H = collections.defaultdict(list)
    for doc in d:
        tab = doc['table']['table']; H['tab_rows'].append(len(tab)); H['n_para'].append(len(doc['paragraphs']))
        for qq in doc['questions']:
            C['n_q'] += 1; C['type_' + str(qq.get('answer_type'))] += 1; C['from_' + str(qq.get('answer_from'))] += 1
            C['scale_' + (qq.get('scale') or 'none')] += 1
            C['has_derivation'] += bool(qq.get('derivation')); H['n_rel_para'].append(len(qq.get('rel_paragraphs') or []))
            if qq.get('answer_type') == 'arithmetic':
                H['deriv_ops'].append(len(re.findall(r"[-+*/]", qq.get('derivation') or '')))
    if sp == 'train':
        sm = rng.sample(d, 150)
        H['tok_ctx'] = [len(tok.encode('\n'.join(' | '.join(r) for r in x['table']['table']) + '\n' + '\n'.join(p['text'] for p in x['paragraphs'])).ids) for x in sm]
        out['tatqa']['samples'] = []
        want = ['arithmetic', 'span', 'multi-span', 'count']
        for x in d[50:]:
            for qq in x['questions']:
                if want and qq['answer_type'] == want[0] and (want[0] != 'arithmetic' or qq['answer_from'] == 'table-text'):
                    want.pop(0); out['tatqa']['samples'].append({'question': qq['question'], 'answer': qq['answer'], 'derivation': qq['derivation'], 'type': qq['answer_type'], 'from': qq['answer_from'], 'scale': qq['scale'], 'rel_paragraphs': qq['rel_paragraphs'], 'table': x['table']['table'][:4], 'n_para': len(x['paragraphs'])})
            if not want: break
    out['tatqa'][sp] = {'n_docs': len(d), 'counts': dict(C), 'dist': {k: q(v) for k, v in H.items()}}
import pyarrow.parquet as pq
M = f"{RAW}/multihiertt_roots/data"
for sp, fn in [('train', 'train-00000-of-00001.parquet'), ('validation', 'validation-00000-of-00001.parquet')]:
    t = pq.read_table(f"{M}/{fn}").to_pylist()
    C = collections.Counter(); H = collections.defaultdict(list)
    for x in t:
        C['n'] += 1
        H['n_tables'].append(len(x['tables'])); H['n_para'].append(len(x['paragraphs']))
        H['n_text_ev'].append(len(x['text_evidence'] or [])); H['n_table_ev'].append(len(x['table_evidence'] or []))
        prog = x['program'] or ''
        st = re.findall(r"\w+\(", prog); H['n_steps'].append(len(st))
        C['span_answer'] += not st
        tabs_ev = {e.split('-')[0] for e in (x['table_evidence'] or []) if '-' in str(e)}
        H['n_tables_in_ev'].append(len(tabs_ev))
        C['ev_' + ('both' if x['text_evidence'] and x['table_evidence'] else 'table' if x['table_evidence'] else 'text' if x['text_evidence'] else 'none')] += 1
    if sp == 'train':
        sm = rng.sample(t, 100)
        H['doc_chars'] = [sum(map(len, x['paragraphs'])) + sum(map(len, x['tables'])) for x in sm]
        H['tok_doc_text_plus_tables_stripped'] = [len(tok.encode('\n'.join(x['paragraphs']) + '\n' + '\n'.join(re.sub(r'<[^>]+>', ' ', h) for h in x['tables'])).ids) for x in sm]
        ex = []
        for x in t[100:]:
            k = len(re.findall(r"\w+\(", x['program'] or ''))
            if (len(ex) == 0 and k == 1) or (len(ex) == 1 and k == 2 and x['text_evidence']) or (len(ex) == 2 and k >= 3):
                ex.append({'uid': x['uid'], 'question': x['question'], 'answer': x['answer'], 'program': x['program'], 'text_evidence': x['text_evidence'],
                           'table_evidence': x['table_evidence'], 'n_tables': len(x['tables']), 'table0_html_head': x['tables'][0][:500],
                           'table_description_head': (x['table_description'] or '')[:600], 'ev_sentences': [x['paragraphs'][i][:200] for i in (x['text_evidence'] or [])[:3] if i < len(x['paragraphs'])]})
            if len(ex) == 3: break
        out['mh']['samples'] = ex
    out['mh'][sp] = {'counts': dict(C), 'dist': {k: q(v) for k, v in H.items()}, 'hist_steps': dict(sorted(collections.Counter(H['n_steps']).items()))}
    del t
json.dump(out, open(OUT, 'w'), ensure_ascii=False)
print(json.dumps({k: {s: v for s, v in d.items() if s != 'samples'} for k, d in out.items()})[:6000])
