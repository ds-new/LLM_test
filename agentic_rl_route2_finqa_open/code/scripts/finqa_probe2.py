"""FinQA probe 2: token lengths (sampled), mismatch examples, representative samples. python finqa_probe2.py RAW OUT"""
import json, random, re, sys
RAW, OUT = sys.argv[1], sys.argv[2]
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507/tokenizer.json')
data = json.load(open(f"{RAW}/raw/train.json"))
rng = random.Random(0)
idx = rng.sample(range(len(data)), 200)
def page_text(x):
    return '\n'.join(x['pre_text']) + '\n' + '\n'.join(' | '.join(r) for r in x['table']) + '\n' + '\n'.join(x['post_text'])
L = sorted(len(tok.encode(page_text(data[i])).ids) for i in idx)
Lt = sorted(len(tok.encode('\n'.join(' | '.join(r) for r in data[i]['table'])).ids) for i in idx)
Lg = sorted(len(tok.encode(' '.join(data[i]['qa']['gold_inds'].values())).ids) for i in idx)
q = lambda v: {'p10': v[len(v)//10], 'p50': v[len(v)//2], 'p90': v[9*len(v)//10], 'max': v[-1], 'mean': round(sum(v)/len(v), 1)}
out = {'tok_page': q(L), 'tok_table': q(Lt), 'tok_gold': q(Lg)}
pages = {}
for sp in ['train', 'dev', 'test']:
    for x in json.load(open(f"{RAW}/raw/{sp}.json")) if sp != 'train' else data:
        pages.setdefault(x['filename'], x)
comp = {}
for fn, x in pages.items():
    comp.setdefault(fn.split('/')[0], []).append(fn)
out['n_unique_pages'] = len(pages)
cs = rng.sample(sorted(comp), 5)
out['company_corpus_tokens'] = {c: [len(comp[c]), sum(len(tok.encode(page_text(pages[f])).ids) for f in comp[c])] for c in cs}
ex = []
for x in data[:400]:
    a = x['qa'];
    ex.append([a['answer'], a['exe_ans'], a['program']])
out['answer_examples'] = ex[:60]
def rep(cond):
    for x in data[1000:]:
        a = x['qa']
        if cond(a, x):
            return {'id': x['id'], 'question': a['question'], 'program': a['program'], 'exe_ans': a['exe_ans'], 'answer': a['answer'],
                    'gold_inds': a['gold_inds'], 'table': x['table'], 'n_text': len(x['pre_text']) + len(x['post_text'])}
nst = lambda a: len(re.findall(r"\w+\(", a['program']))
out['samples'] = [
    rep(lambda a, x: nst(a) == 1 and all(k.startswith('table') for k in a['gold_inds']) and len(a['gold_inds']) == 1),
    rep(lambda a, x: nst(a) == 2 and any(k.startswith('text') for k in a['gold_inds']) and any(k.startswith('table') for k in a['gold_inds'])),
    rep(lambda a, x: nst(a) >= 3 and len(x['table']) <= 8),
]
json.dump(out, open(OUT, 'w'), ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k not in ('samples', 'answer_examples')}))
