"""逐条抽取特征（只读；输出小文件到 analysis_cmp_1129/）。用法: python extract.py MODEL
MODEL in s46 s76 s156 E F20
每条生成输出一行 JSON（不含原文），字段见 feat()。"""
import collections, glob, hashlib, json, os, re, sys, time
R = '/root/autodl-tmp/r1zero'
OUT = R + '/analysis_cmp_1129'
sys.path.insert(0, R + '/ma')
import reward_v2  # noqa
from reward_v2 import final_answer, _norm_txt, _boxed_spans  # noqa

SRC = {
    's46': '/root/r1zero_valgen/final_final_eval_r2_best_v2/46.jsonl',
    's76': '/root/r1zero_valgen/final_final_eval_r2_last_v2/76.jsonl',
    's156': '/root/r1zero_valgen/final_final_eval_r3_frontier_last/156.jsonl',
    'E': R + '/sft/eval_full/gen_*.jsonl',
    'F20': R + '/f/eval_s20/gen_*.jsonl',
}
CJK = re.compile(r'[㐀-鿿]')
GUESS = re.compile(r"(best guess|my guess|\bguess\b|I'll go with|I will go with|I'm stuck|I am stuck|given the time|running out of time|time constraints?|I'm not sure|I am not sure|not entirely sure|I'll assume|I will assume|I'll take|I'll settle|I'll conclude|might be|probably|likely the answer|seems plausible|educated)", re.I)
WAIT = re.compile(r'\b(wait|Wait|hmm|Hmm|let me check|Let me verify|double-check)\b')


def eval_rows():
    import pyarrow.parquet as pq
    out = []
    for f in ['val.parquet', 'test_aime26.parquet']:
        seen = {}
        for r in pq.read_table(os.path.join(R, 'run/data', f), columns=['data_source', 'reward_model', 'extra_info']).to_pylist():
            ds = r['data_source']
            q = r['extra_info']['question']
            if (ds, q) in seen:
                continue
            seen[(ds, q)] = 1
            out.append(dict(ds=ds, q=q, gt=str(r['reward_model']['ground_truth']), idx=sum(1 for k in seen if k[0] == ds) - 1))
    return out


def rep_line(x):
    lines = [l.strip() for l in x.split('\n') if len(l.strip()) > 20]
    c = collections.Counter(lines)
    return (c.most_common(1)[0][1] if c else 0)


def feat(ds, idx, gt, output, acc, ntok, finish, kind):
    o = output.replace('<|im_end|>', '').replace('<|endoftext|>', '')
    has_think_open = '<think>' in o[:200]
    think_closed = '</think>' in o
    if kind == 'ef':
        ans_part = o.split('</think>')[-1] if think_closed else o[-3000:]
        think_len = len(o.split('</think>')[0]) if think_closed else len(o)
    else:
        ans_part = o
        think_len = None
    pred, how = final_answer(ans_part)
    tail = ans_part[-1500:]
    bx = [_norm_txt(b[1]) for b in _boxed_spans(tail)]
    tail600 = ans_part[-600:]
    g = GUESS.findall(tail600)
    first = o.lstrip()
    if first.startswith('<think>'):
        first = first[7:].lstrip()
    return dict(ds=ds, idx=idx, acc=acc, ntok=ntok, nchar=len(o), finish=finish,
                pred=(_norm_txt(pred)[:60] if pred else None), how=how,
                ans_line=bool(re.search(r'Answer\s*:', ans_part[-800:])),
                boxed_tail=bool(_boxed_spans(ans_part[-800:])),
                nbox_tail=len(bx), ndistinct_box=len(set(bx)),
                guess=[x.lower() for x in g][:3], rep=rep_line(o), cjk=bool(CJK.search(o)),
                think_open=has_think_open, think_closed=think_closed, think_chars=think_len,
                ans_chars=len(ans_part) if kind == 'ef' else None,
                wait=len(WAIT.findall(o)), open=first[:50])


def main(m):
    t0 = time.time()
    rows = eval_rows()
    qmap = {r['q']: r for r in rows}
    fo = open(os.path.join(OUT, 'feat_%s.jsonl' % m), 'w')
    n = 0
    if m in ('E', 'F20'):
        for f in sorted(glob.glob(SRC[m])):
            for l in open(f):
                r = json.loads(l)
                meta = qmap[r['q']]
                o = r['output'].replace('<|im_end|>', '').replace('<|endoftext|>', '')
                tail = o.split('</think>')[-1] if '</think>' in o else o[-3000:]
                try:
                    acc = float(reward_v2.compute_score(r['ds'], tail, r['gt']).get('acc', 0.0))
                except Exception:
                    acc = 0.0
                fo.write(json.dumps(feat(r['ds'], meta['idx'], r['gt'], r['output'], acc, r.get('n_tok'), r.get('finish'), 'ef'), ensure_ascii=False) + '\n')
                n += 1
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(R + '/run/ckpt/r1zero_qwen3_8b_dapo/global_step_156/actor/huggingface/tokenizer.json')
        for l in open(SRC[m]):
            r = json.loads(l)
            try:
                q = r['input'].split('the answer to the problem.\n\n', 1)[1].rsplit('\n\nRemember to put', 1)[0]
            except IndexError:
                continue
            if q not in qmap:
                continue
            meta = qmap[q]
            ntok = len(tok.encode(r['output'], add_special_tokens=False).ids)
            acc = float(float(r.get('acc', 0)) > 0.5)
            fo.write(json.dumps(feat(meta['ds'], meta['idx'], meta['gt'], r['output'], acc, ntok, None, 'r1'), ensure_ascii=False) + '\n')
            n += 1
    fo.close()
    try:
        reward_v2.V1._kill_pool()
    except Exception:
        pass
    print('DONE', m, n, round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'qlist':
        with open(os.path.join(OUT, 'questions.jsonl'), 'w') as fo:
            for r in eval_rows():
                fo.write(json.dumps(dict(ds=r['ds'], idx=r['idx'], gt=r['gt'], qhash=hashlib.md5(r['q'].encode()).hexdigest()[:8], qlen=len(r['q'])), ensure_ascii=False) + '\n')
        print('DONE qlist')
    else:
        main(sys.argv[1])
