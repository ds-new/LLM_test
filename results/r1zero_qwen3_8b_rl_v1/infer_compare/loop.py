"""统计 R1-Zero 被截断（>=8190 token）的回答里，在 "Answer:" 行和 \\boxed 之间来回改格式、直到截断的条数，
以及这类回答如果在循环开始处停下，答案是否已经正确。关键词匹配，近似。只读。"""
import json, re, sys
sys.path.insert(0, '/root/autodl-tmp/r1zero/ma')
sys.path.insert(0, '/root/autodl-tmp/r1zero/analysis_cmp_1129')
import reward_v2
from extract import SRC
GT = {}
for l in open('/root/autodl-tmp/r1zero/analysis_cmp_1129/questions.jsonl'):
    q = json.loads(l); GT[(q['ds'], q['idx'])] = q['gt']
for m in sys.argv[1:]:
    feats = [json.loads(l) for l in open('/root/autodl-tmp/r1zero/analysis_cmp_1129/feat_%s.jsonl' % m)]
    tr = loop = ok = 0
    by = {}
    for i, l in enumerate(open(SRC[m])):
        f = feats[i]
        if f['ntok'] < 8190:
            continue
        tr += 1
        o = json.loads(l)['output']
        tail = o[-3000:]
        if len(re.findall(r'Answer\s*:', tail)) >= 8 and len(re.findall(r'boxed format|the format|instruction', tail)) >= 3:
            loop += 1
            by[f['ds']] = by.get(f['ds'], 0) + 1
            ms = [mm for mm in re.finditer(r'Answer\s*:[^\n]*', o)]
            if ms:
                cut = o[:ms[0].end()]
                try:
                    if reward_v2.compute_score(f['ds'], cut, GT[(f['ds'], f['idx'])])['acc'] > .5:
                        ok += 1
                except Exception:
                    pass
    try:
        reward_v2.V1._kill_pool()
    except Exception:
        pass
    print(m, 'truncated', tr, 'format_loop', loop, 'first_answer_line_correct', ok, by, flush=True)
