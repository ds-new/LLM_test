"""打印指定题目的题面（截断）与某个模型的若干条回答的开头/结尾（截断）。只读。
用法: python show.py MODEL DS IDX KIND [N] [HEAD] [TAIL]
KIND: right / wrong / trunc / guessright / guesswrong / any / k=<j>(第 j 条)"""
import json, sys
sys.path.insert(0, '/root/autodl-tmp/r1zero/analysis_cmp_1129')
from extract import SRC, eval_rows, feat
import glob, re
m, ds, idx, kind = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 1
H = int(sys.argv[6]) if len(sys.argv) > 6 else 500
T = int(sys.argv[7]) if len(sys.argv) > 7 else 700
rows = eval_rows()
meta = [r for r in rows if r['ds'] == ds and r['idx'] == idx][0]
q = meta['q']
print('Q[%s %d] gt=%s :: %s' % (ds, idx, meta['gt'], q[:350].replace('\n', ' ')))
feats = [json.loads(l) for l in open('/root/autodl-tmp/r1zero/analysis_cmp_1129/feat_%s.jsonl' % m)]
files = sorted(glob.glob(SRC[m])) if m in ('E', 'F20') else [SRC[m]]
j, shown, line_no = -1, 0, -1
for f in files:
    for l in open(f):
        line_no += 1
        fr = feats[line_no]
        if fr['ds'] != ds or fr['idx'] != idx:
            continue
        j += 1
        ok = fr['acc'] > .5
        isg = bool(fr['guess'])
        trunc = (fr['finish'] == 'length') if m in ('E', 'F20') else (fr['ntok'] >= 8190)
        sel = {'right': ok, 'wrong': (not ok) and not trunc, 'trunc': trunc, 'guessright': ok and isg,
               'guesswrong': (not ok) and isg and not trunc, 'any': True}.get(kind, kind == 'k=%d' % j)
        if not sel:
            continue
        o = json.loads(l)['output'].replace('<|im_end|>', '').replace('<|endoftext|>', '')
        print('--- %s #%d acc=%d ntok=%s pred=%s how=%s guess=%s rep=%d multi=%d' % (m, j, ok, fr['ntok'], fr['pred'], fr['how'], fr['guess'], fr['rep'], fr['ndistinct_box']))
        print('HEAD:', o[:H].replace('\n', ' / '))
        if '</think>' in o and m in ('E', 'F20'):
            t = o.split('</think>')[0]
            print('THINK-END:', t[-400:].replace('\n', ' / '))
        print('TAIL:', o[-T:].replace('\n', ' / '))
        shown += 1
        if shown >= N:
            sys.exit(0)
