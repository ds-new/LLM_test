"""补充统计：答案集中度（排除没写答案的）、两模型共有的集中错误答案、挑例子用的每题列表。只读。"""
import collections, json, sys
sys.path.insert(0, '/root/autodl-tmp/r1zero/analysis_cmp_1129')
from agg import load, byq, MULTI, mean

M = {m: load(m) for m in ['s46', 's156', 'E', 'F20']}
what = sys.argv[1]
if what == 'conc':
    for m, rows in M.items():
        Q = byq([r for r in rows if r['ds'] in MULTI])
        conc, wconc, low, lowc = [], [], 0, 0
        for k, v in Q.items():
            ps = collections.Counter(r['pred'] for r in v if r['pred'] is not None)
            if ps:
                conc.append(ps.most_common(1)[0][1] / sum(ps.values()))
            w = collections.Counter(r['pred'] for r in v if r['pred'] is not None and r['acc'] < .5)
            if sum(w.values()) >= 4:
                wconc.append(w.most_common(1)[0][1] / sum(w.values()))
            a = sum(r['acc'] > .5 for r in v) / len(v)
            if a < .1:
                low += 1
                if w and w.most_common(1)[0][1] / len(v) >= .5:
                    lowc += 1
        print(m, 'top_share_among_answered', mean(conc), 'wrong_top_share(>=4 wrong answered)', mean(wconc), len(wconc), 'q_acc<10%', low, 'of_which_same_wrong>=50%_of_16', lowc)
elif what == 'shared':
    for a, b in (('s46', 's156'), ('s156', 'F20'), ('E', 'F20'), ('s156', 'E')):
        QA = byq([r for r in M[a] if r['ds'] in MULTI]); QB = byq([r for r in M[b] if r['ds'] in MULTI])
        both, same = 0, []
        for k in QA:
            def top(v):
                w = collections.Counter(r['pred'] for r in v if r['pred'] is not None and r['acc'] < .5)
                acc = sum(r['acc'] > .5 for r in v) / len(v)
                t = w.most_common(1)[0] if w else (None, 0)
                return acc, t[0], t[1]
            x, y = top(QA[k]), top(QB[k])
            if x[0] < .1 and y[0] < .1 and x[2] >= 5 and y[2] >= 5:
                both += 1
                if x[1] == y[1]:
                    same.append((k[0], k[1], x[1], x[2], y[2]))
        print(a, b, 'both<10%&top_wrong>=5/16', both, 'same_top_wrong', len(same), same)
elif what == 'cands':
    Qs = {m: byq([r for r in rows if r['ds'] in MULTI]) for m, rows in M.items()}
    for k in sorted(Qs['s156']):
        out = [k[0], k[1], Qs['s156'][k][0].get('gt') if False else None]
        row = []
        for m in ('s46', 's156', 'E', 'F20'):
            v = Qs[m][k]
            ps = collections.Counter(r['pred'] for r in v)
            t = ps.most_common(1)[0]
            row.append('%d/%d/%d/%s:%d/g%d' % (sum(r['acc'] > .5 for r in v), sum(r['complete'] for r in v), int(mean([r['ntok'] for r in v])), str(t[0])[:12], t[1], sum(r['isguess'] for r in v)))
        print(k[0], k[1], ' | '.join(row))
elif what == 'math':
    Qs = {m: byq([r for r in rows if r['ds'] == 'math500']) for m, rows in M.items()}
    for k in sorted(Qs['s156'], key=lambda x: x[1]):
        v = [Qs[m][k][0] for m in ('s46', 's156', 'E', 'F20')]
        sig = ''.join('1' if r['acc'] > .5 else ('t' if r['trunc'] else '0') for r in v)
        if sig not in ('1111',):
            print(k[1], sig, ' '.join('%s:%d:%s' % (m, r['ntok'], str(r['pred'])[:10]) for m, r in zip(('s46', 's156', 'E', 'F20'), v)))
