"""汇总 feat_*.jsonl（extract.py 的输出），打印紧凑的 JSON 结果。只读。
用法: python agg.py overall|groups|behavior|cands"""
import collections, json, math, os, re, statistics as st, sys
OUT = '/root/autodl-tmp/r1zero/analysis_cmp_1129'
MODELS = ['s46', 's76', 's156', 'E', 'F20']
DS = ['math500', 'amc23', 'aime24', 'aime25', 'aime26']
MULTI = ['amc23', 'aime24', 'aime25', 'aime26']


def load(m):
    p = os.path.join(OUT, 'feat_%s.jsonl' % m)
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p)]
    ef = m in ('E', 'F20')
    for r in rows:
        if ef:
            r['trunc'] = r['finish'] == 'length'
            r['complete'] = r['finish'] == 'stop' and r['think_closed']
        else:
            r['trunc'] = (r['ntok'] or 0) >= 8190
            r['complete'] = (not r['trunc']) and r['pred'] is not None
        r['haspred'] = r['pred'] is not None
        r['multi'] = r['ndistinct_box'] >= 2
        r['isguess'] = bool(r['guess'])
        r['isrep'] = r['rep'] >= 5
    return rows


def med(x):
    return round(st.median(x), 0) if x else None


def mean(x):
    return round(sum(x) / len(x), 4) if x else None


def byq(rows):
    d = collections.defaultdict(list)
    for r in rows:
        d[(r['ds'], r['idx'])].append(r)
    return d


def passk(n, c, k):
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def overall(M):
    res = {}
    for m, rows in M.items():
        res[m] = {}
        for ds in DS:
            rs = [r for r in rows if r['ds'] == ds]
            if not rs:
                continue
            comp = [r for r in rs if r['complete']]
            Q = byq(rs)
            o = dict(n=len(rs), nq=len(Q), acc=mean([r['acc'] for r in rs]),
                     complete=mean([r['complete'] for r in rs]), trunc=mean([r['trunc'] for r in rs]),
                     haspred=mean([r['haspred'] for r in rs]), ans_line=mean([r['ans_line'] for r in rs]),
                     boxed=mean([r['boxed_tail'] for r in rs]),
                     acc_complete=mean([r['acc'] for r in comp]),
                     tok_mean=round(mean([r['ntok'] for r in rs]), 0), tok_med=med([r['ntok'] for r in rs]),
                     chr_mean=round(mean([r['nchar'] for r in rs]), 0), chr_med=med([r['nchar'] for r in rs]),
                     tok_med_right=med([r['ntok'] for r in rs if r['acc'] > 0.5]),
                     tok_med_wrong_complete=med([r['ntok'] for r in comp if r['acc'] < 0.5]),
                     tok_med_wrong_all=med([r['ntok'] for r in rs if r['acc'] < 0.5]))
            if ds in MULTI:
                cs = [(len(v), sum(r['acc'] > 0.5 for r in v)) for v in Q.values()]
                o.update(pass1=mean([passk(n, c, 1) for n, c in cs]), pass4=mean([passk(n, c, 4) for n, c in cs]),
                         pass16=mean([passk(n, c, min(16, n)) for n, c in cs]),
                         all_right=sum(c == n for n, c in cs), all_wrong=sum(c == 0 for n, c in cs))
            res[m][ds] = o
        # pooled over 4 original sets equal-weight
        res[m]['macro4'] = mean([res[m][d]['acc'] for d in DS[:4] if d in res[m]])
    return res


def qacc(rows):
    Q = byq(rows)
    return {k: (sum(r['acc'] > 0.5 for r in v) / len(v), sum(r['complete'] for r in v) / len(v), len(v),
                mean([r['ntok'] for r in v])) for k, v in Q.items()}


def groups(M, base, others, sets, key='acc'):
    """按 base 模型每题正确率（key=acc）或写完率（key=comp）分组，看 others 的变化。"""
    B = qacc(M[base])
    O = {m: qacc(M[m]) for m in others}
    keys = [k for k in B if k[0] in sets and all(k in O[m] for m in others)]
    N = len(keys)

    def bin_of(v):
        if key == 'acc':
            a = v[0]
            return '0' if a == 0 else ('1' if a == 1 else ('<=25%' if a <= .25 else ('<75%' if a < .75 else '>=75%')))
        c = v[1]
        return 'all' if c == 1 else ('75-99%' if c >= .75 else ('25-75%' if c >= .25 else '<25%'))
    g = collections.defaultdict(list)
    for k in keys:
        g[bin_of(B[k])].append(k)
    out = {'N': N}
    for b, ks in sorted(g.items()):
        row = dict(nq=len(ks), base_acc=mean([B[k][0] for k in ks]), base_comp=mean([B[k][1] for k in ks]),
                   base_tok=round(mean([B[k][3] for k in ks]), 0))
        for m in others:
            a = mean([O[m][k][0] for k in ks])
            row[m] = dict(acc=a, comp=mean([O[m][k][1] for k in ks]), tok=round(mean([O[m][k][3] for k in ks]), 0),
                          contrib_pts=round(100 * len(ks) / N * (a - row['base_acc']), 2))
        out[b] = row
    tot = {m: dict(base=mean([B[k][0] for k in keys]), after=mean([O[m][k][0] for k in keys])) for m in others}
    out['total'] = tot
    # per-question moves
    for m in others:
        d = [O[m][k][0] - B[k][0] for k in keys]
        out['moves_' + m] = dict(up10=sum(x > .10 for x in d), down10=sum(x < -.10 for x in d), same=sum(abs(x) <= .10 for x in d),
                                 up50=sum(x >= .5 for x in d), down30=sum(x <= -.3 for x in d))
    return out


def behavior(M):
    res = {}
    for m, rows in M.items():
        o = {}
        for scope, sets in (('math500', ['math500']), ('amc_aime', MULTI)):
            rs = [r for r in rows if r['ds'] in sets]
            comp = [r for r in rs if r['complete']]
            hw = collections.Counter(r['how'] for r in rs)
            op = collections.Counter(re.sub(r'\s+', ' ', r['open'])[:30] for r in rs)
            gs = [r for r in comp if r['isguess']]
            ng = [r for r in comp if not r['isguess']]
            mu = [r for r in comp if r['multi']]
            si = [r for r in comp if not r['multi']]
            kw = collections.Counter(x for r in comp for x in r['guess'])
            x = dict(n=len(rs), how={k: round(v / len(rs), 4) for k, v in hw.most_common()},
                     ans_line=mean([r['ans_line'] for r in rs]), boxed=mean([r['boxed_tail'] for r in rs]),
                     ans_line_and_boxed=mean([r['ans_line'] and r['boxed_tail'] for r in rs]),
                     top_open=[(k, round(v / len(rs), 3)) for k, v in op.most_common(5)],
                     n_open_distinct=len(op),
                     guess_rate=mean([r['isguess'] for r in comp]), guess_acc=mean([r['acc'] for r in gs]), noguess_acc=mean([r['acc'] for r in ng]),
                     guess_kw=kw.most_common(8),
                     multi_rate=mean([r['multi'] for r in comp]), multi_acc=mean([r['acc'] for r in mu]), single_acc=mean([r['acc'] for r in si]),
                     rep5=mean([r['isrep'] for r in rs]), rep5_trunc=mean([r['isrep'] for r in rs if r['trunc']]),
                     trunc_rep_share=mean([r['isrep'] for r in rs if r['trunc']]),
                     cjk=mean([r['cjk'] for r in rs]), wait=round(mean([r['wait'] for r in rs]), 2),
                     think_open=mean([r['think_open'] for r in rs]), think_closed=mean([r['think_closed'] for r in rs]))
            if m in ('E', 'F20'):
                cc = [r for r in rs if r['think_closed']]
                x.update(think_chars_med=med([r['think_chars'] for r in cc]), ans_chars_med=med([r['ans_chars'] for r in cc]))
            if sets == MULTI:
                Q = byq(rs)
                conc, low, low_conc = [], 0, 0
                for k, v in Q.items():
                    ps = collections.Counter(r['pred'] for r in v)
                    conc.append(ps.most_common(1)[0][1] / len(v))
                    a = sum(r['acc'] > .5 for r in v) / len(v)
                    if a < .1:
                        low += 1
                        wr = collections.Counter(r['pred'] for r in v if r['acc'] < .5 and r['pred'] is not None)
                        if wr and wr.most_common(1)[0][1] / len(v) >= .6:
                            low_conc += 1
                x.update(top_pred_share=mean(conc), q_acc_lt10=low, q_lt10_same_wrong60=low_conc)
            o[scope] = x
        res[m] = o
    return res


def shared_wrong(M, a, b):
    """两个模型在同一题上最常见的错误答案是否相同（AMC/AIME，两者准确率都 < 10% 且错误答案集中度 >= 40%）。"""
    out = []
    QA, QB = byq([r for r in M[a] if r['ds'] in MULTI]), byq([r for r in M[b] if r['ds'] in MULTI])
    for k in QA:
        if k not in QB:
            continue
        res = []
        for Q in (QA, QB):
            v = Q[k]
            acc = sum(r['acc'] > .5 for r in v) / len(v)
            wr = collections.Counter(r['pred'] for r in v if r['acc'] < .5 and r['pred'] is not None)
            top = wr.most_common(1)[0] if wr else (None, 0)
            res.append((acc, top[0], top[1] / len(v)))
        if res[0][0] < .1 and res[1][0] < .1 and res[0][2] >= .4 and res[1][2] >= .4:
            out.append(dict(q=k, a=res[0], b=res[1], same=res[0][1] == res[1][1]))
    return dict(n=len(out), same=sum(x['same'] for x in out), items=out)


def cands(M):
    """为挑例子列出每题的跨模型统计（AMC/AIME）。"""
    Qs = {m: byq([r for r in rows if r['ds'] in MULTI]) for m, rows in M.items()}
    keys = sorted(Qs['s156'])
    out = []
    for k in keys:
        row = [k[0], k[1]]
        for m in ('s46', 's156', 'E', 'F20'):
            v = Qs[m].get(k, [])
            if not v:
                row.append(None)
                continue
            ps = collections.Counter(r['pred'] for r in v)
            row.append([sum(r['acc'] > .5 for r in v), sum(r['complete'] for r in v), int(mean([r['ntok'] for r in v])),
                        ps.most_common(1)[0], sum(r['isguess'] for r in v), sum(r['multi'] for r in v)])
        out.append(row)
    return out


if __name__ == '__main__':
    M = {m: load(m) for m in MODELS}
    M = {m: v for m, v in M.items() if v}
    what = sys.argv[1]
    if what == 'overall':
        print(json.dumps(overall(M), ensure_ascii=False))
    elif what == 'groups':
        R = {}
        R['s46_to_156_multi_acc'] = groups(M, 's46', ['s156', 'F20'], MULTI, 'acc')
        R['s46_to_156_multi_comp'] = groups(M, 's46', ['s156', 'F20'], MULTI, 'comp')
        R['s46_to_156_math_acc'] = groups(M, 's46', ['s156', 'F20'], ['math500'], 'acc')
        R['s46_to_156_math_comp'] = groups(M, 's46', ['s156', 'F20'], ['math500'], 'comp')
        R['E_to_F_multi_comp'] = groups(M, 'E', ['F20'], MULTI, 'comp')
        R['E_to_F_multi_acc'] = groups(M, 'E', ['F20'], MULTI, 'acc')
        R['E_to_F_math_comp'] = groups(M, 'E', ['F20'], ['math500'], 'comp')
        R['s156_to_F_multi_acc'] = groups(M, 's156', ['F20'], MULTI, 'acc')
        print(json.dumps(R, ensure_ascii=False))
    elif what == 'behavior':
        print(json.dumps(behavior(M), ensure_ascii=False))
    elif what == 'shared':
        for a, b in (('s46', 's156'), ('s156', 'F20'), ('E', 'F20')):
            s = shared_wrong(M, a, b)
            print(a, b, s['n'], s['same'], [(x['q'], x['a'][1], round(x['a'][2], 2), x['b'][1], round(x['b'][2], 2)) for x in s['items']])
    elif what == 'cands':
        for r in cands(M):
            print(json.dumps(r, ensure_ascii=False))
    elif what == 'check':
        for m, rows in M.items():
            Q = byq(rows)
            print(m, len(rows), len(Q), collections.Counter(len(v) for v in Q.values()))
