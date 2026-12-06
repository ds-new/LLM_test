# cmp_texts.py A_dir B_dir -- first turn whose generated text differs between two evaluations of the same model
import json, sys, collections
def load(p):
    d = {}
    for l in open(p + '/rows.jsonl'):
        r = json.loads(l); d[r['sid']] = r
    return d
a = load(sys.argv[1]); b = load(sys.argv[2])
hist = collections.Counter(); pre = []; ident = 0; ex = []
for sid, ra in a.items():
    ta, tb = ra['texts'], b[sid]['texts']
    j = 0
    while j < len(ta) and j < len(tb) and ta[j] == tb[j]: j += 1
    if j == len(ta) == len(tb):
        ident += 1; continue
    hist[min(j, 12)] += 1
    if j < len(ta) and j < len(tb):
        x, y = ta[j], tb[j]; k = 0
        while k < len(x) and k < len(y) and x[k] == y[k]: k += 1
        pre.append(k)
        if len(ex) < 4: ex.append((sid, j, k, x[max(0, k - 60):k + 60].replace(chr(10), ' '), y[max(0, k - 60):k + 60].replace(chr(10), ' ')))
print('sessions', len(a), 'all texts identical', ident)
print('first differing turn (0-based, 12 = 12+):', sorted(hist.items()))
pre.sort()
if pre: print('common prefix chars at that turn: n', len(pre), 'min', pre[0], 'median', pre[len(pre) // 2], 'max', pre[-1], 'zero-prefix', sum(1 for k in pre if k == 0))
for e in ex: print(e)
