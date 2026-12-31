# 2026-12-29 stage-1 end check: the descriptions registered at 17:05 for the (a) after-read test at 22889 (the verdict stays the
# registered 2-se one): Welch degrees of freedom, t, and the leave-one-out range of the difference in se units (leaving out
# one read document at a time). The groups are those of check_2240_reread2.py for the pair (22000, 22889): read in loader
# steps [21500, 22000) and not again in [22000, 22889), against not read in [20000, 22889); per-document change
# DiD(22889) - DiD(22000) with DiD relative to 10000. Reads did201.json and reread2_cache_2240.json; read-only; numpy only.
import json
import numpy as np
D = '/root/autodl-tmp/lm05b_agents/'
ST = json.load(open(D + 'did201.json'))
R, dup = ST['res'], ST['sel_dup']
C = json.load(open(D + 'reread2_cache_2240.json'))
assert [d['val_doc'] for d in C['docs']] == list(dup), 'document order differs'
B0 = C['b0']
RS = [d['read_steps'] for d in C['docs']]
pdoc = lambda s, tag: np.array(R[str(s)][tag]['nll_sum']) / np.array(R[str(s)][tag]['tokens'])
did = lambda s: (pdoc(s, 'dup') - pdoc(B0, 'dup')) - (pdoc(s, 'clean') - pdoc(B0, 'clean'))
a, b = 22000, 22889
rr = np.array([any(a - 500 <= t < a for t in rs) and not any(a <= t < b for t in rs) for rs in RS])
nn = np.array([not any(a - 2000 <= t < b for t in rs) for rs in RS])
x = did(b) - did(a)
x1, x2 = x[rr], x[nn]


def welch(u, v):
    s1, s2 = u.var(ddof=1) / len(u), v.var(ddof=1) / len(v)
    d, se = u.mean() - v.mean(), np.sqrt(s1 + s2)
    df = (s1 + s2) ** 2 / (s1 ** 2 / (len(u) - 1) + s2 ** 2 / (len(v) - 1))
    return d, se, df


d, se, df = welch(x1, x2)
print('(a) %d -> %d: read n %d mean %+.4f | not read n %d mean %+.4f | difference %+.4f (se %.4f, Welch df %.1f, t %.2f)' % (
    a, b, len(x1), x1.mean(), len(x2), x2.mean(), d, se, df, d / se))
loo = [welch(np.delete(x1, i), x2) for i in range(len(x1))]
print('leave one read document out (%d fits): difference %+.4f to %+.4f, %.2f to %.2f se' % (
    len(loo), min(l[0] for l in loo), max(l[0] for l in loo), min(l[0] / l[1] for l in loo), max(l[0] / l[1] for l in loo)))
print('read-group values (sorted):', ' '.join('%+.3f' % v for v in sorted(x1)))
print('read-group documents with a positive change: %d of %d' % (int((x1 > 0).sum()), len(x1)))
