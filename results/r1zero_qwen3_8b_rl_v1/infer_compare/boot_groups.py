"""用 out_cands.txt（每题 16 次里对几次/写完几次）对分组做按题配对 bootstrap。本地运行。"""
import random, statistics as st
rows = []
for l in open('remote_out/out_cands.txt'):
    ds, idx, rest = l.split(' ', 2)
    parts = [p.strip() for p in rest.split('|')]
    vals = []
    for p in parts:
        c, comp, tok, _ = p.split('/', 3)
        vals.append((int(c), int(comp), int(tok)))
    rows.append((ds, int(idx), vals))  # vals: s46, s156, E, F20

def boot(pairs, n=10000, seed=0):
    rnd = random.Random(seed)
    d = [b - a for a, b in pairs]
    m = sum(d) / len(d)
    bs = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(n))
    return round(100 * m, 2), round(100 * bs[int(.025 * n)], 2), round(100 * bs[int(.975 * n)], 2), len(d)

def grp(name, sel, a, b):
    pairs = [(r[2][a][0] / 16, r[2][b][0] / 16) for r in rows if sel(r)]
    print(name, boot(pairs))

grp('s46->s156 all129', lambda r: True, 0, 1)
grp('s46->s156 s46_complete16', lambda r: r[2][0][1] == 16, 0, 1)
grp('s46->s156 s46_complete<16', lambda r: r[2][0][1] < 16, 0, 1)
grp('s46->s156 s46_acc_0<x<16', lambda r: 0 < r[2][0][0] < 16, 0, 1)
grp('s46->s156 s46_acc0', lambda r: r[2][0][0] == 0, 0, 1)
grp('s46->F all129', lambda r: True, 0, 3)
grp('E->F all129', lambda r: True, 2, 3)
grp('E->F E_complete16', lambda r: r[2][2][1] == 16, 2, 3)
grp('E->F E_complete<16', lambda r: r[2][2][1] < 16, 2, 3)
grp('s156->F all129', lambda r: True, 1, 3)
grp('s156->F s156_complete16', lambda r: r[2][1][1] == 16, 1, 3)
# AIME only (no AMC)
grp('s46->s156 AIME only', lambda r: r[0] != 'amc23', 0, 1)
