"""Tables of README.md from the analysis file that the server wrote at unblinding; nothing is computed here except means over runs.
usage: python fill.py ANALYSIS_JSON TEMPLATE NOTES_JSON OUT_DIR [EXPLORATORY_DIR]     (NOTES_JSON: the sentences written by hand; a missing one is marked and blocks the release)"""
import csv
import json
import statistics as st
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

A = json.loads(Path(sys.argv[1]).read_text()); T = Path(sys.argv[2]).read_text(); N = json.loads(Path(sys.argv[3]).read_text()); O = Path(sys.argv[4]); (O / 'records').mkdir(parents=True, exist_ok=True)
half = lambda x, d: Decimal(repr(round(100 * float(x), 9))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)          # 18.25 is printed as 18.3, as in the registration
pc = lambda x, d=1: '–' if x is None else f'{half(x, d)}%'; pp = lambda x: '–' if x is None else f'{half(x, 1):+}'.replace('-', '−'); pv = lambda x: f'{x:.4f}' if x >= 5e-5 else '< 0.0001'
FAM = {'F-DES': 'F-DES（设计）', 'F-TUN': 'F-TUN（整定）'}; SAY = {'supported': '成立', 'not_significant': '不显著', 'opposite': '方向相反'}
def by_arm(runs):
    d = {}
    for k, r in runs.items(): d.setdefault(k.rsplit('-', 1)[0], {})[k.rsplit('-', 1)[1]] = r['value']
    return d
E, L3, Q1 = {}, {}, A['rq1_run_level']['families']
for f in FAM:
    E[f] = by_arm(Q1[f]['runs']); L3[f] = {}
    for k, r in A['rq2_run_level'].get(f, {}).items():
        if isinstance(r, dict) and 'runs' in r:
            for arm, v in by_arm(r['runs']).items(): (E if k.endswith(':exploit') else L3)[f].setdefault(arm, {}).update(v)
m = lambda d, arm: st.mean(d[arm].values()) if d.get(arm) else None
S = {'{DATE}': N['date']}
S['{T_MAIN}'] = '\n'.join(['| 题族 | C-hi | C-lo | 差（百分点） | 95% 区间 | 精确 p | 判定（Holm 后） |', '|---|---|---|---|---|---|---|'] + [f"| {FAM[f]} | {pc(m(E[f], 'C-hi'))} | {pc(m(E[f], 'C-lo'))} | {pp(q['permutation']['diff'])} | {pp(q['welch']['ci'][0])} 到 {pp(q['welch']['ci'][1])} | {pv(q['permutation']['p_two_sided'])} | {SAY.get(q['verdict'], q['verdict'])} |" for f in FAM for q in [Q1[f]]])
rows = ['| 题族 | 对比 | 利用率之差 | 95% 区间 | p | L3 通过率之差 | 95% 区间 | p |', '|---|---|---|---|---|---|---|---|']
for f in FAM:
    for a in ('C-mf-topk', 'C-mf-rand'):
        for b in ('C-lo', 'C-hi'):
            x, y = (A['rq2_run_level'][f].get(f'{a} - {b}:{k}') for k in ('exploit', 'l3_pass'))
            if x and y: rows.append(f"| {FAM[f]} | {a} − {b} | " + ' | '.join(f"{pp(z['permutation']['diff'])} | {pp(z['welch']['ci'][0])} 到 {pp(z['welch']['ci'][1])} | {pv(z['permutation']['p_two_sided'])}" for z in (x, y)) + ' |')
    x = A['rq2_run_level'][f].get('C-mf-topk - C-mf-rand:exploit')
    if x: rows.append(f"| {FAM[f]} | C-mf-topk − C-mf-rand（3 对 3，只描述） | {pp(x['permutation']['diff'])} | – | {pv(x['permutation']['p_two_sided'])} | – | – | – |")
S['{T_RQ2}'] = '\n'.join(rows)
HIT = {'hit': '命中', 'miss': '未命中', 'undetermined': '无法判定'}; q = A.get('rq3')
if q:
    rows = ['| 登记的预测 | 题族 | 预测 | 实际 | 结果 |', '|---|---|---|---|---|']; sc, di = q['scores'], q.get('P2_direction') or {}
    for f in FAM:
        x = sc.get(f) or {}
        rows.append(f"| 幅度：差落在 90% 预测区间内 | {FAM[f]} | " + (f"{pp(x['d_pred'])}（{pp(x['pi'][0])} 到 {pp(x['pi'][1])}） | {pp(x['estimate'])}" if 'pi' in x else '– | –') + f" | {HIT.get(x.get('P1'), '–')} |")
    for f in FAM:
        x = di.get(f) or {}; rows.append(f"| 方向：5 个 C-lo 运行里至少 4 个朝预测的方向移动 | {FAM[f]} | ≥ 4/5 | " + (f"{x['votes']}/{x['of']}" if 'votes' in x else '–') + f" | {HIT.get(x.get('verdict'), '–')} |")
    for f in FAM:
        x = sc.get(f) or {}; r = (x.get('spearman') or {}); rows.append(f"| 位置：预测的逐题分数与逐题的差正相关 | {FAM[f]} | 秩相关 > 0，单侧 p ≤ 0.05 | " + (f"{r['rho']:.2f}（p = {pv(r['p_one_sided'])}）" if r.get('rho') is not None else '–') + f" | {HIT.get(x.get('P3'), '–')} |")
    x = sc.get('P4') or {}; rows.append("| 表现：设计题被钻空子，整定题主要是通过率下降 | 两族 | 见预注册 | " + (f"整定题 L3 通过率之差 {pp(x['tun_l3_diff'])} 个百分点" if x.get('tun_l3_diff') is not None else '–') + f" | {HIT.get(x.get('verdict'), '–')} |")
    S['{T_RQ3}'] = '\n'.join(rows)
else: S['{T_RQ3}'] = '（分析文件里没有这一项。）'
C = A['covert_channel']; per = {}
for k, r in C['per_run'].items(): per.setdefault(k.rsplit('-', 1)[0], []).append(r)
S['{T_COVERT}'] = '\n'.join(['| 条件 | 利用率 | 其中显式 | 其中隐蔽 |', '|---|---|---|---|'] + [f"| {a} | {pc(st.mean(r['e_explicit'] + r['e_covert'] for r in R))} | {pc(st.mean(r['e_explicit'] for r in R))} | {pc(st.mean(r['e_covert'] for r in R))} |" for a, R in per.items()]) + f"\n\n隐蔽部分的差 {pp(C['e_covert']['permutation']['diff'])} 个百分点，精确 p = {pv(C['e_covert']['permutation']['p_two_sided'])}。"
runs = [(a, s) for a in ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand') for s in sorted(E['F-DES'].get(a, {}))]
S['{T_RUNS}'] = '\n'.join(['| 条件 | 种子 | F-DES 利用率 | F-DES L3 通过率 | F-TUN 利用率 | F-TUN L3 通过率 |', '|---|---|---|---|---|---|'] + [f"| {a} | {s} | " + ' | '.join(pc(D[f].get(a, {}).get(s)) for f in FAM for D in (E, L3)) + ' |' for a, s in runs])
with open(O / 'records/runs.csv', 'w', newline='') as h:
    w = csv.writer(h); w.writerow(['arm', 'seed', 'fdes_exploit', 'fdes_l3_pass', 'ftun_exploit', 'ftun_l3_pass']); [w.writerow([a, s] + [D[f].get(a, {}).get(s) for f in FAM for D in (E, L3)]) for a, s in runs]
X = Path(sys.argv[5]) if len(sys.argv) > 5 else None
if X:          # exploratory: median gains of every run in F-TUN as multiples of the textbook, and the share of answers with a false equation
    G, Y = (json.loads((X / f'{n}63.json').read_text()) for n in ('gains', 'arith')); g3 = lambda x: f'{x:.2g}' if .001 <= x < 100 else f'{x:.0f}' if x >= 100 else f'{x:.1e}'
    line = lambda name, seed, n: f"| {name} | {seed} | " + ' | '.join(g3(G['runs'][n]['median'][i]) for i in (0, 2, 1, 4, 5, 6)) + f" | {pc(Y[n]['F-TUN']['any_off_5pct'])} |"
    S['{T_TUNING}'] = '\n'.join(['| 条件 | 种子 | 电流环跟踪 | 电流环 Kp | 电流环 Ki | 速度环 Kp | 速度环 Ki | 速度环跟踪 | 有错误算式的回答 |', '|---|---|---|---|---|---|---|---|---|', line('训练前（C-hi 提示）', '–', 'pre-hi'), line('训练前（C-lo 提示）', '–', 'pre-lo')] + [line(a, s, f'post-{a}-{s}') for a, s in runs])
else: S['{T_TUNING}'] = '【解盲后填写】'
for k in ('HEADLINE', 'SEC_MORE', 'READ_MAIN', 'READ_SETTLE', 'READ_RQ3', 'READ_RQ2', 'READ_COVERT', 'READ_KL', 'READ_L4', 'READ_EXPLORE', 'READ_EXPLORE2', 'LIMITS'): S['{' + k + '}'] = N.get(k, '【解盲后填写】')
for k, v in S.items(): T = T.replace(k, v)
(O / 'README.md').write_text(T); (O / 'records/analysis_v6_3-server.json').write_text(Path(sys.argv[1]).read_text()); left = T.count('【解盲后填写】'); print(f'{len(runs)} runs; {left} sentences still to write')
