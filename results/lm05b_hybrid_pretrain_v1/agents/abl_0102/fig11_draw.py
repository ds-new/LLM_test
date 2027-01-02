#!/usr/bin/env python3
"""Draw figure 11 of REPORT.md (the 01-02 MoE comparison: an 8-expert top-2 MoE with a shared expert, a dense FFN with
the same total parameters, and the same-seed base) from the package's own records, with plain matplotlib.
Reads records/moe_0102_results.json and records/moe_routing_0102_r5.csv next to this script and
../abl_1231/records/abl_1231_curves_compact.json; writes fig11_moe_0102.png into the current folder (or the path given
as the first argument). Chinese labels need a CJK font; Noto Sans CJK SC is tried first. The figure in figures/ was
drawn in a Claude Science cell with the same drawing code and the plugin's figure-style settings (font sizes 11/10/9,
open frame, 400 dpi, tight bounding box).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

HERE = Path(__file__).resolve().parent
RES = HERE / 'records' / 'moe_0102_results.json'
ROUT = HERE / 'records' / 'moe_routing_0102_r5.csv'
CUR31 = HERE.parent / 'abl_1231' / 'records' / 'abl_1231_curves_compact.json'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('fig11_moe_0102.png')
plt.rcParams.update({'font.family': ['Noto Sans CJK SC', 'PingFang SC', 'Microsoft YaHei', 'SimHei', 'sans-serif'],
                     'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                     'legend.fontsize': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'axes.unicode_minus': False})


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight='bold', va='bottom', ha='left')


R = json.load(open(RES))
RT = list(csv.DictReader(open(ROUT)))
C31 = json.load(open(CUR31))
thr = R['threshold']
comp = {c['tag']: c for c in R['comparisons']}
MO, D3, BS = 't0102_moe', 't0102_dense3', 't0102_base'
S1, S2 = 't1231_a0_base_s1', 't1231_a0_base_s2'
doms = ['math', 'en_web', 'zh_web', 'code', 'wiki']
dname = {'math': '数学', 'en_web': '英文', 'zh_web': '中文', 'code': '代码', 'wiki': '维基'}
U = r'$10^{-3}$'
st = [int(s) for s in R['curves'][BS]['evals']]
assert st == C31['eval_steps'] and C31['eval_cols'][0] == 'mean'
e1 = np.array(C31['runs'][S1]['evals'])[:, 0]; e2 = np.array(C31['runs'][S2]['evals'])[:, 0]
refc, half = (e1 + e2) / 2, np.abs(e1 - e2) / 2
col = {MO: '#009E73', D3: '#E69F00', BS: '#6B6B6B'}
mk = {MO: 'o', D3: 's', BS: 'D'}
name = {MO: 'MoE（8 选 2 + 共享专家）', D3: '同总参数的稠密 FFN', BS: '同种子基线'}

fig, axs = plt.subplots(2, 2, figsize=(6.42, 6.9), layout="constrained")
a1, a2, a3, a4 = axs.ravel()

# a: final differences, raw (classed by G1) and the two unclassed adjustments
tags = ['m1', 'm2', 'm3', 'q1', 'q2']
lab = {'m1': 'm1  MoE − 基线', 'm2': 'm2  稠密 − 基线', 'm3': 'm3  MoE − 稠密', 'q1': 'MoE − 参照', 'q2': '稠密 − 参照'}
ys = np.arange(len(tags))[::-1]
a1.axvspan(-thr * 1000, thr * 1000, color="#EDEDED", zorder=0)
a1.axvline(0, color='#9E9E9E', lw=0.8, zorder=1)
allx = []
for y, t in zip(ys, tags):
    c = comp[t]
    colr = '#0072B2' if c['class'] == 'lower' else ('#D55E00' if c['class'] == 'higher' else '#6B6B6B')
    mkr = 'o' if c['class'] == 'lower' else 's'
    v, vt, vc = c['delta_mean'] * 1000, c['delta_time_adjusted'] * 1000, c['delta_compute_adjusted'] * 1000
    allx += [v, vt, vc]
    a1.plot([min(v, vt, vc), max(v, vt, vc)], [y, y], color='#C8C8C8', lw=1.0, zorder=2)
    a1.plot(vt, y, marker='D', ms=5.5, mfc='white', mec='black', mew=1.0, ls='none', zorder=3)
    if abs(vc - v) > 0.3:
        a1.plot(vc, y, marker='^', ms=6, mfc='white', mec='#0072B2', mew=1.0, ls='none', zorder=3)
    a1.plot(v, y, marker=mkr, ms=6.5, color=colr, ls='none', zorder=4)
    a1.text(v, y + 0.33, f'{v:+.1f}', ha='center', va='center', fontsize=9, color=colr)
lo, hi = np.floor(min(allx) / 10) * 10 - 4, np.ceil(max(allx) / 10) * 10 + 4
a1.set_xlim(lo, hi)
a1.xaxis.set_major_locator(FixedLocator([-30, -20, -10, 0, 10, 20]))
a1.set_yticks(ys)
a1.set_yticklabels([lab[t] for t in tags])
a1.grid(axis='x', color='#E0E0E0', lw=0.6, zorder=0)
a1.set_axisbelow(True)
a1.set_ylim(-0.7, len(tags) + 1.6)
a1.plot([], [], marker='o', color='#0072B2', ls='none', label='更好')
a1.plot([], [], marker='s', color='#D55E00', ls='none', label='更差')
a1.fill_between([], [], [], color='#EDEDED', label='阈值 ±3.3')
a1.plot([], [], marker='D', mfc='white', mec='black', ls='none', label='按吞吐折算')
a1.plot([], [], marker='^', mfc='white', mec='#0072B2', ls='none', label='按算力折算')
a1.legend(loc='upper center', ncols=3, fontsize=9, frameon=False, handletextpad=0.3, borderaxespad=0.1, columnspacing=0.7)
a1.set_xlabel(f'最终 BPB 之差（{U}，负=更好）')
a1.set_title('MoE 比基线好 23.6；同总参数的\n稠密好 28.0，但算力是 1.45 倍', loc='left')

# b: the three registered comparisons by domain
mcol = ['m1', 'm2', 'm3']
rows_b = ['mean'] + doms
bname = {'mean': '平均', **dname}
M = np.array([[comp[t]['delta_mean'] * 1000 for t in mcol]] + [[comp[t]['delta_domains'][k] * 1000 for t in mcol] for k in doms])
vmax = 33
im = a2.imshow(M, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        a2.text(j, i, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=9, color='white' if abs(M[i, j]) > 20 else 'black')
a2.set_xticks(range(len(mcol)))
a2.set_xticklabels(mcol)
a2.set_yticks(range(len(rows_b)))
a2.set_yticklabels([bname[k] for k in rows_b])
a2.tick_params(length=0)
for s in a2.spines.values():
    s.set_visible(False)
a2.set_xlabel('比较（同 a 栏）')
cb = fig.colorbar(im, ax=a2, orientation='horizontal', fraction=0.07, pad=0.03, aspect=25)
cb.set_label(f'最终 BPB 之差（{U}，负=更好）')
cb.set_ticks([-30, -15, 0, 15, 30])
a2.set_title('MoE 的收益五个领域都是 22–25；\n稠密多出的在维基最多，数学持平', loc='left')

# c: difference from the reference at every eval
a3.fill_between(st, -half * 1000, half * 1000, color='#D9D9D9', lw=0, zorder=0, label='参照种子范围')
a3.axhline(0, color='#9E9E9E', lw=0.8, zorder=1)
bsd = (np.array([R['curves'][BS]['evals'][str(s)][0] for s in st]) - refc) * 1000
a3.plot(st, bsd, color='#9E9E9E', lw=1.0, ls='--', zorder=2, label=name[BS])
for n in (MO, D3):
    ev = R['curves'][n]['evals']
    d = (np.array([ev[str(s)][0] for s in st]) - refc) * 1000
    a3.plot(st, d, color=col[n], marker=mk[n], ms=3.5, lw=1.2, zorder=3, label=name[n])
a3.set_xlim(0, 7800)
a3.xaxis.set_major_locator(FixedLocator([0, 2000, 4000, 6000]))
a3.set_ylim(-34, 8)
a3.grid(axis='y', color='#E0E0E0', lw=0.6, zorder=0)
a3.set_axisbelow(True)
a3.set_xlabel('训练步数')
a3.set_ylabel(f'BPB − 参照（{U}，负=更好）')
a3.set_title('同种子基线的早期领先后来消失，\nMoE 和稠密的领先一直保持', loc='left')

# d: each MoE layer's largest and smallest training-time expert share at every diagnostics pass
lays = sorted({r['layer'] for r in RT})
ps = sorted({int(r['step']) for r in RT})
a4.axhspan(1 / 16, 2 / 8, color='#F2F2F2', zorder=0)
a4.axhline(1 / 8, color='#9E9E9E', lw=0.8, ls=':', zorder=1)
for l in lays:
    rr = sorted([r for r in RT if r['layer'] == l], key=lambda r: int(r['step']))
    a4.plot([int(r['step']) for r in rr], [float(r['train_share_max']) for r in rr], color='#009E73', lw=0.8, alpha=0.7, zorder=2)
    a4.plot([int(r['step']) for r in rr], [float(r['train_share_min']) for r in rr], color='#0072B2', lw=0.8, alpha=0.7, ls='--', zorder=2)
a4.plot([], [], color='#009E73', lw=1.2, label='每层分到最多的专家')
a4.plot([], [], color='#0072B2', lw=1.2, ls='--', label='每层分到最少的专家')
a4.fill_between([], [], [], facecolor='#F2F2F2', edgecolor='#A0A0A0', lw=0.6, label='登记的健康范围')
a4.text(600, 0.142, '均匀 = 1/8', ha='left', va='bottom', fontsize=9, color='#6B6B6B')
a4.set_xlim(500, 7500)
a4.xaxis.set_major_locator(FixedLocator(ps))
a4.set_xticklabels([f'{p // 1000}k' for p in ps])
a4.set_ylim(0.05, 0.27)
a4.yaxis.set_major_locator(FixedLocator([0.0625, 0.125, 0.1875, 0.25]))
a4.set_yticklabels(['1/16', '1/8', '3/16', '1/4'])
a4.set_xlabel('训练步数（每 1000 步一次诊断）')
a4.set_ylabel('训练时专家分到的 token 份额')
a4.legend(loc='upper right', fontsize=9, frameon=False, handlelength=1.6, borderaxespad=0.2)
a4.set_title('8 层的负载一直均衡：每个专家\n分到 12.1%–13.0% 的 token', loc='left')

h3, l3_ = a3.get_legend_handles_labels()
fig.legend(h3, l3_, loc='outside lower center', ncols=4, fontsize=9, frameon=False)
for ax, l in zip((a1, a2, a3, a4), 'abcd'):
    panel_letter(ax, l)
fig.savefig(OUT)
plt.close(fig)
print(f'wrote {OUT}')
