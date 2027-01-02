#!/usr/bin/env python3
"""Draw figure 10 of REPORT.md (the 01-02 linear-attention ablations: GDN-2, a parameter-matched wide FFN, KDA and the
same-seed base) from the package's own records, with plain matplotlib.
Reads records/abl_0102_results.json next to this script and ../abl_1231/records/abl_1231_curves_compact.json; writes
fig10_linear_attn_ablation_0102.png into the current folder (or the path given as the first argument). Chinese labels
need a CJK font; Noto Sans CJK SC is tried first. The figure in figures/ was drawn in a Claude Science cell with the same
drawing code and the plugin's figure-style settings (font sizes 11/10/9, open frame, 400 dpi, tight bounding box).
"""
import sys
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

HERE = Path(__file__).resolve().parent
RES = HERE / 'records' / 'abl_0102_results.json'
CUR31 = HERE.parent / 'abl_1231' / 'records' / 'abl_1231_curves_compact.json'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('fig10_linear_attn_ablation_0102.png')
plt.rcParams.update({'font.family': ['Noto Sans CJK SC', 'PingFang SC', 'Microsoft YaHei', 'SimHei', 'sans-serif'],
                     'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                     'legend.fontsize': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400,
                     'savefig.bbox': 'tight', 'axes.unicode_minus': False})


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight='bold', va='bottom', ha='left')


R = json.load(open(RES))
C31 = json.load(open(CUR31))
ref, thr = R['reference']['mean_bpb'], R['threshold']
rows = R['rows']
comp = {c['tag']: c for c in R['comparisons']}
G2, KD, GW, BS = 't0102_gdn2', 't0102_kda', 't0102_gdn_wide', 't0102_base'
S1, S2 = 't1231_a0_base_s1', 't1231_a0_base_s2'
doms = ['math', 'en_web', 'zh_web', 'code', 'wiki']
dname = {'math': '数学', 'en_web': '英文', 'zh_web': '中文', 'code': '代码', 'wiki': '维基'}
U = r'$10^{-3}$'
st = [int(s) for s in R['curves'][BS]['evals']]
assert st == C31['eval_steps'] and C31['eval_cols'][0] == 'mean'
e1 = np.array(C31['runs'][S1]['evals'])[:, 0]; e2 = np.array(C31['runs'][S2]['evals'])[:, 0]
refc, half = (e1 + e2) / 2, np.abs(e1 - e2) / 2
col = {G2: '#D55E00', KD: '#0072B2', GW: '#CC79A7', BS: '#6B6B6B'}
mk = {G2: 'o', KD: 's', GW: '^', BS: 'D'}
name = {G2: 'GDN-2（通道衰减 + 擦/写门）', KD: 'KDA（通道衰减）', GW: '宽 FFN（d_ff 2144）', BS: '同种子基线'}

fig, axs = plt.subplots(2, 2, figsize=(6.42, 6.9), layout="constrained")
a1, a2, a3, a4 = axs.ravel()

tags = ['a', 'b', 'c', 'd', 's1', 's5']
lab = {'a': 'a  GDN-2 − 宽 FFN', 'b': 'b  GDN-2 − KDA', 'c': 'c  KDA − 参照', 'd': 'd  宽 FFN − 参照',
       's1': 'GDN-2 − 参照', 's5': '同种子基线 − 参照'}
ys = np.arange(len(tags))[::-1]
a1.axvspan(-thr * 1000, thr * 1000, color="#EDEDED", zorder=0)
a1.axvline(0, color='#9E9E9E', lw=0.8, zorder=1)
for y, t in zip(ys, tags):
    c = comp[t]
    colr = '#0072B2' if c['class'] == 'lower' else ('#D55E00' if c['class'] == 'higher' else '#6B6B6B')
    mkr = 'o' if c['class'] == 'lower' else 's'
    v, va_ = c['delta_mean'] * 1000, c['delta_time_adjusted'] * 1000
    if abs(va_ - v) > 0.3:
        a1.plot([v, va_], [y, y], color='#C8C8C8', lw=1.0, zorder=2)
        a1.plot(va_, y, marker='D', ms=5.5, mfc='white', mec='black', mew=1.0, ls='none', zorder=3)
    a1.plot(v, y, marker=mkr, ms=6.5, color=colr, ls='none', zorder=4)
    a1.text(v - 1.0, y + 0.3, f'{v:+.1f}', ha='right', va='center', fontsize=9, color=colr)
a1.set_yticks(ys)
a1.set_yticklabels([lab[t] for t in tags])
a1.set_xlim(-14, 26)
a1.xaxis.set_major_locator(FixedLocator([-10, 0, 10, 20]))
a1.grid(axis='x', color='#E0E0E0', lw=0.6, zorder=0)
a1.set_axisbelow(True)
a1.set_ylim(-0.7, len(tags) + 1.3)
a1.plot([], [], marker='o', color='#0072B2', ls='none', label='更好')
a1.plot([], [], marker='s', color='#6B6B6B', ls='none', label='无明显差别')
a1.plot([], [], marker='D', mfc='white', mec='black', ls='none', label='按吞吐折算')
a1.fill_between([], [], [], color='#EDEDED', label='阈值 ±3.3')
a1.legend(loc='upper center', ncols=2, fontsize=9, frameon=False, handletextpad=0.3, borderaxespad=0.1, columnspacing=0.8)
a1.set_xlabel(f'最终 BPB 之差（{U}，负=更好）')
a1.set_title('三者都比参照好约 7（$10^{-3}$）；\nGDN-2 与宽 FFN、KDA 分不开', loc='left')

mcol = ['a', 'b', 'c', 'd']
rows_b = ['mean'] + doms
bname = {'mean': '平均', **dname}
M = np.array([[comp[t]['delta_mean'] * 1000 for t in mcol]] + [[comp[t]['delta_domains'][k] * 1000 for t in mcol] for k in doms])
im = a2.imshow(M, cmap='RdBu_r', vmin=-11, vmax=11, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        a2.text(j, i, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=9, color='white' if abs(M[i, j]) > 7 else 'black')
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
cb.set_ticks([-10, -5, 0, 5, 10])
a2.set_title('KDA 的收益在数学、中文、维基；\n宽 FFN 五个领域都差不多', loc='left')

a3.fill_between(st, -half * 1000, half * 1000, color='#D9D9D9', lw=0, zorder=0, label='参照种子范围')
a3.axhline(0, color='#9E9E9E', lw=0.8, zorder=1)
bsd = (np.array([R['curves'][BS]['evals'][str(s)][0] for s in st]) - refc) * 1000
a3.plot(st, bsd, color='#9E9E9E', lw=1.0, ls='--', zorder=2, label=name[BS])
for n in (G2, KD, GW):
    ev = R['curves'][n]['evals']
    d = (np.array([ev[str(s)][0] for s in st]) - refc) * 1000
    a3.plot(st, d, color=col[n], marker=mk[n], ms=3.5, lw=1.2, zorder=3, label=name[n])
a3.set_xlim(0, 7800)
a3.xaxis.set_major_locator(FixedLocator([0, 2000, 4000, 6000]))
a3.set_ylim(-30, 8)
a3.grid(axis='y', color='#E0E0E0', lw=0.6, zorder=0)
a3.set_axisbelow(True)
a3.set_xlabel('训练步数')
a3.set_ylabel(f'BPB − 参照（{U}，负=更好）')
a3.set_title('早期的领先多半是种子偏移；\n最后三者比参照低 6.5–7.3', loc='left')

order = [BS, GW, KD, G2]
tps = [rows[n]['median_tokens_per_sec'] / 1000 for n in order]
yb = np.arange(len(order))[::-1]
a4.barh(yb, tps, color=[col[n] for n in order], height=0.6, zorder=2)
for y, n, v in zip(yb, order, tps):
    a4.text(v + 3, y, f'{v:.0f}k（×{v * 1000 / rows[BS]["median_tokens_per_sec"]:.2f}）', ha='left', va='center', fontsize=9)
a4.set_yticks(yb)
a4.set_yticklabels(['基线', '宽 FFN', 'KDA', 'GDN-2'])
a4.set_xlim(0, 300)
a4.xaxis.set_major_locator(FixedLocator([0, 100, 200, 300]))
a4.grid(axis='x', color='#E0E0E0', lw=0.6, zorder=0)
a4.set_axisbelow(True)
a4.set_xlabel('训练吞吐中位数（千 token/s）')
a4.set_title('GDN-2 只有基线吞吐的 71%，\nKDA 83%（tiny 形状）', loc='left')

h3, l3_ = a3.get_legend_handles_labels()
fig.legend(h3, l3_, loc='outside lower center', ncols=3, fontsize=9, frameon=False)
for ax, l in zip((a1, a2, a3, a4), 'abcd'):
    panel_letter(ax, l)
fig.savefig(OUT)
plt.close(fig)
print("saved", OUT)
