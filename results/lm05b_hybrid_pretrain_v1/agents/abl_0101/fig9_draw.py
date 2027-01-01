#!/usr/bin/env python3
"""Draw figure 9 of REPORT.md (the 01-01 loop-depth ablation) from the package's own records, with plain matplotlib.
Reads records/abl_0101_results.json next to this script and ../abl_1231/records/abl_1231_curves_compact.json; writes
fig9_loop_ablation_0101.png into the current folder (or the path given as the first argument). Chinese labels need a
CJK font; Noto Sans CJK SC is tried first. The figure in figures/ was drawn in a Claude Science cell with the same
drawing code and the plugin's figure-style settings (font sizes 11/10/9, open frame, 400 dpi, tight bounding box).
"""
import sys
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RES = HERE / 'records' / 'abl_0101_results.json'
CUR31 = HERE.parent / 'abl_1231' / 'records' / 'abl_1231_curves_compact.json'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('fig9_loop_ablation_0101.png')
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
L2, L3, L1, L0 = 't0101_l2_mid4x2', 't0101_l3_dense12', 't0101_l1_loop4x2', 't0101_l0_dense4'
S1, S2, A8 = 't1231_a0_base_s1', 't1231_a0_base_s2', 't1231_a8_zloss'
doms = ['math', 'en_web', 'zh_web', 'code', 'wiki']
dname = {'math': '数学', 'en_web': '英文', 'zh_web': '中文', 'code': '代码', 'wiki': '维基'}
U = r'$10^{-3}$'

m = {n: rows[n]['mean_bpb'] for n in (L2, L3, L1, L0, A8)}
assert C31['eval_steps'] == R['eval_steps'] and C31['eval_cols'][0] == 'mean'
e1 = np.array(C31['runs'][S1]['evals'])[:, 0]; e2 = np.array(C31['runs'][S2]['evals'])[:, 0]
refc, half = (e1 + e2) / 2, np.abs(e1 - e2) / 2
a8c = np.array(C31['runs'][A8]['evals'])[:, 0]
col = {L2: '#0072B2', L3: '#56B4E9', L1: '#D55E00', L0: '#E69F00'}
mk = {L2: 'o', L3: 's', L1: '^', L0: 'D'}
name = {L2: 'L2 中间 4 块跑两遍', L3: 'L3 12 个独立块', L1: 'L1 4 块跑两遍', L0: 'L0 4 块跑一遍'}

# Shows: fig9_loop_ablation_0101.png: 01-01 循环消融：四栏。a 点图，横轴最终 BPB 差（10⁻³），同算力 L2−L3 +9.6、L1−参照 +22.6 更差，同参数 L2−参照 −14.9、L1−L0 −18.0 更好；b 各领域换回真加层收益的比例，数学最高；c 差随步数；d 门随步数。
# Changed: d 的标题改短，整图收窄，保存宽度回到 7.2 in 以内。
# Methods: fig9_loop_ablation_0101.png
# 1. 数据：01-01 四个 tiny 运行（L2、L3、L1、L0，种子 1234，lr 2e-3，10 亿 token，7630 步）与 12-31 两颗基线种子（参照），每 500 步在五个领域各 1,048,576 个留出 token 上评测验证 BPB。
# 2. 参照 = 两颗种子最终步的平均；阈值 = max(3×两种子之差, 0.003) = 0.0033（G1）；a 的差与分类取自 analyze_abl_0101.py 的输出（全精度）。
# 3. b 的比例 = 循环换回的 BPB 降幅 ÷ 真加同样多层的降幅：中间循环为 (L2−参照)/(L3−参照)，全部循环为 (L1−L0)/(参照−L0)，按领域分别算。
# 4. c：每次评测的 BPB 减去两颗种子的平均，灰带是两颗种子偏离平均的范围，灰虚线是同种子（1234）、几乎不改训练的 z-loss 1e-5 运行，示意种子带来的早期偏移。
# 5. d：循环门 g（512 个通道）在每个检查点的均值，浅色带是各自的最小到最大；竖线是冷却开始（第 6104 步）。
# 6. 每组只有一次运行（单种子），接近阈值的差不算定论。
fig, axs = plt.subplots(2, 2, figsize=(6.42, 6.9), layout="constrained")
a1, a2, a3, a4 = axs.ravel()

tags = ['a', 'c', 'b', 'd', 's1', 's2']
lab = {'a': 'a  L2−L3：同算力，共享 vs 独立', 'c': 'c  L1−参照：同算力，参数减半', 'b': 'b  L2−参照：同参数，多跑一遍',
       'd': 'd  L1−L0：同参数，第二遍', 's1': 'L3−参照：多 4 个独立块', 's2': 'L0−参照：少 4 个块'}
ys = np.arange(len(tags))[::-1]
a1.axvspan(-thr * 1000, thr * 1000, color="#EDEDED", zorder=0)
a1.axvline(0, color='#9E9E9E', lw=0.8, zorder=1)
for y, t in zip(ys, tags):
    c = comp[t]
    colr = '#0072B2' if c['class'] == 'lower' else ('#D55E00' if c['class'] == 'higher' else '#6B6B6B')
    mkr = 'o' if c['class'] == 'lower' else 's'
    a1.plot(c['delta_mean'] * 1000, y, marker=mkr, ms=6.5, color=colr, ls='none', zorder=3)
    v = c['delta_mean'] * 1000
    a1.text(v + (2.2 if v > 0 else -2.2), y, f'{v:+.1f}', ha='left' if v > 0 else 'right', va='center', fontsize=9, color=colr)
a1.set_yticks(ys)
a1.set_yticklabels([lab[t] for t in tags])
a1.set_xlim(-50, 58)
a1.xaxis.set_major_locator(FixedLocator([-40, -20, 0, 20, 40]))
a1.grid(axis='x', color='#E0E0E0', lw=0.6, zorder=0)
a1.set_axisbelow(True)
a1.set_ylim(-0.7, len(tags) + 0.5)
a1.plot([], [], marker='o', color='#0072B2', ls='none', label='更好')
a1.plot([], [], marker='s', color='#D55E00', ls='none', label='更差')
a1.fill_between([], [], [], color='#EDEDED', label='阈值 ±3.3')
a1.legend(loc='upper center', ncols=3, fontsize=9, frameon=False, handletextpad=0.3, borderaxespad=0.1, columnspacing=1.0)
a1.set_xlabel(f'最终 BPB 之差\n（{U}，负=更好）')
a1.set_title('同算力下循环都不如独立的块，\n同参数下第二遍都有收益', loc='left')

rows_b = ['mean'] + doms
bname = {'mean': '平均', **dname}
ref_d = R['reference']['domains']
def share_mid(k):
    if k == 'mean':
        return (m[L2] - ref) / (m[L3] - ref)
    return (rows[L2]['domains'][k] - ref_d[k]) / (rows[L3]['domains'][k] - ref_d[k])
def share_full(k):
    if k == 'mean':
        return (m[L1] - m[L0]) / (ref - m[L0])
    return (rows[L1]['domains'][k] - rows[L0]['domains'][k]) / (ref_d[k] - rows[L0]['domains'][k])
print("shares mid:", {k: round(share_mid(k), 3) for k in rows_b})
print("shares full:", {k: round(share_full(k), 3) for k in rows_b})
yb = np.arange(len(rows_b))[::-1]
for y, k in zip(yb, rows_b):
    sm, sf = share_mid(k), share_full(k)
    a2.plot([sf, sm], [y, y], color='#BDBDBD', lw=1.0, zorder=1)
    a2.plot(sm, y, marker='o', ms=6.5, color=col[L2], ls='none', zorder=3)
    a2.plot(sf, y, marker='^', ms=6.5, color=col[L1], ls='none', zorder=3)
a2.set_yticks(yb)
a2.set_yticklabels([bname[k] for k in rows_b])
a2.set_xlim(0, 1.05)
a2.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
a2.grid(axis='x', color='#E0E0E0', lw=0.6, zorder=0)
a2.set_axisbelow(True)
a2.set_ylim(-0.7, len(rows_b) + 0.5)
a2.plot([], [], marker='o', color=col[L2], ls='none', label='中间循环 L2')
a2.plot([], [], marker='^', color=col[L1], ls='none', label='全部循环 L1')
a2.legend(loc='upper center', ncols=2, fontsize=9, frameon=False, handletextpad=0.3, borderaxespad=0.1, columnspacing=1.0)
a2.set_xlabel('换回真加同样多层收益的比例\n（1 = 一样多）')
a2.set_title('第二遍换回的收益：数学最多，\n英文和代码最少（单种子）', loc='left')

st = np.array(R['eval_steps'])
a3.fill_between(st, -half * 1000, half * 1000, color='#D9D9D9', lw=0, zorder=0, label='参照种子范围')
a3.axhline(0, color='#9E9E9E', lw=0.8, zorder=1)
a3.plot(st, (a8c - refc) * 1000, color='#9E9E9E', lw=1.0, ls='--', zorder=2, label='同种子 z-loss 1e-5')
for n in (L3, L2, L1, L0):
    ev = R['curves'][n]['evals']
    d = (np.array([ev[str(s)][0] for s in st]) - refc) * 1000
    a3.plot(st, d, color=col[n], marker=mk[n], ms=3.5, lw=1.2, zorder=3, label=name[n])
a3.set_xlim(0, 7800)
a3.xaxis.set_major_locator(FixedLocator([0, 2000, 4000, 6000]))
a3.set_ylim(-30, 48)
a3.grid(axis='y', color='#E0E0E0', lw=0.6, zorder=0)
a3.set_axisbelow(True)
a3.set_xlabel('训练步数')
a3.set_ylabel(f'BPB − 参照（{U}，负=更好）')
a3.set_title(f'L3 与 L2 的距离随训练拉大，\n最后差 9.6（{U}）', loc='left')

gst = [g['step'] for g in R['gates'][L2]]
for n in (L2, L1):
    g = R['gates'][n]
    mean_ = np.array([x['summary']['mean'] for x in g]); lo = np.array([x['summary']['min'] for x in g]); hi = np.array([x['summary']['max'] for x in g])
    a4.fill_between(gst, lo, hi, color=col[n], alpha=0.15, lw=0, zorder=1)
    a4.plot(gst, mean_, color=col[n], marker=mk[n], ms=4, lw=1.4, zorder=3, label=name[n] + '：均值')
a4.axhline(0, color='#9E9E9E', lw=0.8, zorder=0)
a4.axvline(6104, color='#9E9E9E', lw=0.8, ls=':')
a4.text(6000, -0.88, '冷却开始', ha='right', va='center', fontsize=9, color='#6B6B6B')
a4.set_xlim(0, 7800)
a4.xaxis.set_major_locator(FixedLocator([0, 2000, 4000, 6000]))
a4.set_ylim(-1.0, 1.75)
a4.set_xlabel('训练步数')
a4.set_ylabel('循环门 g（512 个通道）')
a4.set_title('L2 的门到第 6000 步后趋平；\nL1 的门停在约 0.3，通道分化大', loc='left')
a4.legend(handles=[Patch(facecolor=col[L2], alpha=0.15, label='L2 各通道的最小到最大'), Patch(facecolor=col[L1], alpha=0.15, label='L1 各通道的最小到最大')],
          loc='upper left', fontsize=9, frameon=False, handlelength=1.2, borderaxespad=0.2)

h3, l3_ = a3.get_legend_handles_labels()
fig.legend(h3, l3_, loc='outside lower center', ncols=3, fontsize=9, frameon=False)
for ax, l in zip((a1, a2, a3, a4), 'abcd'):
    panel_letter(ax, l)
fig.savefig(OUT)
plt.close(fig)
print("saved", OUT)
