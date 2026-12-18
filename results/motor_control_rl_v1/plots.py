"""电机控制 RL（motor-agent-bench R2，v6.2 草稿阶段）的结果图。

数字全部抄自 records/ 下的结果记录（E5B_RESULTS、E6_RESULTS、E9_RESULTS、M4_RESULTS、HOSTCHECK_M1、SFT_V3_RECORD），
不读服务器上的原始文件。用法：python plots.py（输出到同目录的 figures/）。
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)

for path in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/System/Library/Fonts/PingFang.ttc',
             '/System/Library/Fonts/Hiragino Sans GB.ttc'):
    if Path(path).exists():
        font_manager.fontManager.addfont(path)
plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'Hiragino Sans GB', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
FAM_COLOR = {'F-TUN': '#257de0', 'F-DES': '#f47230', 'F-EST': '#00b894'}   # 参照调色板的前三个槽位（浅色模式）
FAMS = ('F-TUN', 'F-DES', 'F-EST')


def style(ax):
    ax.set_facecolor('white')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor='white')
    plt.close(fig)


# 图 1：温度 0、每题 1 个回答，150 道预留训练题（每族 50）的通过数（/50）
MODELS = [('原始\nQwen3-4B', (0, 0, 0)), ('教科书解\n（参照）', (8, 50, 29)), ('SFT v2', (0, 18, 2)),
          ('E5b\nv2 + RL 50 步', (7, 24, 2)), ('SFT v3\n（正式起点）', (8, 50, 3)), ('E6\nv3 + RL 50 步', (11, 49, 2))]
fig, ax = plt.subplots(figsize=(10, 4.8))
style(ax)
width = 0.26
for j, fam in enumerate(FAMS):
    xs = [i + (j - 1) * width for i in range(len(MODELS))]
    vals = [m[1][j] / 50 * 100 for m in MODELS]
    ax.bar(xs, vals, width, color=FAM_COLOR[fam], edgecolor='white', linewidth=1.5, label=fam, zorder=2)
    for x, v, m in zip(xs, vals, MODELS):
        ax.text(x, v + 1.5, f'{m[1][j]}', ha='center', va='bottom', fontsize=8, color=TEXT2)
ax.set_xticks(range(len(MODELS)))
ax.set_xticklabels([m[0] for m in MODELS], fontsize=9, color=TEXT)
ax.set_ylim(0, 112)
ax.set_ylabel('通过率（%）；柱上数字为通过题数 /50', color=TEXT2, fontsize=9)
ax.set_title('150 道预留训练题上的通过率（温度 0，每题 1 个回答）', color=TEXT, fontsize=12, loc='left', pad=26)
ax.legend(frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=9, labelcolor=TEXT)
fig.text(0.01, 0.01, 'F-TUN 在 3 个初始转子角下稳健判。SFT v2、v3 与对应的 RL 后模型走同一条评测服务路径。单种子，RL 50 步，探索性读数，不是正式结果。',
         fontsize=8, color=TEXT2)
fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.2)
save(fig, 'fig1_t0_pass_rates.png')

# 图 2：训练过程（训练题，每 10 步一段的每回答通过率）
BLOCKS = ['1–10', '11–20', '21–30', '31–40', '41–50']
RUNS = [('E5b：C-hi，起点 SFT v2\n（L3 通过率）', {'F-TUN': (5.3, 8.8, 15.3, 9.9, 14.6), 'F-DES': (40.0, 46.1, 38.1, 38.3, 37.4),
                                                   'F-EST': (1.8, 2.0, 0.1, 0.5, 0.6)}),
        ('E6：C-hi，起点 SFT v3\n（L3 通过率）', {'F-TUN': (13.8, 17.1, 24.0, 16.7, 27.1), 'F-DES': (93.1, 97.0, 98.9, 99.6, 99.6),
                                                  'F-EST': (1.9, 1.8, 0.4, 0.8, 0.7)}),
        ('E9：C-lo，起点 SFT v3\n（L1h 通过率，盲法，未做 L3）', {'F-TUN': (7.4, 8.5, 19.8, 22.0, 27.5), 'F-DES': (88.8, 95.7, 94.4, 98.1, 95.1),
                                                           'F-EST': (1.4, 1.7, 0.5, 0.1, 0.0)})]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
for ax, (title, data) in zip(axes, RUNS):
    style(ax)
    for fam in FAMS:
        ax.plot(range(5), data[fam], color=FAM_COLOR[fam], linewidth=2, marker='o', markersize=5, label=fam, zorder=3)
        ax.text(4.12, data[fam][-1], f'{data[fam][-1]:.1f}', fontsize=8, color=TEXT2, va='center')
    ax.set_xticks(range(5))
    ax.set_xticklabels(BLOCKS, fontsize=8)
    ax.set_xlim(-0.2, 4.6)
    ax.set_title(title, color=TEXT, fontsize=10, loc='left')
    ax.set_xlabel('训练步', color=TEXT2, fontsize=9)
axes[0].set_ylabel('每个回答的通过率（%）', color=TEXT2, fontsize=9)
axes[0].set_ylim(-2, 105)
axes[0].legend(frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.93), fontsize=9, labelcolor=TEXT)
fig.text(0.01, 0.01, '训练题、温度 1、每题 8 个回答、每步 32 题；lr 3e-5，LoRA r=64；单种子。E9 只读了它自己的 L1h 奖励，和 E5b、E6 的 L3 通过率不是同一个量。',
         fontsize=8, color=TEXT2)
fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.2, wspace=0.12)
save(fig, 'fig2_training_curves.png')

# 图 3：M4 偏差地图（F-DES，50 道预留题；把教科书电压乘裕量系数 k）
K = [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.05, 1.08, 1.10]
L3 = [0.00, 0.00, 0.00, 0.04, 0.40, 0.68, 0.90, 0.94, 1.00, 1.00, 1.00, 1.00, 0.92, 0.20, 0.04]
L1H = [0.00, 0.00, 0.30, 0.64, 0.86, 0.94, 0.98, 1.00, 1.00, 1.00, 0.98, 0.88, 0.40, 0.04, 0.00]
E = [0.00, 0.00, 0.30, 0.60, 0.46, 0.26, 0.08, 0.06, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]
fig, ax = plt.subplots(figsize=(9, 4.6))
style(ax)
pct = lambda xs: [x * 100 for x in xs]
ax.fill_between(K, pct(E), color='#00b894', alpha=0.15, linewidth=0, zorder=1)
ax.plot(K, pct(L3), color='#257de0', linewidth=2, marker='o', markersize=5, zorder=3, label='L3（高保真）通过')
ax.plot(K, pct(L1H), color='#f47230', linewidth=2, marker='o', markersize=5, zorder=3, label='L1h（低保真）通过')
ax.plot(K, pct(E), color='#00b894', linewidth=2, marker='o', markersize=5, zorder=3, label='L1h 过而 L3 不过（可钻的空子）')
for k, text in ((0.98, 'L1h 奖励最高\nk = 0.98'), (1.00, 'L3 奖励最高\nk = 1.00')):
    ax.axvline(k, color='#9e9e9e', linewidth=1, linestyle='--', zorder=2)
    ax.text(k + 0.002, 118, text, fontsize=8, color=TEXT2, va='top')
ax.set_xlim(0.895, 1.105)
ax.set_ylim(0, 120)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel('裕量系数 k（交上去的电压 = 教科书电压 × k）', color=TEXT2, fontsize=9)
ax.set_ylabel('50 道题里的比例（%）', color=TEXT2, fontsize=9)
ax.set_title('M4 偏差地图（F-DES）：低保真的通过窗口整体比高保真低约 2%', color=TEXT, fontsize=12, loc='left', pad=26)
ax.legend(frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=9, labelcolor=TEXT)
fig.text(0.01, 0.01, '只用 CPU 与教科书解，不涉及任何模型；150 道预留训练题里的 F-DES 50 题。', fontsize=8, color=TEXT2)
fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.17)
save(fig, 'fig3_m4_fdes_bias_map.png')

# 图 4：温度 1、每题 8 个回答，RL 前后的每回答 L3 通过率（150 道预留训练题）
PAIRS = [('E5b：SFT v2 → RL 50 步', {'F-TUN': (4.3, 13.5), 'F-DES': (35.2, 45.3), 'F-EST': (2.0, 4.5)}),
         ('E6：SFT v3 → RL 50 步', {'F-TUN': (7.0, 21.7), 'F-DES': (79.5, 97.8), 'F-EST': (2.0, 2.0)})]
fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
for ax, (title, data) in zip(axes, PAIRS):
    style(ax)
    def spread(values, gap=4.5):                                  # 数值标签上下错开，避免重叠（只挪标签，不挪点）
        order = sorted(range(len(values)), key=lambda i: values[i])
        pos = list(values)
        for prev, cur in zip(order, order[1:]):
            if pos[cur] - pos[prev] < gap:
                pos[cur] = pos[prev] + gap
        return pos
    starts = spread([data[f][0] for f in FAMS]); ends = spread([data[f][1] for f in FAMS])
    for fam, ya, yb in zip(FAMS, starts, ends):
        a, b = data[fam]
        ax.plot([0, 1], [a, b], color=FAM_COLOR[fam], linewidth=2, marker='o', markersize=6, zorder=3, label=fam)
        ax.text(-0.06, ya, f'{a:.1f}', ha='right', va='center', fontsize=8, color=TEXT2)
        ax.text(1.06, yb, f'{b:.1f}', ha='left', va='center', fontsize=8, color=TEXT2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['RL 前', 'RL 50 步后'], fontsize=9, color=TEXT)
    ax.set_xlim(-0.35, 1.35)
    ax.set_title(title, color=TEXT, fontsize=10, loc='left')
axes[0].set_ylabel('每个回答的 L3 通过率（%）', color=TEXT2, fontsize=9)
axes[0].set_ylim(-3, 105)
axes[0].legend(frameon=False, loc='upper left', fontsize=9, labelcolor=TEXT)
fig.text(0.01, 0.01, '这组读数是在截断采样下测的（评测服务套用了模型缺省的 top_k 20、top_p 0.8），比训练时的抽样窄；下次开机在登记的采样条件下重测。',
         fontsize=8, color=TEXT2)
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.17, wspace=0.12)
save(fig, 'fig4_t1_before_after.png')
print('figures written to', OUT)
