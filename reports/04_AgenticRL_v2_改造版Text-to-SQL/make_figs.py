#!/usr/bin/env python3
"""Figures for the Agentic RL v2 report. Numbers: train_curves_compact.csv, train_eval.csv (same folder) and
the post-hoc summary (posteval_summary.md on the machine, values copied below)."""
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP"], "font.size": 10, "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": "#191919",
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "text.color": "#191919",
})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
RUNS = [("c1", "带成本·种子 1", BLUE, "-"), ("c2", "带成本·种子 2", BLUE, (0, (4, 2))),
        ("n1", "不带成本·种子 1", ORANGE, "-"), ("n2", "不带成本·种子 2", ORANGE, (0, (4, 2)))]


def smooth(v, w=5):
    out = []
    for i in range(len(v)):
        a = v[max(0, i - w + 1): i + 1]
        out.append(sum(a) / len(a))
    return out


# ---------------------------------------------------------------- fig 1: training curves
cur = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(os.path.join(HERE, "train_curves_compact.csv"))):
    c = cur[r["run"]]
    c["step"].append(int(r["step"]) + 1)
    c["acc"].append(int(r["acc_permille"]) / 10)
    c["calls"].append(float(r["n_calls"]))
    c["tok"].append(int(r["gen_tokens"]))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, key, title, yl in zip(axes, ["acc", "calls", "tok"],
                              ["训练采样的准确率（%）", "每局工具调用次数", "每局生成的 token 数"],
                              [(0, 100), (6, 16), (0, 2400)]):
    for k, name, col, ls in RUNS:
        ax.plot(cur[k]["step"], smooth(cur[k][key]), color=col, linestyle=ls, linewidth=2, label=name)
    ax.set_title(title, loc="left")
    ax.set_xlabel("训练步")
    ax.set_ylim(*yl)
    ax.set_xlim(1, 50)
axes[0].legend(loc="lower right", fontsize=9)
fig.suptitle("图 1  训练过程（每步 64 局采样，5 步滑动平均）：两臂准确率相近，不带成本的一臂调用更多",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(OUT, "fig1_training_curves.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig 2: in-training validation
ev = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(os.path.join(HERE, "train_eval.csv"))):
    e = ev[r["run"]]
    e["step"].append(int(r["step"]))
    e["val_sess"].append(float(r["val_sess"]) * 100)
    e["val300"].append(float(r["val300"]) * 100)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
names = {"cost_s1": RUNS[0], "cost_s2": RUNS[1], "nocost_s1": RUNS[2], "nocost_s2": RUNS[3]}
for ax, key, title in zip(axes, ["val_sess", "val300"], ["3 题一组（100 个会话）", "单题（300 题）"]):
    for k, (_, name, col, ls) in names.items():
        ax.plot(ev[k]["step"], ev[k][key], color=col, linestyle=ls, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1, label=name)
    ax.set_title(title, loc="left")
    ax.set_xlabel("训练步")
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_ylim(0, 100)
axes[0].set_ylabel("准确率（%）")
axes[1].legend(loc="lower right", fontsize=9)
fig.suptitle("图 2  训练中的验证集评测（贪心解码）：前 10 步从约 21% / 38% 升到约 70%，之后缓慢上升",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(OUT, "fig2_in_training_eval.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig 3: accuracy vs calls (post-hoc)
POST = {  # set -> run -> (acc, calls)
    "验证集 · 3 题一组（339 个会话）": {"c1": (77.9, 7.56), "c2": (79.0, 9.50), "n1": (76.6, 12.75), "n2": (79.5, 11.61)},
    "测试集 · 3 题一组（702 个会话）": {"c1": (79.0, 7.78), "c2": (79.8, 9.48), "n1": (82.2, 11.89), "n2": (80.0, 11.87)},
    "验证集 · 单题（1034 题）": {"c1": (77.2, 3.59), "c2": (79.2, 4.20), "n1": (81.0, 5.66), "n2": (80.4, 5.15)},
    "测试集 · 单题（2147 题）": {"c1": (76.5, 3.66), "c2": (79.3, 4.19), "n1": (81.2, 5.64), "n2": (80.4, 5.14)},
}
LSTAR = {"验证集 · 3 题一组（339 个会话）": 6.90, "验证集 · 单题（1034 题）": 3.55}
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
for ax, (title, d) in zip(axes, POST.items()):
    for k, name, col, ls in RUNS:
        acc, calls = d[k]
        ax.scatter([calls], [acc], s=90, color=col, marker="o" if k.endswith("1") else "s",
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(name.replace("·", "\n"), (calls, acc), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color="#191919")
    if title in LSTAR:
        ax.axvline(LSTAR[title], color="#9c9c9c", linewidth=1, linestyle=(0, (2, 2)))
        ax.annotate("最少必需调用", (LSTAR[title], 74.3), textcoords="offset points", xytext=(4, 0),
                    fontsize=8, color=GRAY)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.set_xlabel("每局工具调用次数")
    ax.set_ylim(74, 85)
    lo = 3 if "单题" in title else 6
    ax.set_xlim(lo, lo + 8 if "单题" not in title else lo + 3.5)
axes[0].set_ylabel("准确率（%）")
fig.suptitle("图 3  训练后评测：带成本的两组（蓝）调用更少；准确率在单题和测试集上略低",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "fig3_accuracy_vs_calls.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig 4: paired differences with intervals
DACC = [  # label, pooled (d, lo, hi), s1, s2
    ("验证集 · 3 题一组", (0.3, -1.7, 2.7), (1.3, -2.1, 6.0), (-0.6, -2.8, 1.4)),
    ("测试集 · 3 题一组", (-1.7, -3.3, -0.2), (-3.2, -5.3, -1.3), (-0.2, -2.0, 1.6)),
    ("验证集 · 单题", (-2.5, -4.9, -0.1), (-3.9, -7.5, -0.2), (-1.2, -3.6, 1.6)),
    ("测试集 · 单题", (-2.9, -4.0, -1.8), (-4.7, -6.5, -2.6), (-1.1, -2.5, 0.2)),
]
DCALL = [
    ("验证集 · 3 题一组", (-3.65, -4.34, -3.01), (-5.19, -6.31, -4.22), (-2.11, -2.80, -1.43)),
    ("测试集 · 3 题一组", (-3.25, -3.54, -2.95), (-4.11, -4.32, -3.89), (-2.38, -2.89, -1.86)),
    ("验证集 · 单题", (-1.51, -1.74, -1.30), (-2.07, -2.43, -1.81), (-0.94, -1.16, -0.72)),
    ("测试集 · 单题", (-1.46, -1.58, -1.35), (-1.98, -2.10, -1.87), (-0.95, -1.17, -0.76)),
]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, data, title, unit in zip(axes, [DACC, DCALL], ["准确率之差（百分点）", "每局调用次数之差"], ["pp", "次"]):
    ys, labs = [], []
    y = 0
    for lab, pooled, s1, s2 in data:
        for j, (d, tag, col, ms) in enumerate([(pooled, "两种子平均", "#191919", 8), (s1, "种子 1", GRAY, 6), (s2, "种子 2", GRAY, 6)]):
            yy = y - j * 0.28
            ax.plot([d[1], d[2]], [yy, yy], color=col, linewidth=2 if j == 0 else 1.4, solid_capstyle="round")
            ax.plot([d[0]], [yy], marker="o" if j < 2 else "s", color=col, markersize=ms,
                    markeredgecolor="white", markeredgewidth=1)
            if j == 0:
                ax.annotate(f"{d[0]:+.1f}" if unit == "pp" else f"{d[0]:+.2f}", (d[2], yy), textcoords="offset points",
                            xytext=(6, -3), fontsize=9, color="#191919")
        ys.append(y - 0.28)
        labs.append(lab)
        y -= 1.2
    ax.axvline(0, color="#9c9c9c", linewidth=1)
    if unit == "pp":
        ax.axvline(-3, color="#9c9c9c", linewidth=1, linestyle=(0, (2, 2)))
        ax.annotate("事先选定的 −3 pp 界", (-3, 0.45), fontsize=8, color=GRAY, ha="center")
        ax.set_xlim(-8.5, 7)
    else:
        ax.set_xlim(-7, 1)
    ax.set_yticks(ys)
    ax.set_yticklabels(labs)
    ax.set_ylim(y + 0.5, 0.8)
    ax.set_title(title + "：带成本 − 不带成本", loc="left")
    ax.grid(axis="y", visible=False)
axes[0].plot([], [], marker="o", color="#191919", linewidth=2, label="两种子平均（主比较）")
axes[0].plot([], [], marker="o", color=GRAY, linewidth=1.4, label="种子 1")
axes[0].plot([], [], marker="s", color=GRAY, linewidth=1.4, label="种子 2")
axes[0].legend(loc="lower right", fontsize=8.5)
fig.suptitle("图 4  同会话配对差与 95% 区间（按数据库自举 2000 次）：调用减少在所有集合、两个种子上都成立；准确率的代价主要来自种子 1",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "fig4_paired_differences.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig 5: tool mix (dev_sess3)
TOOLS = ["list_tables", "describe_table", "sample_rows", "search_values", "execute_sql", "submit_sql"]
TCOL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MIX = [
    ("训练前", [0.847, 2.808, 0.139, 1.761, 1.024, 0.832]),
    ("带成本·种子 1", [1.000, 3.442, 0.038, 0.000, 0.074, 2.997]),
    ("带成本·种子 2", [1.000, 3.363, 1.814, 0.289, 0.047, 2.982]),
    ("不带成本·种子 1", [1.000, 3.528, 0.289, 0.310, 4.596, 2.968]),
    ("不带成本·种子 2", [1.000, 4.330, 2.947, 0.080, 0.056, 2.985]),
]
NCALLS = [7.91, 7.56, 9.50, 12.75, 11.61]  # all calls incl. invalid ones (bars show valid calls per tool)
fig, ax = plt.subplots(figsize=(10.5, 3.6))
for i, (name, vals) in enumerate(MIX):
    left = 0
    for v, col, tool in zip(vals, TCOL, TOOLS):
        if v > 0:
            ax.barh(i, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=2,
                    label=tool if i == 0 else None)
            if v >= 0.8:
                ax.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5, color="#191919")
        left += v
    ax.text(left + 0.15, i, f"合计 {NCALLS[i]:.1f}", va="center", fontsize=9, color="#191919")
ax.axvline(6.90, color="#9c9c9c", linewidth=1, linestyle=(0, (2, 2)))
ax.text(13.0, 4.42, "虚线：最少必需 6.9 次", fontsize=8, color=GRAY, ha="center")
ax.set_yticks(range(len(MIX)))
ax.set_yticklabels([m[0] for m in MIX])
ax.invert_yaxis()
ax.set_xlim(0, 15)
ax.set_xlabel("每局调用次数（验证集，3 题一组）")
ax.grid(axis="y", visible=False)
ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5, handlelength=1.2, columnspacing=1.2)
ax.set_title("图 5  各模型怎么花调用：多出来的调用，种子 1 花在试执行 SQL 上，种子 2 花在抽样看行上", loc="left", fontsize=11)
fig.savefig(os.path.join(OUT, "fig5_tool_mix.png"))
plt.close(fig)

# ---------------------------------------------------------------- fig 6: tool removal
ABL = {  # tool -> base (d, lo, hi), cost_s2 (d, lo, hi); dev_sess3 then dev
    "验证集 · 3 题一组": [("list_tables", (14.3, 8.6, 22.7), (13.7, 6.8, 22.7)),
                    ("describe_table", (9.9, 3.8, 17.9), (1.8, -1.2, 4.7)),
                    ("sample_rows", (5.3, 0.1, 11.4), (0.1, -1.6, 1.6)),
                    ("search_values", (12.4, 7.9, 18.8), (0.5, -0.7, 1.8)),
                    ("execute_sql", (-0.9, -6.2, 5.5), (1.2, -0.7, 2.8))],
    "验证集 · 单题": [("list_tables", (20.7, 15.1, 28.9), (15.6, 6.8, 27.8)),
                 ("describe_table", (15.8, 11.4, 20.7), (0.8, -1.5, 2.8)),
                 ("sample_rows", (7.9, 4.2, 12.8), (0.3, -1.2, 1.7)),
                 ("search_values", (12.6, 8.6, 17.4), (-1.3, -2.6, 0.3)),
                 ("execute_sql", (1.5, -5.8, 10.0), (-0.5, -2.1, 1.1))],
}
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True)
for ax, (title, rows) in zip(axes, ABL.items()):
    for i, (tool, b, c) in enumerate(rows):
        for d, col, off, mk in [(b, GRAY, -0.16, "o"), (c, BLUE, 0.16, "s")]:
            ax.plot([d[1], d[2]], [i + off, i + off], color=col, linewidth=2, solid_capstyle="round")
            ax.plot([d[0]], [i + off], marker=mk, color=col, markersize=7, markeredgecolor="white", markeredgewidth=1)
    ax.axvline(0, color="#9c9c9c", linewidth=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-8, 30)
    ax.set_title(title, loc="left")
    ax.set_xlabel("去掉该工具后准确率下降（百分点，95% 区间）")
    ax.grid(axis="y", visible=False)
axes[0].invert_yaxis()
axes[1].plot([], [], marker="o", color=GRAY, linewidth=2, label="训练前")
axes[1].plot([], [], marker="s", color=BLUE, linewidth=2, label="训练后（带成本·种子 2）")
axes[1].legend(loc="lower right", fontsize=9)
fig.suptitle("图 6  逐个去掉工具：训练前的模型少了哪个探查工具都掉分，训练后只离不开“列出表名”",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "fig6_tool_removal.png"))
plt.close(fig)
print(sorted(os.listdir(OUT)))
