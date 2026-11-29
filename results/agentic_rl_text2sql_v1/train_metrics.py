#!/usr/bin/env python3
"""Side-by-side training metrics for arms A / B / C (decision agent, 2026-11-27).

Reads data/steps_<G>.csv (one row per training step, same files as plots.py) and writes
  figs/train_cmp1_outcome_behaviour.png   2x3 small multiples: what the policy does on the training batches
  figs/train_cmp2_optim_cost.png          2x3 small multiples: optimisation signal and cost per step
  figs/train_cmp3_tool_calls.png          2x3 small multiples: tool-call behaviour (execute_sql / submit_sql)
  tables/train_metrics_phases.csv         phase means per arm (the table view of the two figures)

Conventions follow plots.py (D14): x = completed updates k = step - 1; faint line = per-step value,
bold line = centred 9-step moving average; one y-axis per panel.
"""
from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COLOR, FIGS, LABEL, LS, num, read_csv, series, smooth, setup_mpl

plt, HAS_ZH = setup_mpl()
HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, "tables")
GROUPS = ["A", "B", "C"]
W = 1600 / 150
INK, MUTED = "#191919", "#555555"

PANELS1 = [
    ("acc", "采样答对率", "训练批答对率（T=1 采样）", None, None),
    ("submitted", "提交率", "提交了答案的轨迹占比", None, None),
    ("tr_acc_given_sub", "提交后答对率", "已提交轨迹里答对的占比", None, None),
    ("n_turns", "平均轮数", "每条轨迹的轮数（上限 6）", (1.8, 6.2), None),
    ("tr_exec_mean", "平均执行次数", "每条轨迹 execute_sql 次数", (0.8, 5.2), None),
    ("truncated", "截断比例", "因长度被截断的轨迹占比", None, "pct"),
]
PANELS2 = [
    ("score", "各组自己的奖励", "奖励（三组口径不同，只看各自走势）", None, None),
    ("entropy", "策略熵", "生成 token 的平均熵", None, None),
    ("grad_norm", "梯度范数", "梯度范数（对数轴）", None, "log"),
    ("train_tokens", "每步训练 token", "每步送入训练的 token 数", None, "M"),
    ("step_time", "每步用时", "每步墙钟（秒；粗线为滑动中位数）", None, None),
    ("tr_ntok_mean", "每条轨迹 token", "每条轨迹的 token 数", None, None),
]
PANELS3 = [
    ("tr_text_final", "以纯文本收尾（没调用工具）", "最后一轮是纯文本的轨迹占比", None, "pct"),
    ("tr_direct_submit", "不试跑直接提交", "只调用 submit_sql 的轨迹占比", None, "pct"),
    ("exec_ok_rate", "SQL 执行成功率", "execute_sql 调用里执行成功的占比", (0.95, 1.002), "pct"),
    ("n_tool_errors", "每条轨迹的工具报错次数", "执行失败或格式错误的调用数", None, None),
    ("tr_invalid_rate", "含格式错误调用的轨迹", "出现过无法解析的工具调用的轨迹占比", None, "pct"),
    ("tr_const_rate", "常量提交", "提交的 SQL 不含 FROM 的轨迹占比", None, "pct"),
]

ROBUST = {"step_time"}  # every 10th step includes an evaluation pass; a median keeps those spikes out of the trend


def rolling_median(ys, w=9):
    h, out = w // 2, []
    for i in range(len(ys)):
        seg = sorted(ys[max(0, i - h): i + h + 1])
        out.append(seg[len(seg) // 2])
    return out


def rows_of(G):
    return read_csv(f"steps_{G}.csv") or []


def kseries(rows, col):
    xs, ys = series(rows, "step", col)
    return [x - 1 for x in xs], ys


def draw(name, panels, title, note):
    fig, axs = plt.subplots(2, 3, figsize=(W, W * 0.56))
    handles = {}
    for ax, (col, ptitle, ylab, ylim, mode) in zip(axs.ravel(), panels):
        for G in GROUPS:
            xs, ys = kseries(rows_of(G), col)
            if not xs:
                continue
            if mode == "log":
                pts = [(x, y) for x, y in zip(xs, ys) if y > 0]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ax.plot(xs, ys, "-", color=COLOR[G], lw=0.7, alpha=0.25)
            sm = rolling_median(ys, 9) if col in ROBUST else smooth(ys, 9)
            (h,) = ax.plot(xs, sm, LS[G], color=COLOR[G], lw=2, label=LABEL[G])
            handles[G] = h
        ax.set_title(ptitle, fontsize=9.5, fontweight="bold", color=INK, loc="left")
        ax.set_ylabel(ylab, fontsize=8, color=MUTED)
        ax.tick_params(labelsize=8, colors=MUTED)
        if ylim:
            ax.set_ylim(*ylim)
        if mode == "log":
            ax.set_yscale("log")
        if mode in ("pct", "M"):
            from matplotlib.ticker import FuncFormatter
            ax.yaxis.set_major_formatter(FuncFormatter(
                (lambda v, _: f"{v * 100:.1f}%") if mode == "pct" else (lambda v, _: f"{v / 1e6:.1f}M")))
        ax.set_xlim(-3, 152)
    for ax in axs[1]:
        ax.set_xlabel("已完成的更新次数 k", fontsize=8, color=MUTED)
    fig.suptitle(title, fontsize=11, fontweight="bold", color=INK, y=0.995)
    fig.legend([handles[G] for G in GROUPS], [LABEL[G] for G in GROUPS], loc="upper center", ncol=3,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.955))
    fig.text(0.01, 0.005, note, fontsize=7, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    p = os.path.join(FIGS, name)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print("written", p)


PHASES = [("第 1 步（训练前）", 1, 1), ("第 2–10 步", 2, 10), ("第 11–50 步", 11, 50), ("第 51–100 步", 51, 100),
          ("第 101–150 步", 101, 150)]
TABLE_COLS = ["acc", "submitted", "tr_acc_given_sub", "n_turns", "tr_exec_mean", "truncated", "score", "entropy",
              "grad_norm", "train_tokens", "step_time", "tr_ntok_mean", "loss",
              "tr_text_final", "tr_direct_submit", "exec_ok_rate", "n_tool_errors", "tr_invalid_rate", "tr_const_rate",
              "tr_exec_sub_mean"]


def phase_table():
    os.makedirs(TABLES, exist_ok=True)
    out = os.path.join(TABLES, "train_metrics_phases.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "phase"] + GROUPS)
        for col in TABLE_COLS:
            for pname, lo, hi in PHASES:
                vals = []
                for G in GROUPS:
                    v = [num(r.get(col)) for r in rows_of(G) if lo <= int(float(r["step"])) <= hi]
                    v = [x for x in v if x is not None]
                    vals.append(f"{sum(v) / len(v):.6g}" if v else "")
                w.writerow([col, pname] + vals)
    print("written", out)


if __name__ == "__main__":
    note = "细线 = 每步数值，粗线 = 居中 9 步滑动平均；横轴 k = 该批采样时已完成的更新次数。每步用时里每 10 步一次的尖峰是训练中评测。数据：data/steps_{A,B,C}.csv（每步 256 条轨迹）。"
    draw("train_cmp1_outcome_behaviour.png", PANELS1, "训练指标对比（一）：答题效果与行为", note)
    draw("train_cmp2_optim_cost.png", PANELS2, "训练指标对比（二）：优化信号与成本", note)
    draw("train_cmp3_tool_calls.png", PANELS3, "训练指标对比（三）：工具调用", note.replace("每步用时里每 10 步一次的尖峰是训练中评测。", ""))
    phase_table()
