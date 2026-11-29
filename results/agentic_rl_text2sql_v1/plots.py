#!/usr/bin/env python3
"""arl_analysis: all figures (PNG, dpi 150, width <= 1600 px) from data/ -> figs/.
Draws whatever is present: groups with steps_<G>.csv; figs 7-9 only if final_*.csv exist.
Prints one line per figure (written / skipped + reason)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (COLOR, FIGS, LABEL, LS, MARK, SHORT, num, read_csv, groups_present, series, smooth, selection,
                    setup_mpl)

plt, HAS_ZH = setup_mpl()
os.makedirs(FIGS, exist_ok=True)
GP = groups_present()
LOG = []
W = 1600 / 150  # inches at max width


def save(fig, name, note=""):
    p = os.path.join(FIGS, name)
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    from PIL import Image
    w, h = Image.open(p).size
    if w > 1600:  # hard cap
        im = Image.open(p)
        im.resize((1600, int(h * 1600 / w)), Image.LANCZOS).save(p)
        w, h = 1600, int(h * 1600 / w)
    LOG.append(f"written {name} ({w}x{h}) {note}")


def skip(name, why):
    LOG.append(f"skipped {name}: {why}")


def rolling_median(ys, w=9):
    h, out = w // 2, []
    for i in range(len(ys)):
        seg = sorted(ys[max(0, i - h): i + h + 1])
        out.append(seg[len(seg) // 2])
    return out


def kseries(rows, col):
    """Training-batch metrics at k = step - 1: the batch of step s is sampled by the policy after s-1 updates (D14-2)."""
    xs, ys = series(rows, "step", col)
    return [x - 1 for x in xs], ys


def steps(G):
    return read_csv(f"steps_{G}.csv") or []


def evals(G):
    return read_csv(f"eval_{G}.csv") or []


def baseline_val(key):
    """Baseline accuracy: post-hoc base model (strict, rescored) if available, else training-time eval 0 of any group."""
    fa = read_csv("final_acc.csv")
    if fa:
        for r in fa:
            if r["model"] == "base" and r["set"] == key and r["subset"] == "all" and r["metric"] == "correct":
                return num(r["acc"]), "事后评测（在线判分，同训练口径）" if HAS_ZH else "post-hoc (online judge)"
    for G in GP:
        for r in evals(G):
            if r["eval_id"] == "0" and num(r.get(key)) is not None:
                return num(r[key]), (f"训练前评测（{G} 组 k=0）" if HAS_ZH else f"pre-training eval ({G} step 0)")
    return None, ""


# ---------------------------------------------------------------- fig 1/2: greedy eval curves
def fig_eval(key, name, title, zoom_from=None):
    if not GP:
        return skip(name, "no group data")
    fig, ax = plt.subplots(figsize=(W * 0.62, W * 0.36))
    b, bsrc = baseline_val(key)
    lo = 1.0
    for G in GP:
        ev = evals(G)
        xs, ys = series(ev, "updates", key)
        if zoom_from is not None:
            pts = [(x, y) for x, y in zip(xs, ys) if x >= zoom_from]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if not xs:
            continue
        lo = min(lo, min(ys))
        ax.plot(xs, ys, LS[G], color=COLOR[G], marker=MARK[G], ms=4.5, label=LABEL[G])
        # saved checkpoints (hollow) and the selected one (filled, ringed)
        sel = selection(G)
        for x, y, r in zip(*series(ev, "updates", key), [r for r in ev if num(r.get(key)) is not None]):
            if zoom_from is not None and x < zoom_from:
                continue
            if r.get("ckpt_iter"):
                it = int(r["eval_id"])
                if sel.get("selected_iter") == it:
                    ax.plot([x], [y], marker="*", ms=13, color=COLOR[G], mec="white", mew=1.2, zorder=5)
                    tag = "所选" if HAS_ZH else "sel."
                    if not sel.get("complete", True):
                        tag += "(暂定)" if HAS_ZH else "(prov.)"
                    ax.annotate(f"{SHORT[G]} {tag}", (x, y), textcoords="offset points", xytext=(0, 7 + 9 * "ABC".index(G)), ha="center",
                                fontsize=7, color="#444444")
    if b is not None and zoom_from is None:
        ax.axhline(b, color=COLOR["base"], lw=1.1, ls=":")
        ax.annotate(f"{LABEL['base']} {b:.3f}（{bsrc}）" if HAS_ZH else f"baseline {b:.3f} ({bsrc})", (0.01, b),
                    xycoords=("axes fraction", "data"), textcoords="offset points", xytext=(4, 4), fontsize=7, color="#555555")
    ax.set_xlabel("已完成的更新次数 k" if HAS_ZH else "completed updates k")
    ax.set_ylabel("贪心执行准确率" if HAS_ZH else "greedy execution accuracy")
    ax.set_title(title)
    for it in (30, 60, 90, 120, 150):
        ax.axvline(it, color="#eeeeee", lw=0.8, zorder=0)
    if zoom_from is not None:
        ax.set_ylim(max(0, lo - 0.02), None)
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ + 0.05)
    ax.legend(loc="center right")
    fig.text(0.01, -0.02, ("口径：曲线与基线线均为训练中评测同一口径（贪心、在线判分、宽松 canonical）；与图 7/主表的“严格判法 + 串行重判”不同。"
                           "★ = 按冻结规则所选检查点。") if HAS_ZH else "Curves and baseline: online canonical judge (training-time eval); fig 7 uses strict + serial re-judge.",
             fontsize=7, color="#555555", ha="left", va="top")
    save(fig, name, f"groups={GP}")


# ---------------------------------------------------------------- generic per-step small multiples
def fig_steps(name, panels, title, xmin=None, w=9, robust=()):
    """panels: [(column, ylabel, ylim or None)] -> 1 x len(panels) subplots, each groups overlaid."""
    if not GP:
        return skip(name, "no group data")
    fig, axs = plt.subplots(1, len(panels), figsize=(W * (0.34 * len(panels) + 0.02), W * 0.3), squeeze=False)
    any_data = False
    for ax, (col, ylab, ylim) in zip(axs[0], panels):
        for G in GP:
            xs, ys = kseries(steps(G), col)
            if xmin is not None:
                pts = [(x, y) for x, y in zip(xs, ys) if x >= xmin]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            if not xs:
                continue
            any_data = True
            ax.plot(xs, ys, "-", color=COLOR[G], lw=0.7, alpha=0.28)
            sm = rolling_median(ys, w) if col in robust else smooth(ys, w)
            ax.plot(xs, sm, LS[G], color=COLOR[G], label=LABEL[G])
        ax.set_ylabel(ylab)
        ax.set_xlabel("已完成的更新次数 k" if HAS_ZH else "completed updates k")
        if ylim:
            ax.set_ylim(*ylim)
        if col in ("train_tokens",):
            from matplotlib.ticker import FuncFormatter
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
    if not any_data:
        plt.close(fig)
        return skip(name, "columns absent")
    axs[0][0].legend(loc="best")
    fig.suptitle(title, fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, name, f"groups={GP} smoothing=centered MA{w}")


def fig_turn_stack(name):
    if not GP:
        return skip(name, "no group data")
    fig, axs = plt.subplots(1, len(GP), figsize=(W * 0.33 * len(GP), W * 0.28), squeeze=False, sharey=True)
    greys = ["#d9e6f5", "#a9c8ec", "#6fa3de", "#3b7fcc", "#1f5fa8", "#123d70"]  # sequential, one hue
    for ax, G in zip(axs[0], GP):
        rows = steps(G)
        xs = [num(r["step"]) - 1 for r in rows]
        ys = [[num(r.get(f"turns_frac_{k}")) or 0.0 for r in rows] for k in range(1, 7)]
        ax.stackplot(xs, ys, colors=greys, labels=[f"{k} 轮" if HAS_ZH else f"{k} turns" for k in range(1, 7)],
                     edgecolor="white", linewidth=0.3)
        ax.set_title(LABEL[G], color="#191919")
        ax.set_xlabel("已完成的更新次数 k" if HAS_ZH else "completed updates k")
        ax.set_ylim(0, 1)
        ax.grid(False)
    axs[0][0].set_ylabel("轨迹占比" if HAS_ZH else "fraction of trajectories")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("每步轨迹的轮数分布（训练采样，每步 256 条）" if HAS_ZH else "turn-count distribution per step", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


def fig_reward_vs_acc(name):
    """Each group: own reward (score) vs the common outcome accuracy; same y-units (reward points / fraction)."""
    if not GP:
        return skip(name, "no group data")
    fig, axs = plt.subplots(1, len(GP), figsize=(W * 0.33 * len(GP), W * 0.3), squeeze=False, sharey=True)
    for ax, G in zip(axs[0], GP):
        rows = steps(G)
        for col, lab, c, ls in (("score", "本组奖励 score（轨迹均值）" if HAS_ZH else "own reward (score)", COLOR[G], "-"),
                                ("acc", "答对率 acc（共同口径）" if HAS_ZH else "accuracy (common)", "#191919", "--"),
                                ("phi_final", "末轮重合度 Φ_K" if HAS_ZH else "final overlap Φ_K", "#9c9c9c", ":")):
            xs, ys = kseries(rows, col)
            if not xs:
                continue
            ax.plot(xs, ys, "-", color=c, lw=0.6, alpha=0.25)
            ax.plot(xs, smooth(ys), ls, color=c, label=lab)
        ax.set_title(LABEL[G])
        ax.set_xlabel("已完成的更新次数 k" if HAS_ZH else "completed updates k")
        ax.legend(loc="lower right", fontsize=7)
    axs[0][0].set_ylabel("奖励 / 比例" if HAS_ZH else "reward / fraction")
    fig.suptitle("各组自己的奖励与共同口径答对率（奖励涨而答对率不涨 = 背离）" if HAS_ZH else "own reward vs common accuracy",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


# ---------------------------------------------------------------- final evaluation figures
MAIN = "correct_strict_rescored"


def final_models():
    fm = read_csv("final_models.csv") or []
    order = []
    base = [r["model"] for r in fm if r["role"] == "base"]
    if base:
        order.append(("base", base[0]))
    for G in ("A", "B", "C"):
        s = [r["model"] for r in fm if r["group"] == G and "selected" in r["role"]]
        if s:
            order.append((G, s[0]))
    return order


def fig_final_bars(name):
    fa = read_csv("final_acc.csv")
    if not fa:
        return skip(name, "no post-hoc evaluation (final_acc.csv)")
    order = final_models()
    sets = [s for s in ("val", "dev", "test") if any(r["set"] == s for r in fa)]
    fig, axs = plt.subplots(1, len(sets), figsize=(W * 0.3 * len(sets), W * 0.32), squeeze=False, sharey=False)
    for ax, s in zip(axs[0], sets):
        xs, i = [], 0
        for key, m in order:
            r = next((r for r in fa if r["model"] == m and r["set"] == s and r["subset"] == "all" and r["metric"] == MAIN), None)
            if not r:
                continue
            acc, lo, hi = num(r["acc"]), num(r["ci_db_lo"]), num(r["ci_db_hi"])
            ax.bar(i, acc, width=0.62, color=COLOR[key], edgecolor="white", linewidth=2, label=LABEL[key])
            ax.errorbar(i, acc, yerr=[[acc - lo], [hi - acc]], color="#191919", capsize=3, lw=1)
            ax.text(i, hi + 0.01, f"{acc:.3f}", ha="center", va="bottom", fontsize=7, color="#191919")
            xs.append((i, SHORT[key] + ("" if key == "base" else f"\nit{int(m.split('it')[-1]) + 1 if 'it' in m else ''}")))
            i += 1
        ax.set_xticks([x for x, _ in xs], [l for _, l in xs])
        ax.set_title({"val": "val_nonempty（696）", "dev": "dev 全量（1,034）", "test": "test 全量（2,147）"}.get(s, s) if HAS_ZH else s)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="x", visible=False)
    axs[0][0].set_ylabel("执行准确率（严格判法，串行重判）" if HAS_ZH else "accuracy (strict, rescored)")
    fig.suptitle("基线与各组所选检查点；误差线 = 按库聚类自举 95% 区间" if HAS_ZH else "baseline vs selected checkpoints; db-cluster bootstrap 95% CI",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.text(0.01, -0.01, "口径：严格判法 + 串行重判（EVAL_PLAN D13）；与图 1/2 训练中曲线的“在线判分、宽松”口径不同。" if HAS_ZH
             else "strict + serial re-judge (D13); differs from the online canonical judge of figs 1/2.", fontsize=7, color="#555555", ha="left", va="top")
    save(fig, name)


def fig_forest(name):
    fp = read_csv("final_pairs.csv")
    if not fp:
        return skip(name, "no post-hoc evaluation (final_pairs.csv)")
    sets = [s for s in ("dev", "test") if any(r["set"] == s and r["subset"] == "all" and r["metric"] == MAIN for r in fp)]
    fig, axs = plt.subplots(1, len(sets), figsize=(W * 0.4 * len(sets), W * 0.34), squeeze=False, sharey=True)
    order = ["C-A", "B-A", "B-C", "C-A@150", "B-A@150", "B-C@150"]  # base comparisons (+39–43 pp) are in tables/pairs_main.csv
    for ax, s in zip(axs[0], sets):
        rows = {r["pair"]: r for r in fp if r["set"] == s and r["subset"] == "all" and r["metric"] == MAIN}
        labs = [p for p in order if any(r["pair"] == p and r["subset"] == "all" and r["metric"] == MAIN for r in fp)]
        xs = []
        for y, p in enumerate(labs[::-1]):
            if p not in rows:
                continue
            r = rows[p]
            d, lo, hi = num(r["diff"]) * 100, num(r["ci_db_lo"]) * 100, num(r["ci_db_hi"]) * 100
            ilo, ihi = num(r["ci_item_lo"]) * 100, num(r["ci_item_hi"]) * 100
            prim = r["family"] == "primary"
            c = "#191919" if prim else "#7a7a7a"
            ax.plot([ilo, ihi], [y, y], color=c, lw=4, alpha=0.25, solid_capstyle="round")
            ax.plot([lo, hi], [y, y], color=c, lw=1.4)
            xs += [lo, hi, ilo, ihi]
            ax.plot([d], [y], "o" if prim else "s", color=c, ms=7 if prim else 5, mec="white", mew=1)
            pstr = f"McNemar p={num(r['mcnemar_p']):.3g}"
            if r.get("holm_p"):
                pstr += f", Holm p={num(r['holm_p']):.3g}"
            ax.annotate(f"{d:+.1f} pp  {pstr}", (hi, y), textcoords="offset points", xytext=(6, -3), fontsize=7, color="#444444")
        ax.set_yticks(range(len(labs)), [(p.replace("@150", "（都取第150步，补充）") + ("（主要）" if p in ("C-A", "B-A") else "")) if HAS_ZH else p
                                         for p in labs[::-1]])
        ax.axvline(0, color="#9c9c9c", lw=1)
        ax.set_ylim(-0.5, len(labs) - 0.5)
        ax.set_xlabel("准确率差值（后者−前者，百分点）" if HAS_ZH else "accuracy difference")
        ax.set_title({"dev": "dev 全量", "test": "test 全量"}.get(s, s) if HAS_ZH else s)
        ax.grid(axis="y", visible=False)
        if xs:
            ax.set_xlim(min(xs) - 1, max(xs) + (max(xs) - min(xs)) * 1.3 + 2)
    fig.suptitle("组间配对差：细线 = 按库聚类 95% 区间，粗淡线 = 按题 95% 区间（严格判法，串行重判）；与基线之差见表" if HAS_ZH else "paired differences",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


def fig_behaviour(name, s="dev"):
    fb = read_csv("final_behaviour.csv")
    if not fb:
        return skip(name, "no post-hoc evaluation (final_behaviour.csv)")
    order = final_models()
    keys = [("submit_rate", "提交率"), ("acc_given_submitted_rescored", "提交后准确率（重判，canonical）"), ("avg_turns", "平均轮数"),
            ("avg_exec", "每条轨迹 execute 次数"), ("episodes_with_tool_error", "含工具报错的轨迹比例"), ("constant_submit_rate", "常量提交比例")]
    fig, axs = plt.subplots(2, 3, figsize=(W * 0.9, W * 0.5), squeeze=False)
    for ax, (k, lab) in zip(axs.flat, keys):
        for i, (key, m) in enumerate(order):
            r = next((r for r in fb if r["model"] == m and r["set"] == s and r["subset"] == "all" and r["key"] == k), None)
            if not r or num(r["value"]) is None:
                continue
            v = num(r["value"])
            ax.bar(i, v, width=0.62, color=COLOR[key], edgecolor="white", linewidth=2)
            ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(order)), [SHORT[k2] for k2, _ in order])
        if not ax.patches:
            ax.text(0.5, 0.5, "无数据" if HAS_ZH else "no data", ha="center", va="center", transform=ax.transAxes, color="#9c9c9c")
        ax.set_title(lab if HAS_ZH else k)
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"行为指标（{s} 全量，贪心，所选检查点）" if HAS_ZH else f"behaviour ({s})", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


def fig_supp_gap(name):
    """Supplement: training-batch accuracy (train set, T=1) vs greedy val/dev at the same k."""
    if not GP:
        return skip(name, "no group data")
    fig, axs = plt.subplots(1, len(GP), figsize=(W * 0.33 * len(GP), W * 0.3), squeeze=False, sharey=True)
    for ax, G in zip(axs[0], GP):
        xs, ys = kseries(steps(G), "acc")
        ax.plot(xs, ys, "-", color=COLOR[G], lw=0.6, alpha=0.25)
        ax.plot(xs, smooth(ys), "-", color=COLOR[G], label="训练批采样答对率（训练集，T=1）" if HAS_ZH else "train batches (T=1)")
        for key, mk, lab in (("val", "o", "val 贪心"), ("dev", "s", "dev 贪心")):
            ex, ey = series(evals(G), "updates", key)
            ax.plot(ex, ey, mk + "--", color="#191919" if key == "val" else "#7a7a7a", ms=4, lw=1, label=lab if HAS_ZH else key)
        ax.set_title(LABEL[G])
        ax.set_xlabel("已完成的更新次数 k" if HAS_ZH else "completed updates k")
        ax.legend(loc="lower right", fontsize=7)
    axs[0][0].set_ylabel("准确率" if HAS_ZH else "accuracy")
    fig.suptitle("补充：训练集采样与 val/dev 贪心准确率（温度不同，差值只作趋势参考）" if HAS_ZH else "supplement: train vs eval",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


def fig_supp_db(name, s="dev"):
    sd = read_csv("supp_db.csv")
    if not sd:
        return skip(name, "no supp_db.csv (post-hoc evaluation)")
    acc = {(r["role"], r["db_id"]): (num(r["acc"]), int(r["n"])) for r in sd if r["set"] == s}
    dbs = sorted({d for (_, d) in acc}, key=lambda d: -acc.get(("A", d), (0, 0))[1])
    pairs = [(x, y) for x, y in (("A", "C"), ("A", "B")) if any((x, d) in acc and (y, d) in acc for d in dbs)]
    if not pairs:
        return skip(name, "no selected-checkpoint pairs")
    fig, ax = plt.subplots(figsize=(W * 0.6, W * 0.45))
    for j, (x, y) in enumerate(pairs):
        for i, d in enumerate(dbs):
            if (x, d) in acc and (y, d) in acc:
                ax.plot(acc[(y, d)][0] - acc[(x, d)][0], i + (j - 0.5) * 0.25, MARK[y], color=COLOR[y], ms=5,
                        label=f"{y}−{x}" if i == 0 else None)
    ax.set_yticks(range(len(dbs)), [f"{d}（{acc.get(('A', d), (0, 0))[1]}）" for d in dbs], fontsize=7)
    ax.axvline(0, color="#9c9c9c", lw=1)
    ax.set_xlabel("准确率差值（按库）" if HAS_ZH else "accuracy difference per db")
    ax.legend(loc="lower right")
    ax.set_title(f"补充：{s} 各库上的组间差值（括号内为题数；小库波动大）" if HAS_ZH else f"supplement: per-db differences ({s})")
    save(fig, name)


def main():
    fig_eval("val", "fig1_val_curve.png", "val_nonempty（696 题）贪心准确率随已完成更新次数 k" if HAS_ZH else "val_nonempty greedy accuracy")
    fig_eval("dev", "fig2_dev_curve.png", "dev（1,034 题）贪心准确率随已完成更新次数 k" if HAS_ZH else "dev greedy accuracy")
    fig_steps("fig3_train_acc_submit.png",
              [("acc", "采样答对率（每步 256 条，T=1）" if HAS_ZH else "sampled accuracy", (0, 1)),
               ("submitted", "提交率" if HAS_ZH else "submit rate", (0, 1.02))],
              "训练期采样：答对率与提交率（粗线 = 9 步居中滑动平均，淡线 = 原始）" if HAS_ZH else "training-time sampling")
    fig_steps("fig4_turns_exec.png",
              [("n_turns", "平均轮数" if HAS_ZH else "mean turns", None),
               ("tr_exec_sub_mean", "提交前 execute 次数（仅已提交轨迹）" if HAS_ZH else "executes before submit", None),
               ("tr_direct_submit", "一轮直接提交（不执行）的轨迹占比" if HAS_ZH else "direct-submit (1 turn) fraction", None)],
              "轨迹长度：轮数与执行次数（训练采样）" if HAS_ZH else "trajectory length")
    fig_turn_stack("fig4b_turn_distribution.png")
    fig_reward_vs_acc("fig5_reward_vs_acc.png")
    fig_steps("fig6_time_tokens.png",
              [("step_time", "每步耗时 step_time（秒）" if HAS_ZH else "step time (s)", None),
               ("rollout_time", "采样耗时（秒）" if HAS_ZH else "rollout time (s)", None),
               ("train_tokens", "每步训练 token 数（全部片段）" if HAS_ZH else "train tokens / step", None)],
              "每步耗时与训练量（粗线 = 9 步滑动中位数；淡线尖峰 = 含评测/存盘的步）" if HAS_ZH else "time and tokens per step",
              robust=("step_time", "rollout_time", "train_tokens"))
    fig_final_bars("fig7_final_bars.png")
    fig_forest("fig8_forest.png")
    fig_behaviour("fig9_behaviour.png", "dev")
    fig_eval("val", "fig10_val_zoom.png", "学会提交之后：val_nonempty 贪心准确率（第 20 步起放大）" if HAS_ZH else "val after step 20", zoom_from=20)
    fig_supp_gap("supp1_train_vs_eval.png")
    fig_supp_db("supp2_db_diff.png")
    fig_steps("fig11_train_after20.png",
              [("acc", "采样答对率" if HAS_ZH else "sampled accuracy", None),
               ("tr_acc_given_sub", "提交后答对率" if HAS_ZH else "accuracy given submitted", None)],
              "学会提交之后（第 20 步起）：训练采样答对率" if HAS_ZH else "after step 20", xmin=20)
    fig_steps("fig12_gpu_mem.png",
              [("gpu0_peak_gb", "GPU0 每步显存峰值（GB，3 s 采样）" if HAS_ZH else "GPU0 peak GB", None),
               ("gpu1_peak_gb", "GPU1 每步显存峰值（GB）" if HAS_ZH else "GPU1 peak GB", None)],
              "每步显存峰值" if HAS_ZH else "GPU memory peaks", w=1)
    print("\n".join(LOG))
    open(os.path.join(FIGS, "FIGS_LOG.txt"), "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
