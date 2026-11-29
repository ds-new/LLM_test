#!/usr/bin/env python3
"""arl_analysis: figures for WHY_PROCESS_REWARD.md (figs/why_*.png) + numbers (tables/why_numbers.json).
Inputs: data/why_*.csv (machine/why.py on training traces), data/steps_<G>.csv, data/eval_<G>.csv."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COLOR, FIGS, H, LABEL, LS, MARK, num, read_csv, setup_mpl, smooth  # noqa: E402

plt, ZH = setup_mpl()
os.makedirs(FIGS, exist_ok=True)
TAB = os.path.join(H, "tables")
os.makedirs(TAB, exist_ok=True)
W = 1600 / 150
G3 = ["A", "B", "C"]
OUT = {}
SAVED = [29, 59, 89, 119, 149]


def save(fig, name):
    p = os.path.join(FIGS, name)
    fig.savefig(p, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    from PIL import Image
    im = Image.open(p)
    if im.size[0] > 1600:
        im.resize((1600, int(im.size[1] * 1600 / im.size[0])), Image.LANCZOS).save(p)
    print("written", name, Image.open(p).size)


def col(rows, G, x, y, **flt):
    xs, ys = [], []
    for r in rows:
        if r["group"] != G or any(r.get(k) != v for k, v in flt.items()):
            continue
        a, b = num(r[x]), num(r[y])
        if a is not None and b is not None:
            xs.append(a)
            ys.append(b)
    return np.array(xs), np.array(ys)


wg, wt, wd, wb, we, wa = (read_csv(f"why_{k}.csv") for k in ("groups", "turnadv", "decision", "bcorr", "errors", "turnacc"))

# ---------------------------------------------------------------- H1
fig, axs = plt.subplots(1, 2, figsize=(W * 0.8, W * 0.3))
for G in G3:
    x, y = col(wg, G, "k", "frac_all_correct")
    axs[0].plot(x, smooth(list(y), 9), LS[G], color=COLOR[G], label=LABEL[G])
    x, y = col(wg, G, "k", "a2_share_all_correct_seg")
    axs[1].plot(x, smooth(list(y), 9), LS[G], color=COLOR[G], label=LABEL[G])
axs[0].set_title("全组 8 条全答对的题组占比（结果奖励零方差）" if ZH else "fraction of all-correct prompt groups")
axs[1].set_title("优势平方和 ΣA² 中来自全对题组的占比" if ZH else "share of sum A^2 from all-correct groups")
for a in axs:
    a.set_xlabel("已完成的更新次数 k" if ZH else "k")
    a.set_ylim(0, 1)
axs[0].legend(loc="lower right")
fig.text(0.01, -0.03, "A 在全对题组里优势恒为 0（无梯度）；B 的过程奖励在这些题组里只按轮数拉开差距；C 在这些题组里给 Φ=1 之后的各轮 −0.4。9 步滑动平均。" if ZH else "",
         fontsize=7, color="#555555", ha="left", va="top")
fig.tight_layout()
save(fig, "why_h1_groups.png")
for G in G3:
    rows = [r for r in wg if r["group"] == G]
    def m(c, a, b):
        v = [num(r[c]) for r in rows if a <= int(num(r["k"])) < b and num(r[c]) is not None]
        return round(float(np.mean(v)), 3) if v else None
    OUT[f"H1_{G}"] = {f"{a}-{b}": {"all_correct": m("frac_all_correct", a, b), "mixed": m("frac_mixed", a, b),
                                   "a2_share_allcorrect": m("a2_share_all_correct_seg", a, b)}
                      for a, b in ((0, 10), (10, 50), (50, 100), (100, 150))}

# ---------------------------------------------------------------- H3
fig, axs = plt.subplots(1, 4, figsize=(W * 1.25, W * 0.3))
cats = [("turn1", "第 1 轮", "#9c9c9c", ":"), ("submit_after_phi1", "Φ=1 后提交", "#191919", "-"),
        ("exec_after_phi1", "Φ=1 后继续执行", COLOR["C"], "-.")]
for c, lab, colr, ls in cats:
    x, y = col(wt, "C", "k_bin", "mean_adv", category=c)
    axs[0].plot(x, y, ls, color=colr, marker="o", ms=3, label=lab)
    x, y = col(wt, "C", "k_bin", "frac_neg", category=c)
    axs[1].plot(x, y, ls, color=colr, marker="o", ms=3, label=lab)
axs[0].axhline(0, color="#9c9c9c", lw=0.8)
axs[0].set_title("C：各类片段的平均优势 A=G_t−μ_g" if ZH else "C: mean advantage")
axs[1].set_title("C：优势为负的比例" if ZH else "C: fraction negative")
axs[0].set_ylim(-0.5, 0.3)
axs[0].legend(loc="upper right", fontsize=7)
for G in G3:
    x, y = col(wd, G, "k_bin", "w_exec_minus_submit")
    axs[2].plot(x, y, LS[G], color=COLOR[G], marker=MARK[G], ms=3, label=LABEL[G])
axs[2].axhline(0, color="#9c9c9c", lw=0.8)
axs[2].set_title("Φ=1 后：继续执行 − 提交 的每 token 权重差（A/K）" if ZH else "w_exec - w_submit after Phi=1")
axs[2].legend(loc="upper right", fontsize=7)
for G in G3:
    rows = [r for r in wd if r["group"] == G]
    x = [num(r["k_bin"]) for r in rows]
    y = [num(r["n_exec"]) / max(1, num(r["n_exec"]) + num(r["n_submit"])) for r in rows]
    axs[3].plot(x, y, LS[G], color=COLOR[G], marker=MARK[G], ms=3, label=LABEL[G])
axs[3].set_title("Φ=1 后选择继续执行（而非提交）的比例" if ZH else "continue rate after Phi=1")
axs[3].set_ylim(0, 1)
for a in axs:
    a.set_xlabel("已完成的更新次数 k（每 5 步一箱）" if ZH else "k")
fig.text(0.01, -0.03, "每 token 权重近似为 A/K（K = 轨迹轮数；slime 按整条轨迹的生成 token 数归一，trace 无每轮 token 数，按每轮等长近似）。正值 = 继续执行被罚得比提交轻。"
         if ZH else "", fontsize=7, color="#555555", ha="left", va="top")
fig.tight_layout()
save(fig, "why_h3_c_advantage.png")
for G in G3:
    OUT[f"H3_decision_{G}"] = {r["k_bin"]: {k: r[k] for k in ("n_submit", "n_exec", "adv_submit", "adv_exec", "w_submit", "w_exec", "w_exec_minus_submit")}
                              for r in wd if r["group"] == G}

# ---------------------------------------------------------------- H2
fig, axs = plt.subplots(1, 2, figsize=(W * 0.8, W * 0.3))
for kb, colr in (("0", "#d9e6f5"), ("50", "#a9c8ec"), ("100", "#3b7fcc"), ("145", "#123d70")):
    r = next((r for r in wb if r["group"] == "B" and r["k_bin"] == kb), None)
    if r:
        xs = [k for k in range(1, 7) if num(r[f"score_correct_k{k}"]) is not None]
        axs[0].plot(xs, [num(r[f"score_correct_k{k}"]) for k in xs], "-o", color=colr, label=f"k={kb}–{int(kb) + 4}")
axs[0].set_xlabel("轨迹轮数" if ZH else "turns")
axs[0].set_ylabel("答对轨迹的 B 奖励" if ZH else "B score of correct trajectories")
axs[0].set_title("B：同样答对，轮数越多奖励越高" if ZH else "B: reward grows with turns")
axs[0].legend(fontsize=7)
for G in ("B", "C"):
    x, y = col(wb, G, "k_bin", "r2_turns_in_allcorrect")
    axs[1].plot(x, y, LS[G], color=COLOR[G], marker=MARK[G], ms=3, label=LABEL[G])
axs[1].set_title("全对题组内：奖励差异由轮数解释的 R²" if ZH else "R^2 of score~turns in all-correct groups")
axs[1].set_xlabel("已完成的更新次数 k" if ZH else "k")
axs[1].set_ylim(0, 1)
axs[1].legend(fontsize=7)
fig.tight_layout()
save(fig, "why_h2_b_length_reward.png")

# ---------------------------------------------------------------- H4
fig, axs = plt.subplots(1, 3, figsize=(W, W * 0.3), sharey=True)
parts = [("submitted_wrong", "提交但错", "#f2a600"), ("unsub_6turns", "用满 6 轮未提交", "#ec4647"),
         ("unsub_other", "其它未提交（纯文本等）", "#9c9c9c"), ("truncated_unsub", "截断", "#6a4ce2")]
for ax, G in zip(axs, G3):
    rows = [r for r in we if r["group"] == G]
    x = [num(r["k_bin"]) for r in rows]
    ys = [[num(r[p]) or 0 for r in rows] for p, _, _ in parts]
    ax.stackplot(x, ys, colors=[c for _, _, c in parts], labels=[l for _, l, _ in parts], edgecolor="white", linewidth=0.3)
    ax.plot(x, [num(r["frac_6turns"]) * 0.3 for r in rows], "--", color="#191919", lw=1, label="6 轮轨迹占比 ×0.3")
    ax.set_title(LABEL[G])
    ax.set_xlabel("已完成的更新次数 k" if ZH else "k")
    ax.set_ylim(0, 0.32)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("训练采样中错误轨迹的占比（按类型堆叠）" if ZH else "error fraction")
axs[2].legend(loc="upper right", fontsize=7)
fig.tight_layout()
save(fig, "why_h4_errors.png")

# ---------------------------------------------------------------- H5
fig, axs = plt.subplots(1, 3, figsize=(W, W * 0.3), sharex=True, sharey=True)
rng = np.random.default_rng(0)
for ax, G in zip(axs, G3):
    e = read_csv(f"eval_{G}.csv")
    v = np.array([num(r["val"]) for r in e])
    d = np.array([num(r["dev"]) for r in e])
    k = np.array([num(r["updates"]) for r in e])
    m = k >= 20
    ax.scatter(v[m], d[m], s=18, color=COLOR[G], alpha=0.5, label="k≥20 的评测点")
    sv = {int(num(r["eval_id"])): (num(r["val"]), num(r["dev"])) for r in e if int(num(r["eval_id"])) in SAVED}
    p = np.array([sv[i][0] for i in SAVED])
    dv = np.array([sv[i][1] for i in SAVED])
    sel = int(np.argmax(p))
    ax.scatter(p, dv, s=40, facecolors="none", edgecolors="#191919", label="存盘步")
    ax.scatter([p[sel]], [dv[sel]], s=120, marker="*", color=COLOR[G], edgecolors="white", label="所选")
    r20 = float(np.corrcoef(v[m], d[m])[0, 1])
    draws = rng.binomial(696, p, size=(20000, 5)) / 696
    s = np.argmax(draws, axis=1)
    freq = np.bincount(s, minlength=5) / 20000
    ed, sd = float(dv[s].mean()), float(dv[s].std())
    OUT[f"H5_{G}"] = {"corr_val_dev_k20": round(r20, 3), "sel_freq": {str(i + 1): round(float(f), 3) for i, f in zip(SAVED, freq)},
                      "E_dev_selected": round(ed, 4), "sd_dev_selected": round(sd, 4), "dev_saved": dv.round(4).tolist(),
                      "val_saved": p.round(4).tolist()}
    ax.set_title(f"{LABEL[G]}：r(k≥20)={r20:.2f}")
    ax.text(0.02, 0.98, f"val 噪声下选中原检查点的概率 {freq[sel]:.2f}\nE[dev|所选] = {ed:.3f} ± {sd:.3f}", transform=ax.transAxes,
            va="top", fontsize=7, color="#444444")
    ax.set_xlabel("训练中 val（贪心）")
axs[0].set_ylabel("训练中 dev（贪心）")
axs[0].legend(loc="lower right", fontsize=7)
fig.tight_layout()
save(fig, "why_h5_selection.png")

# ---------------------------------------------------------------- H6
fig, axs = plt.subplots(1, 2, figsize=(W * 0.8, W * 0.3), sharey=True)
for G in G3:
    s = read_csv(f"steps_{G}.csv")
    wall = np.cumsum([num(r["wall_s"]) if num(r["wall_s"]) is not None else num(r["step_time"]) for r in s]) / 3600
    tok = np.cumsum([num(r["train_tokens"]) for r in s]) / 1e6
    e = read_csv(f"eval_{G}.csv")
    ks = [int(num(r["updates"])) for r in e]
    dev = [num(r["dev"]) for r in e]
    xw = [0 if k == 0 else wall[k - 1] for k in ks]
    xt = [0 if k == 0 else tok[k - 1] for k in ks]
    axs[0].plot(xw, dev, LS[G], color=COLOR[G], marker=MARK[G], ms=3, label=LABEL[G])
    axs[1].plot(xt, dev, LS[G], color=COLOR[G], marker=MARK[G], ms=3, label=LABEL[G])
    OUT[f"H6_{G}"] = {"wall_h": round(float(wall[-1]), 2), "train_tokens_M": round(float(tok[-1]), 1),
                      "k_at_A_wall": int(np.searchsorted(wall, 4.52)), "k_at_104M_tokens": int(np.searchsorted(tok, 104.3))}
axs[0].set_xlabel("累计墙钟（小时，不含启动）")
axs[1].set_xlabel("累计训练 token（百万）")
axs[0].set_ylabel("训练中 dev（贪心）")
axs[0].set_ylim(0.70, 0.86)
axs[0].legend(loc="lower right", fontsize=7)
fig.suptitle("等成本比较：同样的墙钟 / 训练 token 下各组的 dev", fontsize=10, fontweight="bold")
fig.tight_layout()
save(fig, "why_h6_cost.png")

json.dump(OUT, open(os.path.join(TAB, "why_numbers.json"), "w"), indent=1, ensure_ascii=False)
print("numbers -> tables/why_numbers.json")
