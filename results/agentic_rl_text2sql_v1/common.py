"""Shared loading + style for arl_analysis (cloud side). Data come from data/ (unpacked bundle)."""
from __future__ import annotations

import csv
import json
import os

H = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ARL_AN_DATA", os.path.join(H, "data"))
FIGS = os.environ.get("ARL_AN_FIGS", os.path.join(H, "figs"))
GROUPS = ["A", "B", "C"]
# fixed identity per group (validated categorical slots 1-3) + line style as secondary encoding (CVD / print)
COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "base": "#7a7a7a"}
LS = {"A": "-", "B": "--", "C": "-."}
MARK = {"A": "o", "B": "s", "C": "^", "base": "D"}
LABEL = {"A": "A 只有结果奖励", "B": "B 结果+朴素密集过程奖励", "C": "C 进步量+按轮信用", "base": "基线（未训练）"}
SHORT = {"A": "A", "B": "B", "C": "C", "base": "基线"}
SAVED_ITERS = [29, 59, 89, 119, 149]


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fams = {f.name for f in font_manager.fontManager.ttflist}
    zh = next((f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "SimHei") if f in fams), None)
    plt.rcParams.update({
        "font.family": [zh, "DejaVu Sans"] if zh else ["DejaVu Sans"],
        "axes.unicode_minus": False, "figure.dpi": 150, "savefig.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 1.6,
    })
    if not zh:  # degrade to English labels
        LABEL.update({"A": "A outcome only", "B": "B outcome + naive dense", "C": "C progress + per-turn credit",
                      "base": "baseline (untrained)"})
        SHORT["base"] = "base"
    return plt, bool(zh)


def num(x):
    if x is None or x == "":
        return None
    try:
        return float(x)
    except ValueError:
        return None


def read_csv(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return None
    return list(csv.DictReader(open(p)))


def read_json(name):
    p = os.path.join(DATA, name)
    return json.load(open(p)) if os.path.exists(p) else None


def groups_present():
    return [G for G in GROUPS if os.path.exists(os.path.join(DATA, f"steps_{G}.csv"))]


def series(rows, xkey, ykey):
    xs, ys = [], []
    for r in rows:
        x, y = num(r.get(xkey)), num(r.get(ykey))
        if x is not None and y is not None:
            xs.append(x)
            ys.append(y)
    return xs, ys


def smooth(ys, w=9):
    """Centered moving average (window w, shrinks at the ends)."""
    out, h = [], w // 2
    for i in range(len(ys)):
        seg = ys[max(0, i - h): i + h + 1]
        out.append(sum(seg) / len(seg))
    return out


def selection(G):
    return read_json(f"select_{G}.json") or {}
