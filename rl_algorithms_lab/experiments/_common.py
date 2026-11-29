"""小实验共用：输出目录、matplotlib 设置、曲线平滑。"""
import os
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parents[1] / "runs" / "experiments"


def plt():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot
    return pyplot


def save(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{name}.png"
    fig.savefig(path, dpi=140)
    print(f"图已保存：{path}")
    return path


def smooth(x, window=10):
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")
