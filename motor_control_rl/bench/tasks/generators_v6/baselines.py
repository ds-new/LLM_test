"""v6 基线：只接收 public；不导入生成器、不访问隐藏数据或仿真。

经典、trivial（default/random）、线性捷径沿用 v5 的公开算法与固定系数（v6 的 public 字段是 v5 的超集，
三族提交接口不变）。为避免触发 tasks.generators 包初始化（会导入生成器模块），这里按文件路径只读加载冻结的
tasks/generators/baselines.py。另加一个仅作诊断的 'detuned' 基线（F-TUN 经典解速度环 Kp×1.2、Ki×0.5，其余族同经典）：
设计实验显示这一固定启发式在 v5/v6 F-TUN 1–4 档几乎全过（见报告 §2.1），用来暴露"阈值阶梯"弱点。
"""
import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / 'generators' / 'baselines.py'
_spec = importlib.util.spec_from_file_location('_r2v5_baselines_readonly', _path)
_v5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v5)

LINEAR_MODELS = _v5.LINEAR_MODELS
linear_features = _v5.linear_features


def classical(public):
    return _v5.classical(public)


def trivial(public, kind='default', seed=0):
    return _v5.trivial(public, kind, seed)


def linear_shortcut(public):
    return _v5.linear_shortcut(public)


def detuned(public):
    out = classical(public)
    if public['family'] == 'F-TUN':
        g = dict(out['gains']); g['kp_speed_a_per_rad_s'] *= 1.2; g['ki_speed_a_per_rad'] *= 0.5
        out = {'gains': g}
    return out


BASELINES = {'classical': classical, 'linear': linear_shortcut, 'detuned': detuned,
             'default': lambda p, seed=0: trivial(p, 'default', seed), 'random': lambda p, seed=0: trivial(p, 'random', seed)}
