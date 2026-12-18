"""numpy 1.x / 2.x 兼容（裁决 R6）：唯一实现，所有会调用 env/判分的入口在最早处导入本模块。

目标机 numpy<2（verl 0.6.1 setup.py:32 要求 numpy<2.0.0）没有 `np.trapezoid`；冻结代码
（tasks/generators/baselines.py:36 classical EST 转动惯量、env/pmsm_env/metrics.py:28 time_weighted）写的是 numpy≥2 的
`np.trapezoid`。numpy 2.0 起 `trapz` 只是 `trapezoid` 的旧名（同一梯形公式），所以缺失时补别名即可；
已有 `trapezoid`（numpy≥2）时不做任何事。不改冻结文件。导入即安装（幂等）。
"""
import numpy as np


def install():
    """缺 np.trapezoid 时补 np.trapz 别名。返回本次是否补了别名。"""
    if hasattr(np, 'trapezoid'):
        return False
    if not hasattr(np, 'trapz'):
        raise RuntimeError('numpy 既没有 trapezoid 也没有 trapz：版本 ' + np.__version__)
    np.trapezoid = np.trapz
    return True


INSTALLED_ALIAS = install()
