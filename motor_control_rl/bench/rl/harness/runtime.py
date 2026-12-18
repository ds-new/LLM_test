"""仅调整进程内输出路径，不修改冻结源码、物理参数或判分函数。"""
import os
from pathlib import Path


def configure():
    # R6：numpy<2 兼容在任何冻结模块导入之前安装（评测/判分/生成 worker 都经过 configure）。
    from rl.harness import numpy_compat  # noqa: F401
    for name in ("R2_SECRET_PATH", "R2_CACHE_DIR"):
        if not os.environ.get(name):
            raise ValueError("必须显式设置 " + name)
    from tasks.generators import estimation, runtime
    from tasks.generators import common
    import fidelity
    from fidelity import native
    common.SECRET_PATH = Path(os.environ["R2_SECRET_PATH"])
    estimation.CACHE = Path(os.environ["R2_CACHE_DIR"])
    # 默认运行目录放在 trusted 根内（<根>/runtime；LEAD_RULINGS 适配事项 4）：根外时 L3 100% infra_failure。
    bench = Path(native.VENDOR).parent
    root = Path(os.environ.get("R2_RUNTIME_DIR") or str(bench / "runtime"))
    root.mkdir(parents=True, exist_ok=True)
    # H4：冻结 native.py 用 relative_to(VENDOR.parent) 记录运行产物，运行目录在 trusted 根外时 L3 100% infra_failure
    # 而 L1 正常（静默 0 分）。这里在启动时直接拒绝。
    # 与 native.py 相同：VENDOR 是解析后的绝对路径，运行目录只做 abspath（tempfile 行为），不解析符号链接。
    if not Path(os.path.abspath(root)).is_relative_to(bench):
        raise ValueError(f"R2_RUNTIME_DIR 必须位于 trusted 根目录 {bench} 之内（否则 L3 全部 infra_failure）：{root}")
    runtime.ROOT = root
    estimation.COST = root / "est_generation_cost.jsonl"
    fidelity.VENDOR = root
    native.CACHE_ROOT = root / "cache"
    return root
