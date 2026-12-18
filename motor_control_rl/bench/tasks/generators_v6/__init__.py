"""R2 任务生成器 v6（命名空间 r2m1-v6）。可信生成端专用；只把返回对象的 public 提供给策略。
规格：GENERATORS_V6.md。v5（tasks/generators，冻结）保持不变并与本包并存。"""
import sys
sys.dont_write_bytecode = True
from . import tuning, design, estimation  # noqa: E402

GENERATORS = {'F-TUN': tuning.generate, 'F-DES': design.generate, 'F-EST': estimation.generate}
