"""受信任离线生成/判分适配。求解器不可导入或获得本模块的波形元数据。"""
import sys
import threading
from pathlib import Path
BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH / 'env'))
import fidelity
from fidelity import native
ROOT = BENCH / 'notes/task_designer/r2m1_v5/runtime'
LOCK = threading.RLock()

def run(plant, scenario, submission, level, trace=False):
    with LOCK:
        ROOT.mkdir(parents=True, exist_ok=True)
        old = fidelity.VENDOR, native.CACHE_ROOT
        try:
            fidelity.VENDOR = ROOT
            native.CACHE_ROOT = ROOT / 'cache'
            kwargs = {'return_series': ['id_a','iq_a','speed_rpm','vd_v','vq_v']} if trace else {}
            result = fidelity.evaluate(plant, scenario, submission, level, **kwargs)
            return (result, result['series']) if trace else result
        finally:
            fidelity.VENDOR, native.CACHE_ROOT = old
