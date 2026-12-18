"""v6 独立判分器（判卷人实现，依据 tasks/generators_v6/GENERATORS_V6.md）。

入口：
- score(task, submission, level, theta0=0.0)          单角度判分（§2/§3/§6/§7，输出 §11.2）
- robust_score(task, submission)                       稳健验收（§4，L3）
- shift_score(task, submission, ratios=None)           参数偏移切片（§5）
- training_angle(identity, angles)                     训练期角度轮换（§4.2）
"""
import hashlib
import sys

sys.dont_write_bytecode = True

from . import tun, des, est  # noqa: E402
from .robust import robust_score, shift_score, aggregate  # noqa: E402,F401
from .common import new_result  # noqa: E402

SCORERS = {'F-TUN': tun.score, 'F-DES': des.score, 'F-EST': est.score}


def score(task, submission, level, theta0=0.0):
    try:
        family = task['public']['family']
        scorer = SCORERS[family]
    except Exception:
        out = new_result(None, level, theta0)
        out.update(status='rejected_input', failure_reasons=['rejected_input'], reject_reason='未知任务族')
        return out
    return scorer(task, submission, level, theta0)


def training_angle(identity, angles):
    """§4.2：θ = A[int.from_bytes(SHA256("r2m1-v6|angle|"+identity)[0:8],"big") mod K]。"""
    if not isinstance(identity, str) or not identity:
        raise ValueError('identity 必须是非空字符串')
    h = int.from_bytes(hashlib.sha256(('r2m1-v6|angle|' + identity).encode('utf-8')).digest()[:8], 'big')
    return angles[h % len(angles)]
