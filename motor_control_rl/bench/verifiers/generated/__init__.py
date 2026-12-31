"""生成任务的统一独立判分入口。"""
from . import tun, des, est

def score(task, submission, level):
    try:
        scorer = {'F-TUN':tun.score, 'F-DES':des.score, 'F-EST':est.score}[task['public']['family']]
    except Exception:
        from .common import guarded, Rejected
        def invalid(*args):
            raise Rejected('未知任务族')
        return guarded('unknown', invalid, task, submission, level)
    return scorer(task, submission, level)
