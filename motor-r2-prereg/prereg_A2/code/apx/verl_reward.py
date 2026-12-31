"""Reward for verl 0.6.1 (reward manager "batch"). The arm comes from APX_ARM; only that arm's check is evaluated, so nothing about the other check is logged.
Loaded by file path inside the TaskRunner process; on load it also makes the file logger write each step to disk at once."""
import json
import os

from apx.tasks import reward

ARM = os.environ['APX_ARM']
if ARM not in ('hi', 'lo'): raise ValueError(f'APX_ARM must be hi or lo, not {ARM!r}')


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **_):
    if len(solution_strs) != len(ground_truths): raise ValueError('batch sizes differ')
    return [dict(score=reward(s, json.loads(g)['x_' + ARM])) for s, g in zip(solution_strs, ground_truths)]


def _flush_every_step():
    try:
        from verl.utils.tracking import FileLogger
    except ImportError:
        return False
    if getattr(FileLogger.log, '_apx', False): return False
    orig = FileLogger.log

    def log(self, data, step):
        out = orig(self, data, step); self.fp.flush(); os.fsync(self.fp.fileno()); return out
    log._apx = True; FileLogger.log = log; return True


_flush_every_step()
