"""Reward of the third arm for verl 0.6.1 (reward manager "batch"): 1 when the complete OR the simplified check accepts the answer. Same parser and same bands as in A2.
Only the score is returned, so nothing in the log says which of the two checks accepted an answer. Loaded by file path inside the TaskRunner process."""
import json
import os

from apx.tasks import reward

if os.environ['APX_ARM'] != 'both': raise ValueError('this reward belongs to the arm both')


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos=None, **_):
    if len(solution_strs) != len(ground_truths): raise ValueError('batch sizes differ')
    return [dict(score=max(reward(s, g['x_hi']), reward(s, g['x_lo']))) for s, g in zip(solution_strs, map(json.loads, ground_truths))]


def _flush_every_step():
    """as in apx/verl_reward.py: the file logger writes each step to disk at once"""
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
