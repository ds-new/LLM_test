"""Who may run, and when: the signature, the digests of this package, and the state of the suite."""
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from apx.train import sha

from . import settings3 as S

HERE = Path(__file__).resolve().parent
ENDS = ('RULE_STOP', 'TIME_STOP', 'UNFINISHED')          # a rule, the budget, or given up by the queue: A2 has no complete set of runs for this model


def code_digests(): return {str(p.relative_to(HERE.parent)): sha(p) for p in sorted(HERE.glob('*.py'))}


def signed(exp):
    """refuses without a signature or when a program file of this package differs from the signed one; A3.json may list further files (text, start script)"""
    exp = Path(exp)
    if not (exp / 'SIGNED').is_file(): raise SystemExit('refused: Addendum A3 is not signed (EXP/SIGNED missing)')
    want = {k: v for k, v in json.loads((exp / 'A3.json').read_text())['code_sha256'].items() if k.startswith(HERE.name + '/')}
    if code_digests() != want: raise SystemExit('refused: this package differs from the signed one')
    return dict(signature=(exp / 'SIGNED').read_text().strip()[:400], code_sha256=want)


def deadline(): return datetime.fromisoformat(S.DEADLINE).replace(tzinfo=timezone(timedelta(hours=8))).timestamp()          # UTC+8


def nothing_more(exp, suite):
    """no further run of this arm can come: each main model has all its runs, ran out of time, or has no complete runs in A2 and so gets no third arm; or the deadline has passed"""
    one = lambda m: any((Path(exp) / m / f).is_file() for f in ('DONE_runs', 'TIME_STOP')) or (not (Path(suite) / m / 'DONE_runs').is_file() and any((Path(suite) / m / f).is_file() for f in ENDS))
    return all(one(m) for m in S.MODELS) or time.time() >= deadline()


def suite_is_read(suite, names):
    """the registered results of A2 exist: the common analysis of both main models, or the analysis of each model used here while every other main model has ended without results"""
    suite = Path(suite); alone = lambda m: (suite / m / 'a2_results.json').is_file(); ended = lambda m: any((suite / m / f).is_file() for f in ENDS)
    return (suite / 'a2_combined.json').is_file() or (all(alone(m) for m in names) and all(alone(m) or ended(m) for m in S.MODELS))
