"""run/a2_queue.sh with stand-ins for the programs it starts: the order of the items, repairs, holds, and what never runs."""
import os, subprocess, sys, threading, time
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1]
STUB = '''#!/bin/bash
# stands for: python -m apx.chain STAGE --model M --path P --exp E   and   python -m apx.analyze --exp E --combine ...
E=$ROOT/a2/exp
if [ "$2" = apx.analyze ]; then echo "$2 ${*:5}" >> $ROOT/calls; case "$*" in *--third*) touch $E/a2_combined_with_third.json;; *) touch $E/a2_combined.json;; esac; exit 0; fi
s=$3; m=$5; echo "$s $m" >> $ROOT/calls; mkdir -p $E/$m
[ -f $ROOT/fail_${s}_$m ] && exit 1
[ -f $ROOT/once_${s}_$m ] && { rm $ROOT/once_${s}_$m; exit 1; }
[ -f $ROOT/rule_${s}_$m ] && { echo why > $E/$m/RULE_STOP; exit 1; }
[ -f $ROOT/time_${s}_$m ] && { echo why > $E/$m/TIME_STOP; exit 1; }
case $s in prep) touch $E/$m/DONE_predictions $E/$m/registration.json;; runs) touch $E/$m/DONE_runs;; analysis) touch $E/$m/DONE_analysis;; esac
exit 0
'''
A1 = '''#!/bin/bash
echo "A1" >> $ROOT/calls; [ -f $ROOT/r2-v65/a1a/A1A_READY ] && echo "A1-a WOULD START" >> $ROOT/calls
if [ -f $ROOT/a1_holds ]; then rm $ROOT/a1_holds; echo "2026 hold: waiting" >> $ROOT/r2-v64/pp/chain/chain.log; while [ ! -f $ROOT/r2-v64/pp/STOP ]; do sleep .1; done; echo stopped >> $ROOT/r2-v64/pp/chain/chain.log; fi
exit 0
'''


@pytest.fixture
def go(tmp_path):
    for d in ('a2/exp', 'a2/code/apx', 'r2-v64/pp/chain', 'r2-v65/a1a', 'models/Qwen3-4B-Instruct-2507', 'models/Olmo-3-7B-Instruct', 'models/Qwen3-8B-nothink'): (tmp_path / d).mkdir(parents=True)
    for m in (tmp_path / 'models').iterdir(): (m / 'config.json').write_text('{}')
    for f in ('a2/exp/SIGNED', 'a2/exp/A2.json', 'a2/code/apx/chain.py', 'r2-v65/a1a/A1A_READY'): (tmp_path / f).write_text('')
    (tmp_path / 'stub').write_text(STUB); (tmp_path / 'stub').chmod(0o755); (tmp_path / 'r2-v64/pp/v64_chain.sh').write_text(A1)

    def run(*files, repair=2, drop=(), later=None, models=('o7b', '8b')):
        for f in files: (tmp_path / f).write_text('')
        for f in drop: (tmp_path / f).unlink()
        env = dict(os.environ, A2_ROOT=str(tmp_path), ROOT=str(tmp_path), A2_PY=str(tmp_path / 'stub'), A2_TICK='1', A2_PATIENCE='1', A2_REPAIR=str(repair), A2_SECOND=models[0], A2_THIRD=models[1])
        if later: t = threading.Timer(1.5, later); t.start()
        subprocess.run(['bash', str(HERE / 'run/a2_queue.sh')], env=env, check=True, stdout=subprocess.DEVNULL, timeout=60)
        c = (tmp_path / 'calls').read_text().splitlines(); assert 'A1-a WOULD START' not in c and (not c or not (tmp_path / 'r2-v65/a1a/A1A_READY').exists()); return c
    run.root = tmp_path; return run


MAIN = ['prep 4b', 'prep o7b', 'runs 4b', 'runs o7b', 'analysis 4b', 'analysis o7b', 'apx.analyze --combine 4b o7b']
THIRD = ['prep 8b', 'runs 8b', 'analysis 8b', 'apx.analyze --combine 4b o7b --third 8b']
log = lambda go: (go.root / 'a2/exp/queue.log').read_text()


def test_order(go): assert go() == MAIN + ['A1'] + THIRD


@pytest.mark.parametrize('files, want', [
    ((), ['prep 4b', 'prep 8b', 'runs 4b', 'runs 8b', 'analysis 4b', 'analysis 8b', 'apx.analyze --combine 4b 8b', 'A1']),
    (('rule_prep_8b',), ['prep 4b', 'prep 8b', 'runs 4b', 'analysis 4b', 'A1']),
    (('fail_prep_8b',), ['prep 4b', 'prep 8b', 'runs 4b', 'prep 8b', 'analysis 4b', 'A1']),
    (('rule_prep_4b',), ['prep 4b', 'prep 8b', 'runs 8b', 'analysis 8b', 'A1'])])
def test_without_a_third_model(go, files, want):
    """nobody takes the place of a stopped second model, and the queue ends after item 2"""
    assert go(*files, models=('8b', '')) == want and 'there is no third model' in log(go) and not (go.root / 'a2/exp/a2_combined_with_third.json').exists()


def test_the_script_names_the_models_of_the_settings(go):
    """the defaults of the script are the registered choice, and each model has a directory"""
    import re
    sys.path.insert(0, str(HERE)); from apx.settings import MAIN as M, MODELS
    s = (HERE / 'run/a2_queue.sh').read_text(); assert re.search(r'^S2=\$\{A2_SECOND:-(\w+)\}; S3=\$\{A2_THIRD-(\w*)\}', s, re.M).groups() == (M[1], next((m for m in MODELS if m not in M), '')) and all(re.search(rf'\b{m}\) echo \$A/models/', s) for m in MODELS)


def test_second_model_stopped_by_a_rule(go): assert go('rule_prep_o7b') == ['prep 4b', 'prep o7b', 'prep 8b', 'runs 4b', 'runs 8b', 'analysis 4b', 'analysis 8b', 'apx.analyze --combine 4b 8b', 'A1']


def test_second_model_that_cannot_be_prepared(go):
    """rule R0: one more attempt when Qwen3-4B is over, then Qwen3-8B takes its place without anybody's help"""
    assert go('fail_prep_o7b') == ['prep 4b', 'prep o7b', 'runs 4b', 'prep o7b', 'prep 8b', 'runs 8b', 'analysis 4b', 'analysis 8b', 'apx.analyze --combine 4b 8b', 'A1'] and (go.root / 'a2/exp/o7b/RULE_STOP').read_text().startswith('R0')


def test_second_attempt_at_the_second_model_works(go): assert go('once_prep_o7b') == ['prep 4b', 'prep o7b', 'runs 4b', 'prep o7b'] + MAIN[3:] + ['A1'] + THIRD


def test_both_replacements_fail(go):
    """no second model at all: Qwen3-4B is analysed alone"""
    assert go('fail_prep_o7b', 'rule_prep_8b') == ['prep 4b', 'prep o7b', 'runs 4b', 'prep o7b', 'prep 8b', 'analysis 4b', 'A1']


def test_first_model_stopped_by_a_rule(go):
    """the second model goes on and is analysed alone; the third one is left to the clock"""
    assert go('rule_prep_4b') == ['prep 4b', 'prep o7b', 'runs o7b', 'analysis o7b', 'A1'] + THIRD[:3]


def test_out_of_time(go):
    """the budget is used up during the second model: no waiting for a repair, the first model is analysed"""
    c = go('time_runs_o7b', repair=50); assert c == MAIN[:4] + ['analysis 4b', 'A1'] + THIRD[:3] and 'waiting up to' not in log(go)


def test_repair_is_waited_for(go):
    fix = lambda: ((go.root / 'fail_prep_4b').unlink(), (go.root / 'a2/RETRY_A2').write_text(''))
    assert go('fail_prep_4b', repair=30, later=fix) == ['prep 4b', 'prep o7b', 'runs o7b', 'prep 4b', 'runs 4b'] + MAIN[4:] + ['A1'] + THIRD and 'RETRY_A2 seen' in log(go)


def test_without_a_repair_the_queue_goes_on(go):
    """no analysis of the first model while the second one may still be finished; after the last attempt it is given up"""
    c = go('fail_runs_o7b'); assert c == MAIN[:4] + ['A1', 'runs o7b', 'runs o7b', 'analysis 4b'] + THIRD[:3] and 'no repair' in log(go) and (go.root / 'a2/exp/o7b/UNFINISHED').exists()


def test_neither_the_first_nor_the_second_model_works(go):
    """a run of Qwen3-4B never finishes and the second model cannot be prepared: giving up the first one lets R0 act, and Qwen3-8B is analysed alone"""
    assert go('fail_runs_4b', 'fail_prep_o7b') == ['prep 4b', 'prep o7b', 'runs 4b', 'A1'] + ['prep o7b', 'runs 4b'] * 2 + ['prep o7b', 'prep o7b', 'prep 8b', 'runs 8b', 'analysis 8b'] and (go.root / 'a2/exp/4b/UNFINISHED').exists()


def test_only_one_queue_at_a_time(go):
    import fcntl
    with open(go.root / 'a2/exp/queue.lock', 'w') as h: fcntl.flock(h, fcntl.LOCK_EX); (go.root / 'calls').write_text(''); assert go() == [] and 'another queue is running' in log(go)
    assert go() == MAIN + ['A1'] + THIRD


def test_a_queue_script_that_is_not_the_registered_one_is_named(go):
    import hashlib
    go(); assert 'DIFFERS FROM THE REGISTERED' in log(go); (go.root / 'a2/exp/queue.log').unlink(); h = hashlib.sha256((HERE / 'run/a2_queue.sh').read_bytes()).hexdigest()
    (go.root / 'a2/exp/A2.json').write_text('{\n "code_sha256": {\n  "run/a2_queue.sh": "%s"\n }\n}' % h); (go.root / 'r2-v65/a1a/A1A_READY').write_text(''); go(); assert 'DIFFERS' not in log(go)


def test_not_signed(go): assert go(drop=['a2/exp/SIGNED']) == ['A1']


def test_hold(go): assert go('a2/HOLD_A2') == ['A1'] and 'HOLD_A2: prep 4b skipped' in log(go)


def test_a1_that_waits_for_a_decision_is_told_to_stop_and_started_again(go): assert go('a1_holds') == MAIN + ['A1', 'A1'] + THIRD
