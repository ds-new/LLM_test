"""The start script with stand-ins, alone and under the real queue of A2: order, skipping, faults, repair, one analysis, late signatures."""
import os, shutil, stat, subprocess, time
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parents[1]; SRC = HERE / 'run/a3_then_a1.sh'; QUEUE = next((p for p in (Path(os.environ.get('A2_CODE', '/home/claude/a2')) / 'run/a2_queue.sh', HERE.parents[1] / 'prereg_A2/code/run/a2_queue.sh') if p.is_file()), None)          # the registered queue of A2
PY = '''#!/bin/bash
# stands for python -m a3run.chain3 | apx.chain | apx.analyze
mod=$2; stage=$3; shift 3; while [ $# -gt 0 ]; do case $1 in --model) m=$2; shift 2;; --exp) e=$2; shift 2;; --suite) x=$2; shift 2;; --path) shift 2;; *) shift;; esac; done
if [ $mod = apx.analyze ]; then e=$(ls -d $ROOT/a2/exp); echo "a2 combined" >> $ROOT/calls; touch $e/a2_combined.json; exit 0; fi
if [ $mod = apx.chain ]; then
  echo "a2 $stage $m" >> $ROOT/calls; mkdir -p $e/$m
  case $stage in prep) touch $e/$m/registration.json $e/$m/DONE_predictions;; runs) [ -e $ROOT/a2_fault_$m ] && { rm $ROOT/a2_fault_$m; exit 1; }; touch $e/$m/DONE_runs;; analysis) touch $e/$m/a2_results.json $e/$m/DONE_analysis;; esac; exit 0
fi
[ $mod = a3run.chain3 ] || exit 9
echo "$stage ${m:-}" >> $ROOT/calls; [ -e $ROOT/slow ] && sleep 1
case $stage in
  predict) mkdir -p $e/$m; touch $e/$m/registration3.json;;
  runs) [ -e $e/$m/registration3.json ] || exit 3; [ -e $ROOT/broken ] && exit 1; [ -e $ROOT/stop_$m ] && { mkdir -p $e/$m; touch $e/$m/TIME_STOP; exit 1; }; n=5; [ -e $ROOT/fault_$m ] && { n=2; rm $ROOT/fault_$m; }; for s in 42 43 44 45 46; do [ $n -gt 0 ] || exit 1; [ -e $e/$m/DONE_both-$s ] || { touch $e/$m/DONE_both-$s; n=$((n-1)); }; done; touch $e/$m/DONE_runs;;
  analysis) [ -e $e/a3_results.json ] && exit 5; ls $e/*/DONE_both-* | wc -l > $e/a3_results.json;;
esac
'''


@pytest.fixture
def root(tmp_path):
    A = tmp_path; [(A / d).mkdir(parents=True) for d in ('a3/exp', 'a3/code/a3run', 'a2/exp/4b', 'a2/exp/g9b', 'a2/code/apx', 'r2-v64/pp', 'bin', *(f'models/{m}' for m in ('Qwen3-4B-Instruct-2507', 'GLM-4-9B-0414')))]
    for m in ('4b', 'g9b'): (A / f'a2/exp/{m}/DONE_runs').touch(); (A / f'a2/exp/{m}/registration.json').touch()
    (A / 'a3/code/a3run/chain3.py').touch(); (A / 'a3/exp/A3.json').write_text('{}'); p = A / 'bin/python'; p.write_text(PY); p.chmod(p.stat().st_mode | stat.S_IEXEC)
    (A / 'r2-v64/pp/v64_chain_a1.sh').write_text(f'echo a1 >> {A}/calls\n[ -e {A}/sign_late ] && touch {A}/a3/exp/SIGNED\nexit 0\n'); shutil.copy(SRC, A / 'r2-v64/pp/v64_chain.sh'); return A


def env(A, **k): return dict(os.environ, A2_ROOT=str(A), A2_PY=str(A / 'bin/python'), ROOT=str(A), A3_TICK='0.2', A2_TICK='0.2', A2_REPAIR='1', A2_THIRD='', **k)
def calls(A): c = A / 'calls'; return c.read_text().split('\n')[:-1] if c.exists() else []
def log(A): return (A / 'a3/exp/queue3.log').read_text()
def go(A, **k): r = subprocess.run(['bash', str(A / 'r2-v64/pp/v64_chain.sh')], env=env(A, **k), text=True, capture_output=True, timeout=60); return r.returncode, calls(A), log(A)
def until(f, s=20):
    t = time.time()
    while time.time() - t < s:
        if f(): return True
        time.sleep(.1)
    return False


ALL = ['predict 4b', 'runs 4b', 'predict g9b', 'runs g9b', 'analysis ']; sign = lambda A: (A / 'a3/exp/SIGNED').touch()


def test_order(root):
    sign(root); rc, c, _ = go(root); assert rc == 0 and c == ALL + ['a1'] and (root / 'a3/exp/a3_results.json').read_text().strip() == '10'
    rc, c, _ = go(root); assert c == ALL + ['a1', 'a1']          # a second start of the queue repeats only what is not finished


def test_unsigned(root): rc, c, l = go(root); assert rc == 0 and c == ['a1'] and 'not signed' in l and 'second process' not in l
def test_hold(root): sign(root); (root / 'a3/HOLD_A3').touch(); rc, c, l = go(root, A3_END=str(int(time.time()) + 2)); assert c == ['a1'] and 'HOLD_A3' in l and until(lambda: 'later: deadline' in log(root))
def test_script_that_differs_is_noted(root): sign(root); assert 'DIFFERS' in go(root)[2]


def test_a_signature_after_a_result_of_a2_does_not_count(root):
    for name in ('a2_combined.json', '4b/a2_results.json'):
        c = root / 'a2/exp' / name; c.write_text('{}'); os.utime(c, (1e9, 1e9)); sign(root); rc, k, l = go(root); assert k[-1] == 'a1' and 'predict 4b' not in k and 'signed after a result' in l; c.unlink()
    c = root / 'a2/exp/a2_combined.json'; c.write_text('{}'); os.utime(root / 'a3/exp/SIGNED', (time.time() - 100,) * 2); assert go(root)[1][-6:] == ALL + ['a1']          # signed before it: runs


def test_signed_while_a1_ran_but_before_a_result(root): (root / 'sign_late').touch(); rc, c, _ = go(root); assert c == ['a1'] + ALL
def test_fault_is_repaired_after_a1(root): sign(root); (root / 'fault_4b').touch(); rc, c, _ = go(root); assert c == ALL[:4] + ['a1', 'predict 4b', 'runs 4b', 'analysis '] and (root / 'a3/exp/a3_results.json').read_text().strip() == '10'


def test_one_model_given_up_in_a2(root):
    sign(root); (root / 'a2/exp/g9b/DONE_runs').unlink(); (root / 'a2/exp/g9b/UNFINISHED').touch(); rc, c, l = go(root); assert c == ['predict 4b', 'runs 4b', 'analysis ', 'a1'] and 'no third arm' in l and (root / 'a3/exp/a3_results.json').read_text().strip() == '5'


def test_out_of_time_is_final_and_analysed_at_once(root): sign(root); (root / 'stop_g9b').touch(); rc, c, _ = go(root); assert c == ALL + ['a1'] and (root / 'a3/exp/a3_results.json').read_text().strip() == '5'


def test_a_fault_that_stays_waits_for_a_repair(root):
    sign(root); (root / 'broken').touch(); rc, c, l = go(root); assert c == ALL[:4] + ['a1'] + ALL[:4] and 'second process' in l and until(lambda: 'waiting for' in log(root)); n = len(calls(root)); (root / 'broken').unlink(); (root / 'a3/RETRY_A3').touch()
    assert until(lambda: 'later: end' in log(root)) and calls(root)[n:] == ALL and not (root / 'a3/RETRY_A3').exists() and (root / 'a3/exp/a3_results.json').read_text().strip() == '10'


def test_two_starts_do_not_work_on_a3_together(root):
    sign(root); (root / 'slow').touch(); p = subprocess.Popen(['bash', str(root / 'r2-v64/pp/v64_chain.sh')], env=env(root), stdout=subprocess.DEVNULL); assert until(lambda: calls(root)); r = subprocess.run(['bash', str(root / 'r2-v64/pp/v64_chain.sh')], env=env(root), text=True, capture_output=True); assert 'another process works on A3' in r.stdout; p.wait(30); assert calls(root) == ALL + ['a1']


# ---------------------------------------------------------------- under the real queue of A2
def queue(root, **k): return subprocess.run(['bash', str(QUEUE)], env=env(root, **k), text=True, capture_output=True, timeout=90)
@pytest.fixture
def fresh(root):
    for m in ('4b', 'g9b'): [(root / f'a2/exp/{m}/{f}').unlink() for f in ('DONE_runs', 'registration.json')]; (root / 'models' / dict(b4='Qwen3-4B-Instruct-2507', g9b='GLM-4-9B-0414').get(m, 'Qwen3-4B-Instruct-2507') / 'config.json').write_text('{}')
    (root / 'a2/exp/SIGNED').touch(); (root / 'a2/exp/A2.json').write_text('{}'); (root / 'a2/code/apx/chain.py').touch(); sign(root); return root


A2 = ['a2 prep 4b', 'a2 prep g9b', 'a2 runs 4b', 'a2 runs g9b']; READ = ['a2 analysis 4b', 'a2 analysis g9b', 'a2 combined']


def test_queue_in_order(fresh): queue(fresh); assert calls(fresh) == A2 + READ + ALL + ['a1']


EXPORTER = Path(os.environ.get('A1_EXPORTER', '/home/claude/deploy63/k64/wbexport_a1.sh'))          # a helper of the server, not published
def a1_with_its_real_exporter(root):
    """A1 leaves this program running in the background; it lives as long as any process is called v64_chain.sh, and it inherits what is not closed"""
    p = root / 'r2-v64/pp'; (root / 'r2-runs64a1').mkdir(); (p / 'wbexport_a1.sh').write_text(EXPORTER.read_text().replace('/root/autodl-tmp', str(root)).replace('sleep 600', 'sleep .3')); (p / 'v64_chain_a1.sh').write_text(f'echo a1 >> {root}/calls\n(setsid bash {p}/wbexport_a1.sh < /dev/null > {p}/wandb-export.out 2>&1 &)\nsleep .5; exit 0\n')


def holders(root, name):
    out = []
    for p in Path('/proc').glob('[0-9]*'):
        try: out += [p.name for f in (p / 'fd').iterdir() if os.readlink(f) == str(root / name)]
        except OSError: pass
    return out


@pytest.mark.skipif(not EXPORTER.is_file(), reason='needs the exporter of A1')
def test_the_exporter_of_a1_does_not_keep_the_queue_locked(fresh):
    """GLM fails once, so A3 waits for the end of the queue, while the exporter of A1 waits for the end of everything called v64_chain.sh"""
    a1_with_its_real_exporter(fresh); (fresh / 'a2_fault_g9b').touch(); queue(fresh); assert until(lambda: 'later: end' in log(fresh)); assert calls(fresh) == A2 + ['a1', 'a2 runs g9b'] + READ + ALL and until(lambda: not holders(fresh, 'a2/exp/queue.lock'))


def test_the_queue_of_a2_can_be_started_again_while_a3_waits(fresh):
    """HOLD_A2 ends the queue early; A3 waits for it without holding its lock; the second start of the queue does everything in order, and the waiting process sees that nothing is left"""
    (fresh / 'a2/HOLD_A2').touch(); k = dict(A3_END=str(int(time.time()) + 60)); queue(fresh, **k); assert calls(fresh) == ['a1'] and until(lambda: 'waiting for' in log(fresh)); (fresh / 'a2/HOLD_A2').unlink(); r = queue(fresh, **k)
    assert 'another queue is running' not in r.stdout and calls(fresh) == ['a1'] + A2 + READ + ALL + ['a1'] and until(lambda: 'later: end' in log(fresh)) and (fresh / 'a3/exp/a3_results.json').read_text().strip() == '10'


def test_a_model_of_a2_that_fails_first_is_not_overtaken(fresh):
    """GLM fails: A1 fills the time, GLM is repeated and analysed, the queue ends, and only then A3 runs, for both models"""
    (fresh / 'a2_fault_g9b').touch(); queue(fresh); assert until(lambda: 'later: end' in log(fresh)); assert calls(fresh) == A2 + ['a1', 'a2 runs g9b'] + READ + ALL and 'A3 waits' in log(fresh)
