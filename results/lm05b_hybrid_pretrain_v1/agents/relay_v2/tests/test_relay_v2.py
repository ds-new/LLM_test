"""Unit tests of relay_v2's Python parts (run by the relay at both preflights; standard library + numpy + pyyaml).
LM05B_CODE (default /root/autodl-tmp/lm05b) is used, when it exists, to check the A_rep subset meta with the real
TokenSource; LM05B_V31_TREE, when set, to compare the R12 files with the code tree they patch."""
import json
import math
import os
import random
import re
import subprocess
import sys

import numpy as np
import pytest
import yaml

import ab_decide_v2 as D
import relay_lib as L

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = [0.80, 1.00, 0.90, 0.70, 1.10]


def write_arm(runs, arm, bpb, step=23289, extra_lines=()):
    d = os.path.join(runs, 'a800x2_ab_' + arm)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'metrics.jsonl'), 'w') as f:
        for l in extra_lines:
            f.write(l + '\n')
        f.write(json.dumps({'step': step, **{'val/%s/bpb' % k: v for k, v in zip(D.DOMS, bpb)}}) + '\n')


def write_dedup(dd, arm, value, docset='S1', step=23289, raw=None):
    p = os.path.join(dd, 'ab_%s_dedup.json' % arm)
    with open(p, 'w') as f:
        f.write(raw if raw is not None else json.dumps({'en_dedup_bpb': value, 'doc_set_sha256': docset, 'step': step}))


def sh(b, **kw):
    return [x + kw.get(n, 0.0) for x, n in zip(b, ('en', 'zh', 'code', 'math', 'wiki'))]


def run(tmp_path, arms, outcomes=None, dedup=None, raw=None):
    """arms: {arm: bpb list or None}; dedup: {arm: value}; outcomes default finished for every arm given."""
    runs, dd = str(tmp_path / 'runs'), str(tmp_path / 'dd')
    os.makedirs(runs, exist_ok=True)
    os.makedirs(dd, exist_ok=True)
    for a, b in arms.items():
        if b is not None:
            write_arm(runs, a, b)
    for a, v in (dedup or {}).items():
        write_dedup(dd, a, v)
    for a, t in (raw or {}).items():
        write_dedup(dd, a, None, raw=t)
    oc = {a: 'finished' for a in arms}
    oc.update(outcomes or {})
    return D.decide(list(arms), oc, runs, dd, 23289)


# ---------------------------------------------------------------- the decision rule
def test_normal_three_arms_no_repetition_cost_gives_A(tmp_path):
    d = run(tmp_path, {'A': BASE, 'B': sh(BASE, en=0.004), 'A_rep': sh(BASE, en=0.001)},
            dedup={'A': 0.900, 'B': 0.903, 'A_rep': 0.9015})
    assert d['choice'] == 'A' and d['action'] == 'anneal' and d['evidence'] == 'strong' and d['E_metric'] == 'en_dedup_bpb'
    assert d['differences']['A_rep-A']['E'] == pytest.approx(0.0015) and d['differences']['B-A']['en_web'] == pytest.approx(0.004)
    assert any(t['near_line'] for t in d['tests'] if t['test'].startswith('E(A_rep)'))  # 0.0015 is within 0.001 of 0.002


def test_repetition_costs_and_B_passes_gives_B(tmp_path):
    d = run(tmp_path, {'A': BASE, 'B': sh(BASE, en=0.004, zh=-0.003), 'A_rep': sh(BASE, en=0.006)},
            dedup={'A': 0.900, 'B': 0.904, 'A_rep': 0.906})
    assert d['choice'] == 'B' and d['evidence'] == 'weak' and d['flag'] == ''


def test_A_rep_best_everywhere_still_gives_A_or_B(tmp_path):
    # A_rep has the lowest E, M5 and every domain: it still cannot be chosen
    d = run(tmp_path, {'A': BASE, 'B': sh(BASE, en=0.002), 'A_rep': sh(BASE, en=-0.02, zh=-0.02, code=-0.02, math=-0.02, wiki=-0.02)},
            dedup={'A': 0.900, 'B': 0.902, 'A_rep': 0.880})
    assert d['choice'] == 'A' and d['action'] == 'anneal'


def test_repetition_costs_but_B_fails_a_guard_gives_A_flagged(tmp_path):
    d = run(tmp_path, {'A': BASE, 'B': sh(BASE, en=0.012), 'A_rep': sh(BASE, en=0.006)},
            dedup={'A': 0.900, 'B': 0.912, 'A_rep': 0.906})
    assert d['choice'] == 'A' and 'B fails' in d['flag'] and 'en_web(B)' in d['flag']
    d = run(tmp_path / 'm5', {'A': BASE, 'B': sh(BASE, zh=0.008, code=0.008), 'A_rep': BASE},
            dedup={'A': 0.900, 'B': 0.900, 'A_rep': 0.905})
    assert d['choice'] == 'A' and 'M5(B)' in d['flag']


def test_B_failed_is_skipped(tmp_path):
    d = run(tmp_path, {'A': BASE, 'B': None, 'A_rep': BASE}, outcomes={'B': 'failed'},
            dedup={'A': 0.900, 'A_rep': 0.9010})
    assert d['choice'] == 'A' and d['evidence'] == 'strong'
    d = run(tmp_path / 'x', {'A': BASE, 'B': None, 'A_rep': BASE}, outcomes={'B': 'failed'},
            dedup={'A': 0.900, 'A_rep': 0.905})
    assert d['choice'] == 'A' and 'B has no valid result' in d['flag']


def test_A_rep_failed_is_skipped(tmp_path):
    d = run(tmp_path, {'A': BASE, 'B': sh(BASE, en=-0.01), 'A_rep': None}, outcomes={'A_rep': 'failed'},
            dedup={'A': 0.900, 'B': 0.890})
    assert d['choice'] == 'A' and d['reason'].startswith('rule 1')


def test_A_failed_falls_back_to_rule_3(tmp_path):
    d = run(tmp_path, {'A': None, 'B': BASE, 'A_rep': BASE}, outcomes={'A': 'failed', 'B': 'skipped', 'A_rep': 'skipped'})
    assert d['choice'] == 'A' and d['action'] == 'anneal' and 'rule 3' in d['flag']


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -1.0])
def test_A_finished_with_non_finite_eval_stops_for_a_human(tmp_path, bad):
    d = run(tmp_path, {'A': sh(BASE, code=bad - 0.9 if bad == -1.0 else bad), 'B': BASE, 'A_rep': BASE},
            dedup={'A': 0.9, 'B': 0.9, 'A_rep': 0.9})
    assert d['action'] == 'stop_for_human' and d['choice'] is None


def test_A_finished_without_final_eval_stops_for_a_human(tmp_path):
    runs = tmp_path / 'runs'
    write_arm(str(runs), 'A', BASE, step=23200)          # eval only at another step
    d = run(tmp_path, {'A': None, 'B': BASE, 'A_rep': BASE})
    assert d['action'] == 'stop_for_human'


def test_nan_in_B_or_A_rep_is_skipped_and_nan_dedup_falls_back(tmp_path):
    d = run(tmp_path, {'A': BASE, 'B': sh(BASE, zh=float('nan')), 'A_rep': sh(BASE, en=0.006)},
            dedup={'A': 0.9, 'B': 0.89, 'A_rep': 0.906})
    assert d['choice'] == 'A' and not d['evals']['B']['valid']
    d = run(tmp_path / 'r', {'A': BASE, 'B': BASE, 'A_rep': sh(BASE, en=float('inf'))}, dedup={'A': 0.9, 'B': 0.9, 'A_rep': 0.9})
    assert d['choice'] == 'A' and d['reason'].startswith('rule 1')
    d = run(tmp_path / 'd', {'A': BASE, 'B': BASE, 'A_rep': sh(BASE, en=0.001)},
            raw={'A': '{"en_dedup_bpb": NaN, "doc_set_sha256": "S1"}', 'A_rep': '{"en_dedup_bpb": 0.95, "doc_set_sha256": "S1"}'})
    assert d['E_metric'] == 'val/en_web/bpb' and d['choice'] == 'A' and any('fell back' in f for f in d['flags'])


def test_unreadable_dedup_files_count_as_missing(tmp_path):
    for i, raw in enumerate(['[model] attention backend flash, GDN backend fla\n{"en_dedup_bpb": 0.9}\n', '0.9', '',
                             '{"en_dedup_bpb": "0.9", "doc_set_sha256": "S1"}', '{"en_dedup_bpb": 0.9}']):
        d = run(tmp_path / str(i), {'A': BASE, 'B': BASE, 'A_rep': BASE}, raw={'A': raw, 'A_rep': raw})
        assert d['E_metric'] == 'val/en_web/bpb' and d['choice'] in ('A', 'B'), raw


def test_dedup_document_sets_must_match(tmp_path):
    runs, dd = str(tmp_path / 'runs'), str(tmp_path / 'dd')
    os.makedirs(dd)
    for a in ('A', 'A_rep'):
        write_arm(runs, a, BASE)
    write_dedup(dd, 'A', 0.900, docset='S1')
    write_dedup(dd, 'A_rep', 0.950, docset='S2')        # a different subset: not comparable
    d = D.decide(['A', 'A_rep'], {'A': 'finished', 'A_rep': 'finished'}, runs, dd, 23289)
    assert d['E_metric'] == 'val/en_web/bpb' and d['choice'] == 'A' and d['evidence'] == 'strong'


def test_near_line_flags_every_threshold(tmp_path):
    d = run(tmp_path, {'A': BASE, 'B': sh(BASE, en=0.0095, zh=-0.004), 'A_rep': BASE},
            dedup={'A': 0.900, 'B': 0.905, 'A_rep': 0.9025})
    assert d['choice'] == 'B'
    near = ' '.join(d['near_line'])
    assert 'E(A_rep)-E(A)' in near and 'en_web(B)-en_web(A)' in near


def test_stale_records_at_other_steps_and_garbage_lines_are_ignored(tmp_path):
    runs = str(tmp_path / 'runs')
    write_arm(runs, 'A', BASE, extra_lines=['not json', json.dumps({'step': 23289, 'val/en_web/bpb': 0.1})])
    d = run(tmp_path, {'A': None, 'B': BASE, 'A_rep': BASE}, dedup={'A': 0.9, 'B': 0.9, 'A_rep': 0.9})
    assert d['evals']['A']['record']['en_web'] == 0.80 and d['choice'] == 'A'


def test_fuzz_choice_is_never_A_rep(tmp_path):
    rnd = random.Random(0)
    vals = [0.8, 0.9, 0.901, 0.903, 0.91, float('nan'), float('inf'), None]
    for i in range(300):
        arms, oc, ded = {}, {}, {}
        for a in ('A', 'B', 'A_rep'):
            if rnd.random() < 0.15:
                arms[a], oc[a] = None, rnd.choice(['failed', 'skipped', 'finished'])
                continue
            arms[a] = [x + rnd.uniform(-0.02, 0.02) if rnd.random() > 0.05 else rnd.choice([float('nan'), 0.0])
                       for x in BASE]
            v = rnd.choice(vals)
            if v is not None:
                ded[a] = v
        d = run(tmp_path / str(i), arms, outcomes=oc, dedup=ded)
        assert (d['action'], d['choice']) in (('anneal', 'A'), ('anneal', 'B'), ('stop_for_human', None))


def test_decision_cli_is_deterministic(tmp_path):
    runs, dd = tmp_path / 'runs', tmp_path / 'dd'
    os.makedirs(dd)
    for a, b in (('A', BASE), ('B', sh(BASE, en=0.003)), ('A_rep', sh(BASE, en=0.004))):
        write_arm(str(runs), a, b)
    for a, v in (('A', 0.9), ('B', 0.903), ('A_rep', 0.904)):
        write_dedup(str(dd), a, v)
    oc = tmp_path / 'oc.json'
    oc.write_text(json.dumps({'A': 'finished', 'B': 'finished', 'A_rep': 'finished'}))
    outs = []
    for k in range(2):
        o = tmp_path / ('d%d.json' % k)
        r = subprocess.run([sys.executable, os.path.join(HERE, 'ab_decide_v2.py'), '--outcomes', str(oc), '--runs', str(runs),
                            '--dedup-dir', str(dd), '--out', str(o)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        outs.append(o.read_text())
    assert outs[0] == outs[1] and json.loads(outs[0])['choice'] == 'B'


def test_clean32_is_descriptive_only(tmp_path):
    """Red team 18:20 item 12: the arms' bits/byte on the 32 clean documents are reported but never decide."""
    outs = []
    for k, c32 in enumerate(({'A': 0.86, 'B': 0.80, 'A_rep': 0.70}, {'A': 0.70, 'B': 0.99, 'A_rep': 0.86}, {})):
        runs, dd = str(tmp_path / str(k) / 'runs'), str(tmp_path / str(k) / 'dd')
        os.makedirs(dd)
        for a, b, e in (('A', BASE, 0.900), ('B', sh(BASE, en=0.004, zh=-0.003), 0.904), ('A_rep', sh(BASE, en=0.006), 0.906)):
            write_arm(runs, a, b)
            js = {'en_dedup_bpb': e, 'doc_set_sha256': 'S1', 'step': 23289}
            if a in c32:
                js['clean32'] = {'bpb': c32[a], 'docs': 32}
            write_dedup(dd, a, None, raw=json.dumps(js))
        d = D.decide(['A', 'B', 'A_rep'], {'A': 'finished', 'B': 'finished', 'A_rep': 'finished'}, runs, dd, 23289)
        assert d['descriptive']['clean32_bpb'] == {a: c32.get(a) for a in ('A', 'B', 'A_rep')}
        outs.append({k2: v for k2, v in d.items() if k2 not in ('descriptive', 'inputs')})
    assert outs[0] == outs[1] == outs[2] and outs[0]['choice'] == 'B'


def test_s1_drop_is_descriptive_only(tmp_path):
    """I1 (20:10 registration): arm A's drop on the 32 clean documents against step_00022889 is reported (and agrees
    with the relay's own reading, relay_lib clean32-drop) but never decides."""
    outs = []
    cases = ((0.8600, 1 - 0.8470 / 0.8600, False), (0.8550, 1 - 0.8470 / 0.8550, True), (None, None, None),
             ('garbage', None, None), ('step', None, None))                  # 1.51% and 0.94%
    for k, (s1, drop, below) in enumerate(cases):
        runs, dd = str(tmp_path / str(k) / 'runs'), str(tmp_path / str(k) / 'dd')
        os.makedirs(dd)
        for a, b, e, c in (('A', BASE, 0.900, 0.8470), ('B', sh(BASE, en=0.004, zh=-0.003), 0.904, 0.8480),
                           ('A_rep', sh(BASE, en=0.006), 0.906, 0.8475)):
            write_arm(runs, a, b)
            write_dedup(dd, a, None, raw=json.dumps({'en_dedup_bpb': e, 'doc_set_sha256': 'S1', 'step': 23289,
                                                     'clean32': {'bpb': c, 'docs': 32}}))
        p1 = os.path.join(dd, 's1_22889_dedup.json')
        if isinstance(s1, float):
            json.dump({'en_dedup_bpb': 0.95, 'doc_set_sha256': 'S1', 'step': 22889, 'clean32': {'bpb': s1, 'docs': 32}},
                      open(p1, 'w'))
        elif s1 == 'garbage':
            open(p1, 'w').write('[model] backend\n{"clean32": {"bpb": 0.86}}')
        elif s1 == 'step':              # scored at another step: not the branch point
            json.dump({'step': 23289, 'clean32': {'bpb': 0.86}}, open(p1, 'w'))
        d = D.decide(['A', 'B', 'A_rep'], {'A': 'finished', 'B': 'finished', 'A_rep': 'finished'}, runs, dd, 23289)
        de = d['descriptive']
        if drop is None:
            assert de['clean32_drop_rel_A'] is None and de['A_drop_below_1pct'] is None
        else:
            assert abs(de['clean32_drop_rel_A'] - drop) < 1e-12 and de['A_drop_below_1pct'] is below
            lr = L.clean32_drop(p1, os.path.join(dd, 'ab_A_dedup.json'))
            assert lr['available'] and abs(lr['drop_rel'] - de['clean32_drop_rel_A']) < 1e-12 and lr['below'] is below
        outs.append({k2: v for k2, v in d.items() if k2 not in ('descriptive', 'inputs')})
    assert all(o == outs[0] for o in outs) and outs[0]['choice'] == 'B'


def test_clean32_drop_records_the_warning(tmp_path):
    st, s1, a = str(tmp_path / 'st.json'), str(tmp_path / 's1.json'), str(tmp_path / 'a.json')
    lib = [sys.executable, os.path.join(HERE, 'relay_lib.py'), 'clean32-drop', '--s1', s1, '--arm', a, '--state', st]
    json.dump({'warnings': {'other': 'kept'}}, open(st, 'w'))
    json.dump({'step': 22889, 'clean32': {'bpb': 0.86}}, open(s1, 'w'))
    json.dump({'step': 23289, 'clean32': {'bpb': 0.8550}}, open(a, 'w'))
    r = subprocess.run(lib, capture_output=True, text=True)
    w = json.load(open(st))['warnings']
    assert r.returncode == 0 and 'BELOW' in r.stdout and w['other'] == 'kept'
    assert w['A_drop_below_1pct']['below'] is True and abs(w['A_drop_below_1pct']['drop_rel'] - (1 - 0.855 / 0.86)) < 1e-12
    json.dump({'step': 23289, 'clean32': {'bpb': 0.8400}}, open(a, 'w'))      # 2.3% drop: the warning goes away
    r = subprocess.run(lib, capture_output=True, text=True)
    d = json.load(open(st))
    assert 'not below' in r.stdout and 'A_drop_below_1pct' not in d['warnings'] and d['clean32_drop_A']['below'] is False
    os.remove(s1)                                                             # no score of step_00022889
    r = subprocess.run(lib, capture_output=True, text=True)
    d = json.load(open(st))
    assert 'unavailable' in r.stdout and d['warnings']['A_drop_unavailable']['available'] is False
    r = subprocess.run(lib + ['--why', 'arm A did not finish'], capture_output=True, text=True)
    assert json.load(open(st))['warnings']['A_drop_unavailable']['why'] == 'arm A did not finish'


def test_saving_only_while_a_tmp_is_fresh(tmp_path):
    """I2 a: a save in progress suspends the disk readings; a step_*.tmp left by a failed save does not."""
    import time
    rd = str(tmp_path)
    assert not L.saving(rd, 180)                                  # no ckpt directory yet
    t = tmp_path / 'ckpt' / 'step_00027500.tmp'
    t.mkdir(parents=True)
    (t / 'model.pt').write_bytes(b'x')
    assert L.saving(rd, 180)
    old = time.time() - 3600
    os.utime(t / 'model.pt', (old, old)); os.utime(t, (old, old))
    assert not L.saving(rd, 180)                                  # stale: readings go on
    (t / 'optim.pt').write_bytes(b'y')                            # a retry writes the same step again
    assert L.saving(rd, 180)
    os.utime(t / 'optim.pt', (old, old)); os.utime(t, (old, old))
    (tmp_path / 'ckpt' / 'step_00028000').mkdir()                 # a finished checkpoint is not a save
    assert not L.saving(rd, 180)
    r = subprocess.run([sys.executable, os.path.join(HERE, 'relay_lib.py'), 'saving', rd], capture_output=True)
    assert r.returncode == 1


def test_signals_respect_age_and_record():
    """I2 b (pure part of stop-training; nothing is signalled for real: the preflight runs these tests during stage 1)."""
    sent_to, done = [], []
    kill = sent_to.append
    w = [(11, '100', 75.0), (12, '100', 75.0), (13, '900', 20.0)]
    assert L.pick_and_signal(w, done, 60, True, kill) == [11, 12]                # 13 is too young for its handler
    assert L.pick_and_signal(w, done, 60, True, kill) == []                      # only new ones
    w2 = w[:2] + [(13, '900', 61.0), (11, '5000', 70.0)]                         # 13 grew up; pid 11 reused by a retry
    assert L.pick_and_signal(w2, done, 60, True, kill) == [13, 11]
    assert L.pick_and_signal(w2, done, 60, False, kill) == [11, 12, 13, 11]      # the gate's repeat signals everyone
    assert sent_to == [11, 12, 13, 11, 11, 12, 13, 11] and [11, '5000'] in done

    def boom(pid):
        raise ProcessLookupError(pid)
    assert L.pick_and_signal([(20, '1', 99.0)], [], 0, False, boom) == []


def test_avg_ckpts_uses_the_registered_steps(tmp_path):
    """M7: the relay's AVG_STEPS are the last 4 checkpoints of the anneal's grid, and every one must be there."""
    txt = open(os.path.join(HERE, 'relay_after_stage1_v2.sh')).read()
    steps = [int(x) for x in re.search(r'^AVG_STEPS="([\d ]+)"', txt, re.M).group(1).split()]
    assert steps == [27500, 28000, 28500, 28612]
    train = os.path.join(HERE, 'r12', 'a800x2_anneal.yaml')
    s1 = '/root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022889'
    assert L.save_grid(train, s1)[-5:] == [27000, 27500, 28000, 28500, 28612]
    run = str(tmp_path / 'an')
    dirs, probs = L.avg_ckpts(run, train, s1, steps, plan_only=True)
    assert not probs and dirs[0].endswith('ckpt/step_00027500')
    for x in steps:
        d = os.path.join(run, 'ckpt', 'step_%08d' % x)
        os.makedirs(d)
        for n in ('DONE', 'model.pt'):
            open(os.path.join(d, n), 'w').close()
        json.dump({'step': x}, open(os.path.join(d, 'meta.json'), 'w'))
    assert L.avg_ckpts(run, train, s1, steps) == (dirs, [])
    import shutil
    shutil.rmtree(dirs[0])                                        # retention dropped 27500 after a stop for disk space
    os.makedirs(os.path.join(run, 'ckpt', 'step_00028123'))
    _, probs = L.avg_ckpts(run, train, s1, steps)
    assert len(probs) == 1 and 'step_00027500' in probs[0]
    _, probs = L.avg_ckpts(run, train, s1, [28000, 28123, 28500, 28612])
    assert probs and 'not the last 4' in probs[0]
    r = subprocess.run([sys.executable, os.path.join(HERE, 'relay_lib.py'), 'avg-ckpts', '--run-dir', run, '--train',
                        train, '--s1', s1, '--steps'] + [str(x) for x in steps], capture_output=True, text=True)
    assert r.returncode == 1 and 'step_00027500' in r.stdout


def test_state_helpers_env_lock_append(tmp_path):
    """M1 env record (no secrets, no machine addresses), M2 lock holders, the capped signal list."""
    st = str(tmp_path / 'st.json')
    json.dump({}, open(st, 'w'))
    e = dict(os.environ, CUDA_VISIBLE_DEVICES='1', WANDB_API_KEY='k' * 8, SSH_CONNECTION='a b c d', HOSTNAME='h1',
             MASTER_ADDR='m1', OMP_NUM_THREADS='7')
    r = subprocess.run([sys.executable, os.path.join(HERE, 'relay_lib.py'), 'env-record', st, 'env'], env=e)
    rec = json.load(open(st))['env']
    assert r.returncode == 0 and rec['CUDA_VISIBLE_DEVICES'] == '1' and rec['OMP_NUM_THREADS'] == '7'
    assert all(rec[k] == '<not recorded>' for k in ('WANDB_API_KEY', 'SSH_CONNECTION', 'HOSTNAME', 'MASTER_ADDR'))
    lock = str(tmp_path / 'relay.lock')
    open(lock, 'w').close()
    p = subprocess.Popen(['bash', '-c', 'exec 9> "$1"; sleep 30', 'x', lock])
    try:
        import time
        for _ in range(50):
            r = subprocess.run([sys.executable, os.path.join(HERE, 'relay_lib.py'), 'lock-holders', lock],
                               capture_output=True, text=True)
            if r.stdout.strip():
                break
            time.sleep(0.1)
        assert r.stdout.split()[0] == str(p.pid)
        r = subprocess.run([sys.executable, os.path.join(HERE, 'relay_lib.py'), 'lock-holders', lock, '--exclude',
                            str(p.pid)], capture_output=True, text=True)
        assert r.stdout.strip() == ''
    finally:
        p.kill()
        p.wait()
    for i in range(5):
        subprocess.run([sys.executable, os.path.join(HERE, 'relay_lib.py'), 'append', st, 'runs.anneal.signals',
                        '--json', json.dumps({'i': i}), '--keep', '3'], check=True)
    assert json.load(open(st))['runs']['anneal']['signals'] == [{'i': 2}, {'i': 3}, {'i': 4}]


# ---------------------------------------------------------------- arm -> data
def test_data_of_never_gives_A_rep_to_the_anneal():
    assert L.data_of('arm', 'A_rep') == 'configs/data/anneal_ab_Arep.yaml'
    assert L.data_of('anneal', 'A') == 'configs/data/anneal_mix.yaml' and L.data_of('anneal', 'B').endswith('anneal_ab_B.yaml')
    with pytest.raises(AssertionError):
        L.data_of('anneal', 'A_rep')
    for x in ('C', '', 'a'):
        with pytest.raises(ValueError):
            L.data_of('anneal', x)
    r = subprocess.run([sys.executable, os.path.join(HERE, 'relay_lib.py'), 'data-of', 'anneal', 'A_rep'],
                       capture_output=True, text=True)
    assert r.returncode == 1 and 'probe' in r.stdout


# ---------------------------------------------------------------- settings (R9)
def env(**kw):
    base = dict(PATCH='v31', ZLOSS='1e-4', QK_GAIN_WD='0', ARMS='A,B,A_rep', MIN_FREE_GB='15', RUN_STOP_FREE_GB='6',
                STAGE1_LOG='/x/l.log',
                VENV='/x/venv', ENV_SH='/x/env.sh', DEDUP_TIMEOUT_MIN='45', SELECT_TIMEOUT_MIN='240',
                GPU_FREE_WAIT_MIN='30', TEST_TIMEOUT_MIN='30', WAIT_POLL_S='300', REP_TARGET_PASSES='1.6', APPLY_R12='1')
    base.update(kw)
    return base


def test_settings_compare_numbers_as_numbers():
    for z in ('1e-4', '0.0001', '1.0e-4', '1E-4'):
        assert L.check_settings(env(ZLOSS=z))[1] == ['z_loss=' + z]
    assert L.check_settings(env(ZLOSS='1e-5'))[1] == ['z_loss=1e-5', 'allow_config_change=true']
    assert L.check_settings(env(QK_GAIN_WD='0.1'))[1] == ['z_loss=1e-4', 'optim.qk_gain_wd=0.1']
    assert L.check_settings(env(QK_GAIN_WD='0.0'))[1] == ['z_loss=1e-4']
    for bad in (dict(ZLOSS='nan'), dict(ZLOSS='abc'), dict(ZLOSS='-1e-4'), dict(PATCH='v3'), dict(ARMS='A,B,C'),
                dict(ARMS='B,A_rep'), dict(ARMS='A,A'), dict(MIN_FREE_GB='x'), dict(REP_TARGET_PASSES='2.5'),
                dict(APPLY_R12='yes'), dict(ZLOSS=''), dict(RUN_STOP_FREE_GB='15'), dict(RUN_STOP_FREE_GB='0'),
                dict(RUN_STOP_FREE_GB='x'), dict(RUN_STOP_FREE_GB='')):
        with pytest.raises(ValueError):
            L.check_settings(env(**bad))


# ---------------------------------------------------------------- processes (R2)
def test_anchored_patterns():
    launchers = ['bash scripts/launch_stage1_v3.sh', '/bin/bash scripts/launch_stage1_v3.sh',
                 'bash /root/autodl-tmp/lm05b/scripts/launch_stage1_v3.sh']
    training = ['python -m torch.distributed.run --standalone --nproc_per_node=2 -m lm05b.train --model m',
                '/root/autodl-tmp/envs/lm05b/bin/python -u -m lm05b.train --model m --train t',
                'bash scripts/run_train.sh configs/model/main_hybrid_acap.yaml a b', 'torchrun --standalone x',
                'bash scripts/smoke_test.sh a b c', 'bash scripts/launch_stage1.sh']
    never = ["bash -c while pgrep -f \"lm05b\\.train\" > /dev/null; do sleep 1; done",
             'tail -f scripts/run_train.sh', 'watch -n 60 pgrep -f run_train.sh', 'vim scripts/launch_stage1_v3.sh',
             'python -m lm05b.tools.check_data --data a --train configs/train/a800x2_anneal.yaml',
             'python -m pytest -q tests/test_train_e2e.py', 'python3 relay_lib.py procs --kind launcher',
             'bash relay_after_stage1_v2.sh', 'bash relay_after_stage1.sh', 'grep lm05b.train x.log',
             'bash check_1820_chainD.sh', 'python3 eval_dedup_en.py --ckpt /r/a800x2_ab_A/ckpt/step_00023289',
             'sleep 300', 'less /root/autodl-tmp/logs/stage1_launch3.log']
    for c in launchers:
        assert L.match_kind(c, 'launcher') and L.match_kind(c, 'training'), c
    for c in training:
        assert L.match_kind(c, 'training') and not L.match_kind(c, 'launcher'), c
    assert L.match_kind(training[1], 'workers') and not L.match_kind(training[0], 'workers')
    for c in never:
        assert not any(L.match_kind(c, k) for k in ('launcher', 'training', 'workers')), c


def test_procs_finds_a_live_launcher_and_its_start_time(tmp_path):
    d = tmp_path / 'scripts'
    d.mkdir()
    (d / 'launch_stage1_v3.sh').write_text('sleep 30\n')
    p = subprocess.Popen(['bash', 'scripts/launch_stage1_v3.sh'], cwd=str(tmp_path))
    try:
        found = [x for x in L.proc_table() if x[0] == p.pid]
        assert found and L.match_kind(found[0][2], 'launcher') and found[0][1].isdigit()
    finally:
        p.kill()
        p.wait()


def test_procs_skips_a_zombie_launcher(tmp_path):
    """An exited launcher that nobody reaps (PID 1 of a container may not) keeps its /proc entry and start time."""
    import time
    d = tmp_path / 'scripts'
    d.mkdir()
    (d / 'launch_stage1_v3.sh').write_text('exit 0\n')
    p = subprocess.Popen(['bash', 'scripts/launch_stage1_v3.sh'], cwd=str(tmp_path))
    for _ in range(50):
        time.sleep(0.1)
        if open('/proc/%d/stat' % p.pid).read().rsplit(')', 1)[1].split()[0] == 'Z':
            break
    try:
        assert open('/proc/%d/stat' % p.pid).read().rsplit(')', 1)[1].split()[0] == 'Z'
        assert not [x for x in L.proc_table() if x[0] == p.pid]
        r = subprocess.run(['bash', '-c', 'source <(sed -n "/^proc_start()/,/^}/p" %s); proc_start %d; echo "rc=$?"'
                            % (os.path.join(HERE, 'relay_after_stage1_v2.sh'), p.pid)], capture_output=True, text=True)
        assert r.stdout.strip() == 'rc=1', r.stdout + r.stderr
    finally:
        p.wait()


def test_gpu_state_reads_a_stub_nvidia_smi(tmp_path):
    def stub(apps, mem, rc=0):
        s = tmp_path / 'nvidia-smi'
        s.write_text('#!/bin/bash\ncase "$1" in --query-compute-apps*) printf "%s" "' + apps + '";; '
                     '--query-gpu*) printf "%s" "' + mem + '";; esac\nexit ' + str(rc) + '\n')
        s.chmod(0o755)
        return str(s)
    assert L.gpu_state(stub('', '0, 3\n1, 3\n'))['busy'] is False
    assert L.gpu_state(stub('1234, 70000\n', '0, 3\n1, 3\n'))['busy'] is True
    assert L.gpu_state(stub('', '0, 71000\n1, 3\n'))['busy'] is True         # a container that lists no process
    assert L.gpu_state(stub('', '', 9))['busy'] is None
    assert L.gpu_state(str(tmp_path / 'absent'))['busy'] is None


# ---------------------------------------------------------------- log verdict (R9)
OK_LINE = '[train] config check: same model config and z_loss 0.0001 (source: x) as /r/step_00022889'


def test_log_verdict():
    assert L.log_verdict('', '1e-4') == 'pending'
    assert L.log_verdict('[run] attempt 0\n' + OK_LINE + '\n', '1e-4') == 'ok'
    ch = '[train] this launch changes what /r/step_00022889 was trained with:\n  {}\n[train] allow_config_change=true: continuing\n'
    assert L.log_verdict(ch.format("train.z_loss: 0.0001 -> 1e-05 (source: cfg)"), '1e-5') == 'ok'
    assert L.log_verdict(ch.format("train.z_loss: 0.0001 -> 1e-05 (source: cfg)"), '1e-4').startswith('bad:')
    assert L.log_verdict(ch.format("model.gdn_a_max: 620.0 -> 0.0"), '1e-5').startswith('bad:model.gdn_a_max')
    assert L.log_verdict(ch.format("train.z_loss: unknown for the source (no train_config) -> 1e-05"), '1e-5').startswith('bad:')
    two = ch.format("train.z_loss: 0.0001 -> 1e-05 (source: cfg)") + OK_LINE + '\n' + ch.format("model.d_ff: 3072 -> 4096")
    assert L.log_verdict(two, '1e-5').startswith('bad:model.d_ff')
    assert L.log_verdict('[default0]:' + OK_LINE, '1e-4') == 'ok'


# ---------------------------------------------------------------- A_rep subset meta (D2)
def make_slice(d, sizes, dtype='uint16'):
    os.makedirs(d, exist_ok=True)
    train = []
    for i, n in enumerate(sizes):
        f = 'train_%05d_000.bin' % i
        with open(os.path.join(d, f), 'wb') as fh:
            fh.truncate(n * np.dtype(dtype).itemsize)         # sparse: all zeros (separators) is fine here
        train.append({'file': f, 'n_tokens': n, 'n_docs': 1, 'n_bytes': 1})
    meta = {'dtype': dtype, 'vocab_size': 65536, 'sep_token_id': 0, 'train': train,
            'val': [{'file': 'val_00000.bin', 'n_tokens': 10, 'split': 'val'}], 'train_tokens': sum(sizes)}
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'))
    return meta


def test_rep_subset_size_passes_and_file(tmp_path):
    d = str(tmp_path / 'fineweb_edu_score4')
    sizes = [110_000_000, 95_000_000, 130_000_000, 120_000_000, 101_000_000, 115_000_000, 99_000_000, 112_000_000, 110_000_000]
    make_slice(d, sizes)
    sub, rec = L.rep_subset(d, 'meta_rep_sub.json', 0.30, 400, 1048576, 4096, 1.6, 1.3, 2.0)
    assert 63e6 <= sub['train_tokens'] <= 97e6 and sub['train_tokens'] == sum(e['n_tokens'] for e in sub['train'])
    assert 1.3 <= rec['expected_passes'] <= 2.0 and abs(rec['expected_passes'] - 1.6) < 0.001
    assert len(sub['train']) == 9 and all(e['n_tokens'] <= n for e, n in zip(sub['train'], sizes))
    assert all((e['n_tokens'] - 1) % 4096 == 0 for e in sub['train'])
    assert sub['sep_token_id'] == 0 and sub['vocab_size'] == 65536 and sub['val'] and sub['dtype'] == 'uint16'
    # check_data's view (train_tokens) matches: 0.30 x 4.19e8 / train_tokens
    assert abs(rec['check_data_epochs'] - 0.3 * 400 * 1048576 / sub['train_tokens']) < 1e-3
    r = lambda *x: subprocess.run([sys.executable, os.path.join(HERE, 'relay_lib.py'), 'rep-subset', '--src-dir', d, *x],
                                  capture_output=True, text=True)
    a = r()
    assert a.returncode == 0 and json.loads(a.stdout)['file'] == 'written'
    b = r('--check-only')
    assert b.returncode == 0 and json.loads(b.stdout)['file'] == 'unchanged'
    assert json.loads(a.stdout)['sha256_16'] == json.loads(b.stdout)['sha256_16']
    c = r('--target-passes', '1.5')                          # different content: never overwritten
    assert c.returncode == 1 and 'other content' in c.stdout
    with pytest.raises(ValueError):
        L.rep_subset(d, 'x.json', 0.30, 400, 1048576, 4096, 1.6, 1.7, 2.0)


def test_rep_subset_loads_with_the_real_token_source(tmp_path):
    code = os.environ.get('LM05B_CODE', '/root/autodl-tmp/lm05b')
    if not os.path.exists(os.path.join(code, 'lm05b', 'data', 'loader.py')):
        pytest.skip('no lm05b code at ' + code)
    sys.path.insert(0, code)
    from lm05b.data.loader import TokenSource
    from lm05b.tools.check_data import source_tokens
    d = str(tmp_path / 's')
    make_slice(d, [3_000_000, 2_500_000, 4_000_000])
    sub, rec = L.rep_subset(d, 'meta_rep_sub.json', 0.30, 20, 65536, 4096, 1.6, 1.3, 2.0)
    open(os.path.join(d, 'meta_rep_sub.json'), 'w').write(json.dumps(sub))
    ts = TokenSource('en_web_edu_hq_rep', os.path.join(d, 'meta_rep_sub.json'), 4096)
    assert ts.n_windows == rec['windows'] and source_tokens(os.path.join(d, 'meta_rep_sub.json')) == sub['train_tokens']
    assert ts.window(ts.n_windows - 1).shape == (4097,)


def test_gate_json(tmp_path):
    g = {'tokens': 4.2e8, 'max_epochs': 2.0, 'ok': True, 'rows': [
        {'source': 'en_web_edu_hq_rep', 'path': '/d/fineweb_edu_score4/meta_rep_sub.json', 'tokens_on_disk': 7.9e7, 'epochs': 1.6},
        {'source': 'wiki', 'path': '/d/wiki', 'tokens_on_disk': 2.1e9, 'epochs': 0.02}]}
    p = tmp_path / 'g.json'
    cli = lambda *x: subprocess.run([sys.executable, os.path.join(HERE, 'relay_lib.py'), 'gate-json', str(p), *x],
                                    capture_output=True, text=True).returncode
    p.write_text(json.dumps(g))
    assert cli('--probe-suffix', 'meta_rep_sub.json', '--min-epochs', '1.3') == 0
    g['rows'][0]['epochs'] = 1.2
    p.write_text(json.dumps(g))
    assert cli('--probe-suffix', 'meta_rep_sub.json', '--min-epochs', '1.3') == 1
    g['ok'] = False
    p.write_text(json.dumps(g))
    assert cli() == 1


# ---------------------------------------------------------------- reruns (R5)
def test_run_state(tmp_path):
    data = tmp_path / 'mix.yaml'
    data.write_text(yaml.safe_dump({'sources': [{'name': 'en', 'path': '/d/en', 'weight': 0.3},
                                                {'name': 'wiki', 'path': '/d/wiki', 'weight': 0.7}]}))
    rd = tmp_path / 'a800x2_ab_A'
    s1 = '/r/a800x2_s1/ckpt/step_00022889'
    st = lambda **kw: L.run_state('arm', str(rd), 23289, str(data), kw.get('z', '1e-4'), kw.get('q', '0'), s1,
                                  kw.get('log'))[0]
    assert st() == 4
    rd.mkdir()
    cfg = {'train': {'init_from': s1, 'z_loss': 1e-4, 'optim': {'qk_gain_wd': 0.0}},
           'data': {'sources': [{'name': 'en', 'path': '/d/en', 'weight': 0.3}, {'name': 'wiki', 'path': '/d/wiki', 'weight': 0.7}]}}
    (rd / 'config.json').write_text(json.dumps(cfg))
    assert st() == 3                                          # started, no final checkpoint
    ck = rd / 'ckpt' / 'step_00023289'
    ck.mkdir(parents=True)
    (ck / 'DONE').write_text('')
    (ck / 'model.pt').write_text('')
    assert st() == 3                                          # no final eval yet
    write_arm(str(tmp_path), 'A', BASE)
    assert st() == 0 and st(z='0.0001') == 0
    assert st(z='1e-5') == 1 and st(q='0.1') == 1
    lg = tmp_path / 'ab_A.log'
    lg.write_text('[run] exit status 1\n')
    assert st(log=str(lg)) == 1
    lg.write_text('[run] exit status 1\n[run] exit status 0 (finished)\n')
    assert st(log=str(lg)) == 0
    cfg['data']['sources'][0]['weight'] = 0.165
    (rd / 'config.json').write_text(json.dumps(cfg))
    assert st() == 1


# ---------------------------------------------------------------- deploy table, R12, configs
def test_deploy_table_equals_deploy_v31_sh():
    import deploy_v31_gated as G
    sh_path = os.path.join(HERE, '..', 'patch_v31', 'deploy_v31.sh')
    if not os.path.exists(sh_path):
        pytest.skip('no patch_v31/deploy_v31.sh next to relay_v2')
    txt = open(sh_path).read()
    rows = re.findall(r"\('([^']+)', '([0-9a-f]{16}|absent)', '([0-9a-f]{16}|absent)', '([0-9a-f]{16})'\)", txt)
    assert len(rows) == 9 and [tuple(r) for r in rows] == G.F


def test_r12_files_are_comment_only_and_without_the_residue():
    y = yaml.safe_load(open(os.path.join(HERE, 'r12', 'a800x2_anneal.yaml')))
    assert y['init_from'].endswith('step_00022889') and y['train_tokens'] == 6000000000 and y['keep_last_ckpts'] == 4
    for f in ('README.md', 'a800x2_anneal.yaml'):
        for line in open(os.path.join(HERE, 'r12', f)):
            s = line.lstrip('# ').strip()
            if 'a800x2_anneal.yaml' in s and 'run_train.sh' in s:
                assert 'AUTO_SHUTDOWN=0' in s and 'main_hybrid_acap.yaml' in s and 'z_loss=1e-4' in s, line
            if 'run_train.sh' in s:                               # M8: no copy-paste command powers the machine off
                assert 'AUTO_SHUTDOWN=1' not in line or line.lstrip().startswith('#') and 'never' in line, line
    tree = os.environ.get('LM05B_V31_TREE')
    if tree:
        old = yaml.safe_load(open(os.path.join(tree, 'configs', 'train', 'a800x2_anneal.yaml')))
        assert old == y


def test_relay_configs():
    arm = yaml.safe_load(open(os.path.join(HERE, 'configs', 'train', 'a800x2_anneal_ab_v2.yaml')))
    assert (arm['max_steps'], arm['eval_interval'], arm['ckpt_interval'], arm['diag_interval']) == (400, 100000, 100000, 23289)
    rep = yaml.safe_load(open(os.path.join(HERE, 'configs', 'data', 'anneal_ab_Arep.yaml')))
    b = yaml.safe_load(open(os.path.join(HERE, 'configs', 'data', 'anneal_ab_B.yaml')))
    assert rep['sources'][0]['path'].endswith('fineweb_edu_score4/meta_rep_sub.json') and rep['sources'][0]['weight'] == 0.30
    assert [s['name'] for s in rep['sources']][1:] == [s['name'] for s in b['sources']][1:] and rep['val'] == b['val']
    assert math.isclose(sum(s['weight'] for s in rep['sources']), 1.0) and rep['sources'][4]['name'] == 'wiki'
