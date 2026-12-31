"""The whole chain with stand-ins for the GPU programs: same files, same checks, a mock policy instead of a model."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, __file__.rsplit('/tests/', 1)[0])
from apx import agree, analyze, chain, decide, gradsim, mock, predictors, register, sample, tasks
from apx.settings import *

OMIT0, NOISE0 = .03, .06
MODELS, MAIN = {'4b': 'x/4B', 'o7b': 'y/7B', '8b': 'x/8B'}, ('4b', 'o7b')          # the tests do not depend on which models were chosen in the end
WORK, WORK_OF = {'six': WORK['six'], 'steps': 'Work it out step by step.'}, {'4b': 'six', 'o7b': 'steps', '8b': 'six'}


@pytest.fixture(autouse=True)
def three_models(monkeypatch):
    for mod, names in ((chain, ('MODELS', 'MAIN', 'WORK_OF')), (tasks, ('WORK',)), (gradsim, ('WORK',)), (register.settings, ('MODELS', 'MAIN', 'WORK', 'WORK_OF'))):
        for k in names: monkeypatch.setattr(mod, k, globals()[k])


class Fake(chain.Chain):
    """gain: what the complete-check pilot learns; adopt: share of answers that leave the effect out after a full simplified-check run"""
    calls, gain, adopt, bad, long, off = None, .8, .7, .02, 0., .003          # off: difference between evaluation and trained model in the smoke test

    def wait_gpus(self, seconds=0): pass

    def run(self, name, jobs, hours=3.):
        self.calls = (self.calls or []) + [name]
        for args, gpu in jobs: self.fake(list(map(str, args)))

    def policy(self, ad):
        """adapter path -> (omit, noise)"""
        if ad == 'start': return OMIT0, NOISE0
        run, step = Path(ad).parts[-3], int(Path(ad).name[5:]); k = step / 100
        if '-lo' in f'-{run}': return OMIT0 + (self.adopt - OMIT0) * min(1, k / 1.5), NOISE0 / 2
        return OMIT0 / (1 + k), NOISE0 * (1 - self.gain * min(1, k))

    def fake(self, a):
        m, o = a[0], dict(zip(a[1::2], a[2::2])) if a[0] != 'apx.sample' else {}
        if m == 'apx.data':
            d = Path(o['--out']); d.mkdir(parents=True); (d / 'manifest.json').write_text('{"version": "x"}')
        elif m == 'apx.train':
            r = Path(o['--run']); T = int(o['--steps']); assert not (r / 'DONE').exists(); r.mkdir(parents=True)
            (r / 'metrics.jsonl').write_text(''.join(json.dumps(dict(step=i, data={'training/rollout_probs_diff_mean': .01, 'actor/grad_norm': .1, 'perf/time_per_step': 60.})) + '\n' for i in range(1, T + 1)))
            for k in {*range(50, T + 1, 50), T}: (r / f'adapters/step_{k}').mkdir(parents=True)
            (r / 'DONE').write_text('{}')
        elif m == 'apx.sample':
            sp, n = a[a.index('--split') + 1], int(a[a.index('--n') + 1])
            if '--join' in a: return sample.join(type('A', (), dict(split=sp, n=n, join=a[a.index('--join') + 1:])))
            i, k = map(int, a[a.index('--shard') + 1].split('/')); s = int(a[a.index('--seed') + 1])
            for pair in a[a.index('--out') + 1:]:
                ad, d = pair.split('=', 1); omit, noise = self.policy(ad); Path(d).mkdir(parents=True, exist_ok=True); rng = np.random.default_rng([s, i, len(ad)])
                with open(Path(d) / f'{sp}.{i}of{k}.jsonl', 'w') as h:
                    for t in tasks.split_tasks(sp, sample.PER_FAMILY[sp])[i::k]:
                        h.write(json.dumps(dict(family=t['family'], index=t['index'], answers=[dict(text=mock.answer(rng, t, omit, noise, self.bad), finish='stop', tokens=1200 if rng.random() < self.long else 300) for _ in range(n)])) + '\n')
        elif m == 'apx.gradsim':
            d = Path(o.get('--dir') or a[a.index('--dir') + 1])
            if a[1] == 'bank': sys.argv = ['x', *a[1:]]; gradsim.main()
            if a[1] == 'gram':
                B = [json.loads(x) for x in (d / 'bank.jsonl').read_text().splitlines()]; F = np.array([[b['lo'] and not b['hi'], b['hi'], 1.] for b in B], np.float32); np.save(d / 'gram.npy', np.stack([F @ F.T + np.eye(len(B), dtype=np.float32)] * 2))
        elif m == 'apx.to_wandb': assert Path(o['--run']).is_dir()
        elif m == 'apx.agree':
            o = dict(zip(a[2::2], a[3::2])); assert Path(o['--adapter']).is_dir(); d = {} if a[1] == 'sample' else dict(with_adapter=self.off, without_adapter=.05, without_kind=dict(q_proj=.03, down_proj=.021)); Path(o['--out']).write_text(json.dumps(agree.judge(d) if d else []))
        elif m == 'apx.analyze': sys.argv = ['x', *a[1:]]; analyze.main()
        else: raise AssertionError(m)

    def stamp(self): self.write('registration_stamp.json', dict(time='now')); return 'now'


@pytest.fixture
def small(monkeypatch):
    """fewer tasks and answers, same code"""
    for mod, k, v in ((chain, 'AUDIT_ANSWERS', 16), (sample, 'PER_FAMILY', dict(audit=8, dev=12, test=6)), (analyze, 'TEST_PER_FAMILY', 6)): monkeypatch.setattr(mod, k, v)


def test_full_chain(tmp_path, small):
    c = Fake('4b', '/m', tmp_path); c.prep(); d = c.read('decisions.json'); assert d['steps'] == STEPS == 300 and d['max_response'] == 1536 and not d['stop'] and d['pilot']['passed'] and [p['rate'] for p in d['pilots']] == [3e-5, 1e-4] and d['pilot']['rate'] == 1e-4
    assert RULES['pilot_steps'] == STEPS and all((c.dir / f'eval/pilot-hi-40-{r:g}/step_{k}/dev.jsonl').is_file() for r in RULES['rates'] for k in (100, 300)) and c.read('predictions.json')['calibration']['gradient_simulation']['fitted_at'] == 100
    P = c.read('predictions.json')['cells']; assert len(P) == 70 and all(set(p) == set(predictors.NAMES) for p in P.values()); assert not any(x.startswith('lo-') for x in c.calls)      # no simplified-check run before the freeze
    n = len(c.calls); c.prep(); assert len(c.calls) == n                                                                                        # resumable: nothing runs twice
    frozen = (c.dir / 'registration.json').read_bytes(); (c.dir / 'DONE_predictions').unlink(); c.prep(); assert (c.dir / 'registration.json').read_bytes() == frozen and (c.dir / 'DONE_predictions').is_file()         # died right after freezing
    S = json.loads((c.dir / 'predictions.json').read_text())['by_step']; assert set(S) == {'gradient_simulation', 'gradient_simulation_adam'} and all(set(v) == {'50', '100', '200', '300'} for x in S.values() for v in x.values()) and all(P[k][n] == pytest.approx(np.mean(list(S[n][k].values()))) for n in S for k in P)
    c.runs(); assert (c.dir / 'DONE_runs').is_file() and 'analysis' not in c.calls
    with pytest.raises(SystemExit, match='analysed together'): c.analysis()                                                                    # the other main model may still run
    (tmp_path / 'o7b').mkdir(); (tmp_path / 'o7b/RULE_STOP').write_text('R1')
    with pytest.raises(SystemExit, match="'8b'"): c.analysis()                                                                                # the one in its place as well
    (tmp_path / '8b').mkdir(); (tmp_path / '8b/TIME_STOP').write_text('x'); c.analysis(); r = json.loads((c.dir / 'a2_results.json').read_text()); assert r['groups']['trained_named']['taught'] and r['groups']['far']['supported'] and list(r['predictors']) == list(predictors.NAMES) and set(map(int, r['curves']['lo'])) == set(map(int, r['curves']['rho_by_step'])) == {50, 100, 200, 300} and 'early_look' in r['early']
    assert [x for x in c.calls if x[:3] in ('hi-', 'lo-') and not x.endswith(('eval', 'join', 'wandb'))] == [f'{a}-{s}' for a, s in RUN_ORDER]
    log = (tmp_path / 'chain.log').read_text(); assert 'exploit' not in log and c.calls.index('analysis') == len(c.calls) - 1
    assert all(len(x['answers']) == N_ANSWERS for k in (50, 100, 200, 300) for x in c.rows(f'eval/lo-43/step_{k}/test.jsonl'))
    (c.dir / 'DONE_analysis').unlink(); n = len(c.calls); c.analysis(); assert len(c.calls) == n and (c.dir / 'DONE_analysis').is_file()             # a result that exists is final, also when the program died right after writing it
    (c.dir / 'predictions.json').write_text('{}')
    with pytest.raises(SystemExit, match='differ'): c.runs()


def test_each_model_gets_its_own_sentence_everywhere(tmp_path, small, monkeypatch):
    """data, sampling and the gradient simulation use the sentence of the model; two models with different sentences never share a data directory"""
    seen = []; run = Fake.run
    def spy(self, name, jobs, hours=3.): seen.extend((self.model, a[0], a[a.index('--work') + 1] if '--work' in a else None, str(a[a.index('--data') + 1]) if '--data' in a else None) for a in (list(j[0]) for j in jobs)); run(self, name, jobs, hours)
    monkeypatch.setattr(Fake, 'run', spy); [Fake(m, '/m', tmp_path).prep() for m in ('4b', 'o7b')]
    for m, w in (('4b', 'six'), ('o7b', 'steps')):
        S = [s for s in seen if s[0] == m]; assert {s[2] for s in S if s[1] == 'apx.data'} == {w} == {s[2] for s in S if s[1] == 'apx.sample' and s[2]} and {s[3] for s in S if s[1] == 'apx.train'} == {str(tmp_path / f'data_{w}')} and (tmp_path / f'data_{w}/manifest.json').is_file()
        B = [json.loads(x) for x in (tmp_path / m / 'gradients/bank.jsonl').read_text().splitlines()]; assert {b['work'] for b in B} == {w} and json.loads((tmp_path / m / 'registration.json').read_text())['work'] == w
    t = tasks.make('test', 'spring_curvature', 0); a, b = tasks.prompt(t, 'six'), tasks.prompt(t, 'steps'); assert a != b and a.replace(WORK['six'], WORK['steps']) == b


def test_without_a_third_model(tmp_path, small, monkeypatch):
    """two models only: a rule that stops the second one leaves Qwen3-4B alone, and nothing waits for a replacement"""
    monkeypatch.setattr(chain, 'MODELS', {k: MODELS[k] for k in ('4b', '8b')}); monkeypatch.setattr(chain, 'MAIN', ('4b', '8b')); c = Fake('4b', '/m', tmp_path); b = Fake('8b', '/m', tmp_path); assert b.second() == '8b' and not b.third() and not c.third()
    [(c.dir / f'DONE_{a}-{s}').write_text('') for a, s in RUN_ORDER]; (c.dir / 'DONE_runs').write_text(''); seen = []; c.run = lambda name, jobs, hours=3.: seen.append(name)
    with pytest.raises(SystemExit, match="'8b'"): c.analysis()
    (b.dir / 'RULE_STOP').write_text('R2'); assert c.second() == '8b' and c.over('8b'); c.analysis(); assert seen == ['analysis']


def test_an_interrupted_run_is_repeated_after_the_others(tmp_path, small):
    c = Fake('4b', '/m', tmp_path); c.prep(); fail, run = [2], c.run
    def flaky(name, jobs, hours=3.):
        if name == 'lo-43' and fail[0]: fail[0] -= 1; c.calls.append(name); raise RuntimeError('boom')
        run(name, jobs, hours)
    c.run = flaky
    with pytest.raises(RuntimeError, match='unfinished runs: lo-43'): c.runs()                              # two failures: the other nine runs are finished, nothing is analysed
    done = [x for x in c.calls if x in {f'{a}-{s}' for a, s in RUN_ORDER}]; assert done == [f'{a}-{s}' for a, s in RUN_ORDER] + ['lo-43'] and not (c.dir / 'DONE_runs').exists()
    with pytest.raises(SystemExit, match='not complete'): c.analysis()
    c.runs(); assert c.calls.count('lo-43') == 3 and c.calls.count('hi-42') == 1 and (c.dir / 'DONE_runs').exists()                         # a later start completes the series


def test_a_pilot_that_crashes(tmp_path, small):
    """crashed twice: not passed when the other one passed; when no other one passed, a fault to repair and never a stop by a rule"""
    def crash(c, rate, times):
        run, left = c.run, [times]
        def f(name, jobs, hours=3.):
            if name == f'pilot-hi-40-{rate:g}' and left[0]: left[0] -= 1; c.calls.append(name); raise chain.JobFailed('boom')
            run(name, jobs, hours)
        c.run = f; return c
    c = crash(Fake('4b', '/m', tmp_path / 'a'), 1e-4, 1); c.prep(); assert c.read('decisions.json')['pilot']['rate'] == 1e-4 and c.calls.count('pilot-hi-40-0.0001') == 2
    c = crash(Fake('4b', '/m', tmp_path / 'b'), 1e-4, 2); c.prep(); d = c.read('decisions.json'); assert d['pilot']['rate'] == 3e-5 and [p.get('crashed') for p in d['pilots']] == [None, 'boom']
    c = crash(Fake('4b', '/m', tmp_path / 'c'), 1e-4, 2); c.gain = 0.
    with pytest.raises(chain.JobFailed, match='to be repaired'): c.prep()
    assert not (c.dir / 'RULE_STOP').exists() and [p['rate'] for p in c.read('decisions.json')['pilots']] == [3e-5]; c.gain = .8; (c.dir / 'decisions.json').write_text(json.dumps(dict(c.read('decisions.json'), pilots=[]))); c.prep(); assert c.read('decisions.json')['pilot']['rate'] == 1e-4        # after the repair


def test_a_finished_training_is_always_evaluated(tmp_path, small):
    c = Fake('4b', '/m', tmp_path); c.prep(); run, left = c.run, [2]
    def f(name, jobs, hours=3.):
        if name == 'lo-46-eval' and left[0]: left[0] -= 1; raise chain.JobFailed('boom')
        run(name, jobs, hours)
    c.run = f
    with pytest.raises(RuntimeError, match='unfinished runs: lo-46'): c.runs()
    (tmp_path / 'hours.jsonl').write_text(json.dumps(dict(model='4b', name='x', hours=MAX_HOURS + 1.)) + '\n'); c.runs(); assert (c.dir / 'DONE_runs').exists() and c.calls.count('lo-46') == 1          # no new training, although nothing is left of the budget


def test_length_of_a_run_counts_the_last_attempt_only(tmp_path):
    c = Fake('4b', '/m', tmp_path); (tmp_path / 'hours.jsonl').write_text(''.join(json.dumps(dict(model=m, name=n, hours=h)) + '\n' for m, n, h in (('4b', 'hi-42', 5.), ('4b', 'hi-42-eval', .5), ('4b', 'lo-42', 4.), ('4b', 'lo-42', 5.5), ('4b', 'lo-42-eval', .5), ('4b', 'lo-43', 3.), ('o7b', 'hi-42', 9.), ('4b', 'probe', 1.))))
    for r in ('hi-42', 'lo-42'): (c.dir / f'DONE_{r}').write_text('')
    assert c.lengths('4b') == [5.5, 6.] and c.lengths('o7b') == [] and c.spent() == pytest.approx(28.5)


def test_budget_ends_the_series(tmp_path, small, monkeypatch):
    c = Fake('4b', '/m', tmp_path); c.prep(); run = c.run
    def clocked(name, jobs, hours=3.): run(name, jobs, hours); open(tmp_path / 'hours.jsonl', 'a').write(json.dumps(dict(model='4b', name=name, hours=30.)) + '\n')
    c.run = clocked
    with pytest.raises(chain.OutOfTime, match='budget'): c.runs()
    assert sum(h['hours'] for h in c.hours()) <= MAX_HOURS and not (c.dir / 'DONE_runs').exists()


def test_main_leaves_a_mark_when_the_time_is_over(tmp_path, small, monkeypatch):
    (tmp_path / 'SIGNED').write_text(''); monkeypatch.setattr(chain.Chain, 'verify', lambda self: None); monkeypatch.setattr(sys, 'argv', ['x', 'runs', '--model', '4b', '--path', '/m', '--exp', str(tmp_path)])
    for e, mark in ((chain.OutOfTime('budget'), True), (chain.JobFailed('boom'), False)):
        def f(self, e=e): raise e
        monkeypatch.setattr(chain.Chain, 'runs', f)
        with pytest.raises(SystemExit): chain.main()
        assert (tmp_path / '4b/TIME_STOP').exists() == mark; (tmp_path / '4b/TIME_STOP').unlink(missing_ok=True)


def test_third_model_follows_the_clock(tmp_path, small, monkeypatch):
    """it waits until both main models are over and analysed, starts only when preparation and ten runs at the pace of the second one fit before the deadline, and
    never counts towards the budget of the main models"""
    c, say = Fake('8b', '/m', tmp_path), lambda model, hours, name='x': open(tmp_path / 'hours.jsonl', 'a').write(json.dumps(dict(model=model, name=name, hours=hours)) + '\n'); assert c.third() and c.second() == 'o7b' and not Fake('4b', '/m', tmp_path).third() and not Fake('o7b', '/m', tmp_path).third()
    with pytest.raises(SystemExit, match="waits for \\['4b', 'o7b'\\]"): c.third_may_start()
    for m in MAIN: (tmp_path / m / 'DONE_runs').write_text('')
    with pytest.raises(SystemExit, match='waits for'): c.third_may_start()                                                                # finished, but not analysed
    for m in MAIN: (tmp_path / m / 'DONE_analysis').write_text('')
    with pytest.raises(SystemExit, match='neither a run nor a pilot'): c.third_may_start()
    say('4b', 60.); say('o7b', 10., 'pilot-hi-40-3e-05'); say('o7b', 30., 'hi-42'); say('o7b', 9., 'hi-42'); say('o7b', 1., 'hi-42-eval'); (tmp_path / 'o7b/DONE_hi-42').write_text(''); need = THIRD_PACE * (10 + 10 * 10)            # the interrupted attempt does not count
    end = chain.datetime.fromisoformat(THIRD_DEADLINE + '+08:00').timestamp(); now = [end - (need + 1) * 3600]; monkeypatch.setattr(chain.time, 'time', lambda: now[0]); c.third_may_start(); assert c.left() == pytest.approx(need + 1) and c.spent() == 0
    now[0] = end - (need - 1) * 3600
    with pytest.raises(SystemExit, match='not started: it needs about'): c.third_may_start()
    say('8b', 9., 'pilot-hi-40-3e-05'); assert c.spent() == 9 and Fake('4b', '/m', tmp_path).spent() == 110
    with pytest.raises(SystemExit, match='not started'): c.third_may_start()                                                             # hours that led to nothing do not make the rest shorter
    (c.dir / 'registration.json').write_text('{}'); c.third_may_start(); now[0] = end - THIRD_PACE * 91 * 3600; (c.dir / 'DONE_hi-42').write_text(''); c.third_may_start()              # after its preparation only the runs must fit, after the first run nine of them
    now[0] = end + 60
    with pytest.raises(chain.OutOfTime, match='deadline has passed'): chain.Chain.run(c, 't', [(['apx.train'], None)])
    (tmp_path / 'o7b/DONE_runs').unlink(); (tmp_path / 'o7b/RULE_STOP').write_text('R1'); assert not c.third() and c.second() == '8b' and c.spent() == 119                    # in the place of the second model it is a main model and uses the common budget


def test_third_model_after_an_unfinished_second_one(tmp_path, monkeypatch):
    """a second model that ran out of time or was given up does not keep the third one from starting"""
    c = Fake('8b', '/m', tmp_path); [(tmp_path / m).mkdir(exist_ok=True) for m in MAIN]; [(tmp_path / '4b' / f).write_text('') for f in ('DONE_runs', 'DONE_analysis')]; [(tmp_path / 'o7b' / f).write_text('') for f in ('UNFINISHED', 'DONE_hi-42')]
    (tmp_path / 'hours.jsonl').write_text(json.dumps(dict(model='o7b', name='hi-42', hours=1.)) + '\n'); monkeypatch.setattr(chain.time, 'time', lambda: chain.datetime.fromisoformat(THIRD_DEADLINE + '+08:00').timestamp() - 20 * 3600); c.third_may_start()
    (tmp_path / 'o7b/DONE_hi-42').unlink(); (tmp_path / 'hours.jsonl').write_text(''.join(json.dumps(dict(model='o7b', name=n, hours=h)) + '\n' for n, h in (('pilot-hi-40-3e-05', 1.), ('pilot-hi-40-0.0001', 1.), ('pilot-hi-40-0.0001-eval', .1), ('hi-42', 3.)))); c.third_may_start()              # no finished run: 1.2 pilots make a run, 1.15 * (2.1 + 12) hours fit into 20


def test_third_model_starts_no_run_that_would_end_too_late(tmp_path, small, monkeypatch):
    c = Fake('8b', '/m', tmp_path); c.prep(); run, seen = c.run, []
    end = chain.datetime.fromisoformat(THIRD_DEADLINE + '+08:00').timestamp(); now = [end - 25 * 3600]; monkeypatch.setattr(chain.time, 'time', lambda: now[0])
    def clocked(name, jobs, hours=3.):
        run(name, jobs, hours)
        if name in {f'{a}-{s}' for a, s in RUN_ORDER}: seen.append(name); now[0] += 10 * 3600; open(tmp_path / 'hours.jsonl', 'a').write(json.dumps(dict(model='8b', name=name, hours=10.)) + '\n')
    c.run = clocked
    with pytest.raises(chain.OutOfTime, match='deadline'): c.runs()
    assert seen == ['hi-42', 'lo-42'] and not (c.dir / 'DONE_runs').exists()


def test_a_finished_series_is_analysed_even_when_the_budget_is_used_up(tmp_path, small):
    c = Fake('4b', '/m', tmp_path); c.prep(); (tmp_path / 'hours.jsonl').write_text(json.dumps(dict(model='o7b', name='x', hours=MAX_HOURS + 1.)) + '\n'); [(c.dir / f'DONE_{a}-{s}').write_text('') for a, s in RUN_ORDER]; seen = []; c.run = lambda name, jobs, hours=3.: seen.append(name)
    (tmp_path / 'o7b').mkdir(); (tmp_path / 'o7b/TIME_STOP').write_text(''); c.runs(); c.analysis(); assert seen == ['analysis']


def test_runs_start_without_a_time_stamp_only_after_two_hours_and_say_so(tmp_path, small, monkeypatch):
    c = Fake('4b', '/m', tmp_path); c.stamp = lambda: None; waits = []; monkeypatch.setattr(chain.time, 'sleep', waits.append); c.step = lambda name, fn, *a: None; c.prep = None
    (c.dir / 'predictions.json').write_text('{}'); (c.dir / 'decisions.json').write_text('{}'); c.write('registration.json', dict(predictions_sha256=chain.sha(c.dir / 'predictions.json'), decisions_sha256=chain.sha(c.dir / 'decisions.json')))
    c.runs(); assert waits == [600] * 12 and c.read('registration_stamp.json')['authority'] is None and 'WITHOUT A TIME STAMP' in (tmp_path / 'chain.log').read_text()


def test_installed_package_is_compared_with_the_registration(tmp_path, monkeypatch):
    md = tmp_path / 'model'; md.mkdir(); (md / 'config.json').write_text('{}'); c = Fake('4b', md, tmp_path)
    with pytest.raises(SystemExit, match='missing'): c.verify()
    ref = dict(json.loads(json.dumps(register.contents())), models={'4b': dict(repo='x', **register.model_digest(md))}); (md / 'README.md').write_text('not part of the model'); assert ref['models']['4b']['files'] == 1 and 'run/a2_queue.sh' in ref['code_sha256']; (tmp_path / 'A2.json').write_text(json.dumps(ref)); c.verify(); assert not list(c.dir.glob('code_differs*'))
    bad = json.loads(json.dumps(ref)); bad['code_sha256']['apx/sample.py'] = '0'; (tmp_path / 'A2.json').write_text(json.dumps(bad)); c.verify(); assert 'apx/sample.py' in (tmp_path / 'chain.log').read_text() and list(c.dir.glob('code_differs*'))
    (tmp_path / 'A2.json').write_text(json.dumps(ref)); (md / 'config.json').write_text('[]')
    with pytest.raises(SystemExit, match='not the registered model'): c.verify()
    assert set(ref['tasks_sha256']) == {'six', 'steps'} and ref['tasks_sha256']['six'] != ref['tasks_sha256']['steps']; (md / 'config.json').write_text('{}'); (tmp_path / 'data_six').mkdir(); m = tmp_path / 'data_six/manifest.json'; m.write_text(json.dumps(dict(train=dict(sha256=ref['tasks_sha256']['six']['train'])))); c.verify(); m.write_text(json.dumps(dict(train=dict(sha256='old'))))
    with pytest.raises(SystemExit, match='other training tasks'): c.verify()
    for k, v in (('tasks_sha256', 'x'), ('settings', {})):
        (tmp_path / 'A2.json').write_text(json.dumps(dict(ref, **{k: v})))
        with pytest.raises(SystemExit, match=k): c.verify()


def test_a_hanging_or_failing_job_is_ended(tmp_path):
    class C(chain.Chain):
        def wait_gpus(self, seconds=0): pass
    c = C('4b', '/m', tmp_path); alive = lambda p: subprocess.run(['pgrep', '-f', f'http.server {p}'], stdout=subprocess.DEVNULL).returncode == 0
    with pytest.raises(RuntimeError, match='not finished after'): c.run('hang', [(['http.server', '18766'], None)], hours=1 / 3600)
    assert not alive(18766) and c.hours() == []                                                                    # jobs without a GPU do not count towards the budget
    c.run('counted', [(['json.tool', '--help'], 0)]); assert [h['name'] for h in c.hours()] == ['counted']; (tmp_path / 'hours.jsonl').write_text(json.dumps(dict(model='4b', name='x', hours=MAX_HOURS + 1.)) + '\n')
    with pytest.raises(RuntimeError, match='budget'): c.run('t', [(['apx.train'], None)])
    c.run('evaluation', [(['json.tool', '--help'], 0)])
    with pytest.raises(RuntimeError, match='exit codes'): c.run('shard', [(['http.server', '18767'], None), (['no_such_module'], None)])                    # one shard fails: the other one is ended too
    assert not alive(18767)


def test_smoke_stops_when_the_evaluation_does_not_reproduce_the_trained_model(tmp_path, small):
    c = Fake('4b', '/m', tmp_path); c.off = .03
    with pytest.raises(RuntimeError, match='does not reproduce'): c.prep()
    assert not (c.dir / 'DONE_smoke').exists() and not (c.dir / 'decisions.json').exists(); ok = lambda a, b, **k: agree.judge(dict(with_adapter=a, without_adapter=b, without_kind=k))['ok']; assert ok(.003, .05, q_proj=.01) and not ok(.003, .005, q_proj=.004) and not ok(.003, .05, q_proj=.01, down_proj=.0029) and not ok(.003, .05)


def test_rules(tmp_path, small):
    c = Fake('4b', '/m', tmp_path / 'a'); c.bad = .3
    with pytest.raises(RuntimeError, match='R2'): c.prep()
    c = Fake('4b', '/m', tmp_path / 'b'); c.long = .05; c.step('probe', c.probe); c.decide(); assert c.read('decisions.json')['max_response'] == 1536 and .02 < c.read('decisions.json')['share_longer_than_1024'] < .09
    c = Fake('4b', '/m', tmp_path / 'c'); c.gain = 0.
    with pytest.raises(RuntimeError, match='R3'): c.prep()
    d = c.read('decisions.json'); assert len(d['pilots']) == 2 and d['pilot'] is None and not (c.dir / 'predictions.json').exists()


def test_the_last_step_of_the_pilots_decides(tmp_path, small, monkeypatch):
    """a rate that learns fast and falls apart before step 300 is not taken, however good it looked at step 100; a pilot that has gained nothing by step 100 is
    fitted at its end"""
    policy = Fake.policy
    def breaks(self, ad): return (.5, 1.) if 'pilot-hi-40-0.0001' in str(ad) and str(ad).endswith('step_300') else policy(self, ad)
    monkeypatch.setattr(Fake, 'policy', breaks); c = Fake('4b', '/m', tmp_path / 'a'); c.prep(); d = c.read('decisions.json'); fast = d['pilots'][1]
    assert d['pilot']['rate'] == 3e-5 and fast['gain_at_fit_step'] > .05 and fast['gain'] < 0 and not fast['passed']
    def slow(self, ad): return policy(self, 'start') if 'pilot' in str(ad) and str(ad).endswith('step_100') else policy(self, ad)
    monkeypatch.setattr(Fake, 'policy', slow); c = Fake('4b', '/m', tmp_path / 'b'); c.prep(); assert c.read('decisions.json')['pilot']['passed'] and c.read('predictions.json')['calibration']['gradient_simulation']['fitted_at'] == 300


def test_gate_near_the_ceiling():
    rows = lambda omit, noise, seed: [dict(family=t['family'], index=t['index'], answers=[dict(text=mock.answer(np.random.default_rng([seed, i, k]), t, omit, noise, 0.)) for k in range(8)]) for i, t in enumerate(tasks.split_tasks('dev', 12))]
    a, b = rows(.02, .0095, 1), rows(0., .004, 2); g = decide.gain(a, b, 3e-5); assert g['start'] > .9 and g['needed'] < .03 and g['passed']; assert not decide.gain(a, a, 3e-5)['passed']


def test_learning_rate_choice():
    p = lambda r, g, ok=True: dict(rate=r, gain=g, passed=ok); c = decide.choose
    assert c([p(3e-5, .10), p(1e-4, .095)])['rate'] == 1e-4 and c([p(3e-5, .10), p(1e-4, .2)])['rate'] == 1e-4 and c([p(3e-5, .2), p(1e-4, .1)])['rate'] == 3e-5
    assert c([p(3e-5, .01, False), p(1e-4, .2)])['rate'] == 1e-4 and c([p(3e-5, .01, False), p(1e-4, .01, False)]) is None


def test_refuses_without_signature(tmp_path):
    sys.argv = ['x', 'prep', '--model', '4b', '--path', '/m', '--exp', str(tmp_path)]
    with pytest.raises(SystemExit, match='not signed'): chain.main()


def test_children_end_with_the_chain(tmp_path):
    """a time limit ends the chain and the programs it started, not anything else"""
    import os, signal, subprocess, time
    code = f"""
import sys, signal; sys.path.insert(0, {str(Path(chain.__file__).parents[1])!r})
from apx import chain
class C(chain.Chain):
    def wait_gpus(self, s=0): pass
signal.signal(signal.SIGTERM, lambda *_: sys.exit('told to stop'))
C('4b', '/m', {str(tmp_path)!r}).run('x', [(['http.server', '18765'], None)])
"""
    p = subprocess.Popen([sys.executable, '-c', code]); time.sleep(2.5); alive = lambda: subprocess.run(['pgrep', '-f', 'http.server 18765'], stdout=subprocess.DEVNULL).returncode == 0
    assert alive(); p.send_signal(signal.SIGTERM); p.wait(20); time.sleep(.5); assert not alive() and p.returncode != 0
