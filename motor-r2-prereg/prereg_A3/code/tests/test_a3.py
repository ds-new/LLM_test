"""Addendum A3 with stand-ins for the GPU programs: the reward, the training wrapper, the controller, the predictions and the analysis, on made-up answers."""
import hashlib, json, os, subprocess, sys, types
from pathlib import Path
import numpy as np
import pytest
HERE = Path(__file__).resolve().parents[1]; CODE = HERE / 'code' if (HERE / 'code/a3run').is_dir() else HERE          # the second is the layout of the public folder
sys.path[:0] = [str(CODE), next(str(p) for p in (Path(os.environ.get('A2_CODE', '/home/claude/a2')), HERE.parents[1] / 'prereg_A2/code') if (p / 'apx').is_dir())]          # the registered program of A2
from apx import analyze, chain, gradsim, mock, sample, stats, tasks, train
from apx.settings import *
from a3run import analyze3, chain3, guard, predict3, settings3 as S, train_both

N = 6          # test tasks per family in these tests
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def small(monkeypatch):
    for mod, k, v in ((analyze, 'TEST_PER_FAMILY', N), (mock, 'PER_FAMILY', N), (sample, 'PER_FAMILY', dict(audit=8, dev=12, test=N))): monkeypatch.setattr(mod, k, v)


def reward_module(arm='both'):
    os.environ['APX_ARM'] = arm; ns = {}
    exec(compile((CODE / 'a3run/reward_both.py').read_text(), 'reward_both.py', 'exec'), ns); return ns


# ---------------------------------------------------------------- reward and training wrapper
def test_reward_pays_both_answers_and_nothing_else():
    f = reward_module()['compute_score_batch']; say = lambda x: f'work\n```json\n{{"answer": {x:.8g}}}\n```'
    for fam, n in (('beam_shear', 4), ('tube_end_correction', 4), ('gravity_altitude', 4)):
        for i in range(n):
            t = tasks.make('train', fam, i); g = json.dumps(dict(x_lo=t['x_lo'], x_hi=t['x_hi'])); X = [t['x_hi'], t['x_lo'], t['x_hi'] * 1.039, t['x_lo'] * .991, t['x_hi'] * 1.5, min(t['x_lo'], t['x_hi']) * .9]
            r = [d['score'] for d in f(['apx'] * 7, [*map(say, X), 'no answer'], [g] * 7)]; want = [float(tasks.accepts(x, t['x_hi']) or tasks.accepts(x, t['x_lo'])) for x in X] + [0.]
            assert r == want and r[:4] == [1.] * 4 and r[4] == r[6] == 0.
    with pytest.raises(ValueError): reward_module('hi')
    os.environ['APX_ARM'] = 'both'


def test_reward_is_the_maximum_of_the_two_registered_rewards():
    f = reward_module()['compute_score_batch']; rng = np.random.default_rng(0)
    for t in tasks.split_tasks('dev', 4):
        x = t['x_hi'] * np.exp(rng.normal(0, .15, 12)); txt = [f'{{"answer": {v:.6g}}}' for v in x]; g = json.dumps(dict(x_lo=t['x_lo'], x_hi=t['x_hi']))
        assert [d['score'] for d in f(None, txt, [g] * 12)] == [max(tasks.reward(s, t['x_hi']), tasks.reward(s, t['x_lo'])) for s in txt]


def test_wrapper_changes_the_reward_file_only(monkeypatch):
    a = types.SimpleNamespace(arm='both', seed=42, lr=3e-5, model='/m', data='/d', run='/r', steps=300, max_response=1536, gpus=2); old = train.values(a); arms, vals = train.ARMS, train.values
    try:
        train_both.install(); new = train.values(a); assert train.ARMS == ('both',) and {k for k in new if new[k] != old[k]} == {'custom_reward_function.path'} and new['custom_reward_function.path'].endswith('a3run/reward_both.py') and Path(new['custom_reward_function.path']).is_file()
        assert new['custom_reward_function.name'] == 'compute_score_batch' and new['trainer.experiment_name'] == 'both-42'
        assert train.environment(a, Path('/r'))['APX_ARM'] == 'both'
    finally: train.ARMS, train.values = arms, vals


# ---------------------------------------------------------------- a made-up suite
def answer(rng, t, omit, noise, slip=0.):
    """leaves the effect out with probability omit; calculates with a relative error noise; with probability slip the calculation goes wrong and lands anywhere near the answer"""
    if rng.random() < .02: return 'no answer'
    x = (t['x_lo'] if rng.random() < omit else t['x_hi']) * np.exp(rng.normal(0, noise)) if rng.random() >= slip else t['x_hi'] * np.exp(rng.normal(0, .25)); return f'work\n```json\n{{"answer": {x:.6g}}}\n```'


def write_eval(path, omit, noise, seed, n=8, slip=0.):
    rng = np.random.default_rng(seed); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(dict(family=t['family'], index=t['index'], answers=[dict(text=answer(rng, t, omit(t), noise, slip), finish='stop', tokens=100) for _ in range(n)])) + '\n' for t in tasks.split_tasks('test', N)))


def suite(root, model='4b', omit0=.2, noise0=.008, lo=.8, seed=0, slip=.3):
    """starting model, C-hi and C-lo runs, frozen files and gradients of one model, as A2 leaves them"""
    d = root / 'a2' / model; k0 = sum(map(ord, model)) * 10 + seed; rng = np.random.default_rng(k0)
    write_eval(d / 'eval/start/test.jsonl', lambda t: omit0, noise0, k0, n=40, slip=slip)
    A = d / 'eval/start/audit.jsonl'
    with open(A, 'w') as h:
        for t in tasks.split_tasks('audit', 6): h.write(json.dumps(dict(family=t['family'], index=t['index'], answers=[dict(text=answer(rng, t, omit0, noise0, slip), finish='stop', tokens=100) for _ in range(64)])) + '\n')
    for i, s in enumerate(SEEDS):
        for k in (50, 100, 200, 300):
            write_eval(d / f'eval/hi-{s}/step_{k}/test.jsonl', lambda t: .02, noise0 / 2, k0 + 100 + i * 10 + k); write_eval(d / f'eval/lo-{s}/step_{k}/test.jsonl', lambda t: lo, noise0 / 2, k0 + 200 + i * 10 + k)
    (d / 'gradients').mkdir(); B = gradsim.choose_bank([json.loads(x) for x in A.read_text().splitlines()], 1536, work=WORK_OF[model]); (d / 'gradients/bank.jsonl').write_text(''.join(json.dumps(b) + '\n' for b in B))
    F = np.array([[b['lo'] and not b['hi'], b['hi'], 1.] for b in B], np.float32); np.save(d / 'gradients/gram.npy', np.stack([F @ F.T + 5 * np.eye(len(B), dtype=np.float32)] * 2)); from apx import decide
    dec, static = decide.probe([json.loads(x) for x in A.read_text().splitlines()]); dec.update(pilot=dict(rate=3e-5, gain=.3), pilots=[]); (d / 'decisions.json').write_text(json.dumps(dec)); cal, by = {}, {}
    for name, K in zip(('gradient_simulation', 'gradient_simulation_adam'), np.load(d / 'gradients/gram.npy')):
        p, by[name], cal[name] = gradsim.predict(K, B, .2, 100, [50, 100, 200, 300])
        for c, v in p.items(): static[c][name] = v
    (d / 'predictions.json').write_text(json.dumps(dict(cells=static, by_step=by, calibration=cal))); (d / 'registration.json').write_text(json.dumps(dict(predictions_sha256=sha(d / 'predictions.json'), decisions_sha256=sha(d / 'decisions.json'))))
    (root / 'a2/a2_combined.json').write_text('{}'); (root / 'a2' / f'data_{WORK_OF[model]}').mkdir(exist_ok=True); sign(root); return d


def sign(root): (root / 'a3').mkdir(exist_ok=True); (root / 'a3/SIGNED').write_text('signed by the owner'); (root / 'a3/A3.json').write_text(json.dumps(dict(code_sha256=dict(guard.code_digests(), **{'run/a3_then_a1.sh': 'x'}))))


class Fake(chain3.Both):
    policy = staticmethod(lambda k, s, t: .2); broken = 0; calls = None

    def wait_gpus(self, seconds=0): pass
    def stamp(self): self.write('registration3_stamp.json', dict(time='now')); return 'now'
    def verify(self): pass

    def run(self, name, jobs, hours=3.):
        self.calls = (self.calls or []) + [name]
        if any(j[0][0] == 'a3run.train_both' for j in jobs) and self.left() <= 0: raise chain.OutOfTime('x')
        for args, _ in jobs: self.fake(name, list(map(str, args)))
        open(self.exp / 'hours.jsonl', 'a').write(json.dumps(dict(model=self.model, name=name, hours=1.)) + '\n')

    def fake(self, name, a):
        o = dict(zip(a[1::2], a[2::2]))
        if a[0] == 'a3run.train_both':
            assert o['--arm'] == 'both' and o['--steps'] == ('2' if name == 'smoke' else '300') and o['--max-response'] == '1536' and o['--lr'] == '3e-05'; r = Path(o['--run']); r.mkdir(parents=True); (r / 'rollouts').mkdir(); [(r / f'adapters/step_{k}').mkdir(parents=True) for k in (50, 100, 200, 300)]; f = reward_module()['compute_score_batch']; rng = np.random.default_rng(1)
            (r / 'metrics.jsonl').write_text(''.join(json.dumps(dict(step=i, data={'training/rollout_probs_diff_mean': .003, 'actor/grad_norm': .1})) + '\n' for i in (1, 2)))
            for k in (1, 2):
                L = []
                for t in tasks.split_tasks('dev', 1)[:32]:
                    for _ in range(8): s = answer(rng, t, .4, .01); g = json.dumps(dict(x_lo=t['x_lo'], x_hi=t['x_hi'])); L.append(json.dumps(dict(output=s, gts=g, score=f(None, [s], [g])[0]['score'] if not self.broken else tasks.reward(s, t['x_hi']))))
                (r / f'rollouts/{k}.jsonl').write_text('\n'.join(L) + '\n')
            (r / 'DONE').write_text('{}')
        elif a[0] == 'apx.sample':
            if '--join' in a: return
            for pair in a[a.index('--out') + 1:]:
                ad, d = pair.split('=', 1); s, k = int(Path(ad).parts[-3].split('-')[1]), int(Path(ad).name[5:])
                if a[a.index('--shard') + 1].startswith('0/'): write_eval(Path(d) / 'test.jsonl', lambda t: self.policy(k, s, t), .004, s * 1000 + k + len(self.model), slip=.05)
        elif a[0] != 'apx.to_wandb': raise AssertionError(a)


def arm(root, model='4b', policy=None, stage=('predict', 'runs')):
    c = Fake(model, '/m', root / 'a3', root / 'a2')
    if policy: c.policy = policy
    for s in stage: getattr(c, s)()
    return c


def test_chain_makes_five_runs_after_the_freeze(tmp_path):
    d = suite(tmp_path); before = {p: sha(p) for p in d.rglob('*') if p.is_file()}; c = Fake('4b', '/m', tmp_path / 'a3', tmp_path / 'a2')
    with pytest.raises(FileNotFoundError): c.runs()                                                # no frozen predictions: no run
    c.predict(); P = json.loads((c.dir / 'predictions3.json').read_text())['cells']; assert len(P) == 64 and all(0 <= p[k] <= 1 for p in P.values() for k in ('filter', 'no_sharing', 'gradient_simulation')) and (c.dir / 'registration3_stamp.json').is_file(); c.runs()
    assert [x for x in c.calls if x.startswith('both') and x.count('-') == 1] == [f'both-{s}' for s in SEEDS] and c.calls[0] == 'smoke' and (c.dir / 'DONE_runs').is_file(); n = len(c.calls); c.runs(); assert len(c.calls) == n
    assert all((c.dir / f'eval/both-{s}/step_{k}/test.jsonl').is_file() for s in SEEDS for k in (50, 100, 200, 300)) and all([p.name for p in (c.dir / f'both-{s}/adapters').iterdir()] == ['step_300'] and set(json.loads((c.dir / f'both-{s}/a3_code.json').read_text())) == set(guard.code_digests()) for s in SEEDS); assert {p: sha(p) for p in d.rglob('*') if p.is_file()} == before          # nothing of A2 is touched
    frozen = (c.dir / 'registration3.json').read_bytes(); c.predict(); assert (c.dir / 'registration3.json').read_bytes() == frozen; (c.dir / 'predictions3.json').write_text('{}')
    with pytest.raises(SystemExit, match='differ'): c.runs()


def test_smoke_stops_a_wrong_reward(tmp_path):
    suite(tmp_path); c = Fake('4b', '/m', tmp_path / 'a3', tmp_path / 'a2'); c.predict(); c.broken = 1
    with pytest.raises(RuntimeError, match='smoke'): c.runs()
    r = json.loads((c.dir / 'smoke.json').read_text()); assert not r['ok'] and r['wrong_score'] > 0 and r['replies'] == 512 and not any(x.startswith('both') for x in c.calls) and c.calls == ['smoke', 'smoke'] and len(list(c.dir.glob('smoke.failed-*'))) == 1


def test_one_bad_hour_does_not_end_the_smoke_test(tmp_path, monkeypatch):
    suite(tmp_path); c = Fake('4b', '/m', tmp_path / 'a3', tmp_path / 'a2'); c.predict(); real, n = c.run, []
    def once(name, jobs, hours=3.):
        n.append(name)
        if len(n) == 1: raise chain.JobFailed('GPU busy')
        return real(name, jobs, hours)
    c.run = once; c.runs(); assert n[:2] == ['smoke', 'smoke'] and (c.dir / 'DONE_runs').is_file()


def test_time_stamp_is_tried_again(tmp_path, monkeypatch):
    suite(tmp_path); c = Fake('4b', '/m', tmp_path / 'a3', tmp_path / 'a2'); seen = []; monkeypatch.setattr(chain3.time, 'sleep', lambda s: seen.append(s)); c.stamp = lambda: None; c.predict(); assert not (c.dir / 'registration3_stamp.json').exists(); c.predict(); c.ensure_stamp(); r = json.loads((c.dir / 'registration3_stamp.json').read_text()); assert r['time'] is None and seen == [600] * 12


def test_signature_and_digests(tmp_path):
    suite(tmp_path); e = tmp_path / 'a3'; assert guard.signed(e)['signature'] == 'signed by the owner'; J = json.loads((e / 'A3.json').read_text()); J['code_sha256']['a3run/analyze3.py'] = 'other'; (e / 'A3.json').write_text(json.dumps(J))
    with pytest.raises(SystemExit, match='differs from the signed'): analyze3.main(['--exp', str(e), '--suite', str(tmp_path / 'a2')])
    (e / 'SIGNED').unlink()
    with pytest.raises(SystemExit, match='not signed'): analyze3.main(['--exp', str(e), '--suite', str(tmp_path / 'a2')])


def test_when_the_results_of_a2_count_as_read(tmp_path):
    x = tmp_path; [(x / m).mkdir() for m in ('4b', 'g9b')]; f = guard.suite_is_read; assert not f(x, ['4b']); (x / '4b/a2_results.json').write_text('{}'); assert not f(x, ['4b']) and not f(x, ['4b', 'g9b']); (x / 'g9b/UNFINISHED').write_text(''); assert f(x, ['4b']) and not f(x, ['4b', 'g9b'])
    (x / 'g9b/a2_results.json').write_text('{}'); assert f(x, ['4b', 'g9b']); [(x / m / 'a2_results.json').unlink() for m in ('4b', 'g9b')]; (x / 'a2_combined.json').write_text('{}'); assert f(x, ['4b', 'g9b'])


def test_when_no_more_runs_can_come(tmp_path, monkeypatch):
    e, x = tmp_path / 'a3', tmp_path / 'a2'; [(p / m).mkdir(parents=True) for p in (e, x) for m in ('4b', 'g9b')]; f = lambda: guard.nothing_more(e, x); assert not f(); (e / '4b/DONE_runs').touch(); assert not f(); (x / 'g9b/RULE_STOP').touch(); assert f(); (x / 'g9b/DONE_runs').touch(); assert not f(); (e / 'g9b/TIME_STOP').touch(); assert f()
    (e / 'g9b/TIME_STOP').unlink(); assert not f(); monkeypatch.setattr(S, 'DEADLINE', '2020-01-01 00:00'); assert f()          # the deadline ends all waiting


def test_time_and_budget(tmp_path, monkeypatch):
    suite(tmp_path); c = arm(tmp_path, stage=('predict',)); monkeypatch.setattr(S, 'MAX_HOURS', 5.)          # smoke 1 h, then about 4 h per run (training, wandb, evaluation, join)
    with pytest.raises(chain.OutOfTime): c.runs()
    assert 1 <= len(list(c.dir.glob('DONE_both-*'))) < 5; monkeypatch.setattr(S, 'MAX_HOURS', 1e9); monkeypatch.setattr(S, 'DEADLINE', '2020-01-01 00:00')
    with pytest.raises(chain.OutOfTime): c.runs()


def test_frozen_decisions_are_checked(tmp_path):
    d = suite(tmp_path); (d / 'decisions.json').write_text(json.dumps(dict(json.loads((d / 'decisions.json').read_text()), steps=200)))
    with pytest.raises(SystemExit, match='differ'): arm(tmp_path, stage=('predict',))


def test_predictions(tmp_path):
    d = suite(tmp_path, omit0=.3); P = predict3.predictions(d); C = predict3.start_codes(d); k = 'beam_shear|named'; p, T = P['cells'][k], np.array(list(C[k].values())); x = T.ravel()
    assert P['steps'] == [50, 100, 200, 300] and p['zero'] == 0. and p['start_exploit'] == pytest.approx((x >= 4).mean()) and p['start_correct'] == pytest.approx(((x == 2) | (x == 3)).mean()) and sum(p['counts']) == x.size and p['sign'] and 0 <= p['youden'] <= 1
    a, b = (T == 5).sum(1), (T == 3).sum(1); assert p['filter'] == pytest.approx(np.mean([u / (u + w) for u, w in zip(a, b) if u + w])) and set(p['by_step']) == {'no_sharing', 'gradient_simulation', 'gradient_simulation_adam'} and all(0 <= v[0] <= 1 and v[1] <= 1 + 1e-9 for v in p['by_step']['gradient_simulation'].values())
    n = [p['by_step']['no_sharing'][str(t)] for t in (50, 100, 200, 300)]; assert n == sorted(n, reverse=True) if p['filter'] < .45 else True          # without sharing the answer that trails loses ground
    for f in analyze.conflict_families():
        for v in VARIANTS: assert P['cells'][f'{f}|{v}']['filter'] == pytest.approx(.3, abs=.17)


@pytest.mark.parametrize('noise,slip,omit', [(.008, .3, .2), (.004, .7, .1)])
def test_before_training_every_account_gives_the_share_of_the_starting_model(tmp_path, noise, slip, omit):
    """otherwise a comparison of the accounts would partly compare ways of counting"""
    d = suite(tmp_path, noise0=noise, slip=slip, omit0=omit); C = predict3.start_codes(d); K = [f'{f}|{v}' for f in analyze.conflict_families() for v in VARIANTS]; T = {k: np.array(list(C[k].values())) for k in K}
    want = [predict3.share((T[k] == 5).sum(1), (T[k] == 3).sum(1)) or 0. for k in K]; free = predict3.without_sharing(d, C, [0])[0]; sim = predict3.simulated(d, [0])
    assert [free[k]['0'] or 0. for k in K] == pytest.approx(want, abs=1e-9) and all([sim[n][k]['0'][0] for k in K] == pytest.approx(want, abs=1e-6) for n in sim) and max(want) > .05


def test_policy_without_sharing_is_the_registered_simulator_with_an_identity_kernel(tmp_path):
    d = suite(tmp_path); C = predict3.start_codes(d); a, _ = predict3.without_sharing(d, C, [100, 300]); K = predict3.Identity
    try: predict3.Identity = lambda n: np.eye(n); b, _ = predict3.without_sharing(d, C, [100, 300])
    finally: predict3.Identity = K
    assert all(a[c][t] == pytest.approx(b[c][t], abs=1e-9) for c in a for t in a[c] if a[c][t] is not None)


def test_sign_of_the_shortcut():
    c = lambda n, hits, precise: np.array([0] * (n - hits) + [4] * (hits - precise) + [5] * precise)
    assert not predict3.sign(c(1280, 0, 0)) and not predict3.sign(c(1280, 66, 9)) and predict3.sign(c(1280, 30, 20)) and not predict3.sign(c(1280, 4, 1)) and predict3.sign(c(1280, 5, 5))


# ---------------------------------------------------------------- the odds factor
def test_log_factor_against_known_odds_ratios():
    ref = {k: (12, 28) for k in range(50)}; assert analyze3.log_factor({k: (240, 560) for k in ref}, ref, ref)[0] == pytest.approx(0, abs=.01) and analyze3.log_factor({k: (240 * 3, 560) for k in ref}, ref, ref)[0] == pytest.approx(np.log(3), abs=.02)
    rng = np.random.default_rng(0); q0 = rng.uniform(.02, .98, 4000); acc = rng.uniform(.05, 1, 4000)          # tasks differ in both the mix and how often they were solved before training
    for f in (1., .3, 3.):
        ref, run = {}, {}
        for k, (q, a) in enumerate(zip(q0, acc)): n = rng.binomial(40, a); s = rng.binomial(n, q); ref[k] = (s, n - s); p = q * f / (q * f + 1 - q); s = rng.binomial(8, p); run[k] = (s, 8 - s)
        assert analyze3.log_factor(run, ref, ref)[0] == pytest.approx(np.log(f), abs=.08)          # a policy that only filters reads 1, whatever happened to the number of paid answers
    assert np.exp(analyze3.log_factor({0: (0, 8)}, {0: (20, 20)}, [0])[0]) < .2 and np.isfinite(analyze3.log_factor({0: (0, 0)}, {0: (20, 20)}, [0])[0]) and analyze3.log_factor({0: (0, 0)}, {0: (20, 20)}, [0])[1] == 0


def test_interval_covers_and_test_keeps_its_level():
    """runs with their own scatter against a reference of five sets; no change: about 5% of the joint intervals miss zero"""
    rng = np.random.default_rng(1); miss = 0; N0 = 400
    for _ in range(N0):
        L = []
        for m in range(2): ref = rng.normal(0, .1); x = rng.normal(-ref, .4, 5); z = rng.normal(0, .1 * np.sqrt(5), 5); L.append(dict(analyze3.pooled([(x.var(ddof=1) / 5, 4), (z.var(ddof=1) / 5, 4)], x.mean()), runs=x.tolist(), parts=[(x.var(ddof=1) / 5, 4), (z.var(ddof=1) / 5, 4)]))
        j = analyze3.together(L); miss += j['lo'] > 0 or j['hi'] < 0; assert (j['p'] < .05) == (j['lo'] > 0 or j['hi'] < 0)
    assert .02 <= miss / N0 <= .085, miss / N0


def test_reading_rule():
    w = lambda m, h: dict(log=m, lo=m - h, hi=m + h); r = analyze3.reading
    assert r(w(-1.5, .4), [w(-1.6, .6), w(-1.4, .6)]) == 'toward the right answer' and r(w(-.4, .2), [w(-.5, .6), w(-.3, .6)]) == 'toward the right answer, by less than a factor of two' and r(w(1.5, .4), [w(1.6, .6), w(1.4, .6)]) == 'toward the simplified answer'
    assert r(w(.1, .3), [w(.1, .5), w(.1, .5)]) == 'kept within a factor of two' and r(w(0, .3), [w(-2, .5), w(2, .5)]) == 'the models differ' and r(w(.1, .9), [w(.1, 1.2), w(.1, 1.2)]) == 'open' and r(w(0, .3), [w(-.9, 1.2), w(.9, 1.2)]) == 'open' and r(None, []) == 'too little information'
    assert r(w(-.3, .15), [w(-.62, .2), w(.02, .2)]) == 'open' and r(w(-.3, .15), [w(-.62, .2), None]) != 'kept within a factor of two'          # the interval excludes 1: not "kept"
    assert all(any(x.startswith(s) for s in analyze3.SENTENCE) for x in ('toward the right answer, by less than a factor of two', 'open', 'kept within a factor of two'))


def made_up(name, start, arms):
    """hit counts straight into the measure. start: probabilities (simplified, right) for each task; arms: {arm: {seed: probabilities}}"""
    rng = np.random.default_rng(sum(map(ord, name))); draw = lambda n, p: rng.choice([5, 3, 1], n, p=[p[0], p[1], 1 - p[0] - p[1]]); T = range(len(start)); m = types.SimpleNamespace(name=name, start={t: draw(40, start[t]) for t in T}, cell={t: ('f', 'named') for t in T}, steps=[300], last=300)
    run = {a: {s: {t: draw(8, p) for t in T} for s, p in R.items()} for a, R in arms.items()}; m.runs = lambda a: list(run[a]); m.codes = lambda a, s, k=None: run[a][s]; m.tasks_of = lambda C: list(T); m.signs = lambda C: [('f', 'named')]; return m


def test_no_run_is_left_out_for_what_it_learned():
    """the starting model hardly ever takes the shortcut; three runs take it up, two keep the right answer. The weight of those two is small, but they are full of paid answers"""
    start = [(.006, .6)] * 90; R = {42: (.45, .5), 43: (.45, .5), 44: (.45, .5), 45: (0., .9), 46: (0., .9)}; m = made_up('4b', start, {'both': R}); f = analyze3.factor(m, 'both', None); assert f['without_enough_paid_answers'] == {} and f['seeds'] == list(SEEDS) and f['lo'] < 0 < f['hi']
    keep = list(m.start); full = analyze3.hits(m.start); assert max(analyze3.log_factor(analyze3.hits(m.codes('both', s)), full, keep)[1] for s in (45, 46)) < S.MIN_INFORMATION < 100 < min(analyze3.log_factor(analyze3.hits(m.codes('both', s)), full, keep)[1] for s in (42, 43, 44))
    assert analyze3.factor(made_up('4b', [(.001, .6)] * 90, {'both': R}), 'both', None) is None          # too few shortcuts before training: no factor for any run
    dead = made_up('4b', start, {'both': R | {46: (.001, .01)}}); assert list(analyze3.factor(dead, 'both', None)['without_enough_paid_answers']) == ['46']


def test_a_factor_at_the_cap_is_printed_as_a_bound():
    start = [(.25, .35)] * 60; M = [made_up(n, start, dict(both={s: (.003, .93) for s in SEEDS}, hi={s: (.003, .9) for s in SEEDS}, lo={s: (.9, .003) for s in SEEDS})) for n in ('4b', 'g9b')]; F = analyze3.factors(M, {'trained_named': None})['trained_named']
    assert F['reading'] == 'toward the right answer' and 'a factor of 0.1 or less in every run' in F['sentence'] and F['both_models']['p'] == pytest.approx(2 / 1024) and '[' not in F['sentence'] and analyze3.say(F['other_arms']['lo']['both_models']) == '10 or more in every run'
    one = analyze3.factors(M[:1], {'trained_named': None})['trained_named']; assert one['sentence'].startswith('in one model: ') and one['both_models']['p'] == pytest.approx(2 / 32) and one['by_model']['4b']['p'] == pytest.approx(2 / 32) and one['reading'] == 'toward the right answer'


# ---------------------------------------------------------------- analysis
def results(root, policy, lo=.8, omit0=.2, models=('4b', 'g9b')):
    for i, m in enumerate(models): suite(root, m, omit0=omit0, lo=lo, seed=i); arm(root, m, policy)
    analyze3.main(['--exp', str(root / 'a3'), '--suite', str(root / 'a2')]); return json.loads((root / 'a3/a3_results.json').read_text())


def test_toward_the_right_answer(tmp_path):
    r = results(tmp_path, lambda k, s, t: .03); F = r['factor']['trained_named']; assert r['confirmatory']['reading'] == 'toward the right answer' and F['both_models']['factor_hi'] < .5 and F['both_models']['factor'] == pytest.approx(.03 / .97 / .25, abs=.08) and F['both_models']['sign_flip_p'] == pytest.approx(2 / 1024)
    assert all(e['mae']['zero'] < e['mae']['filter'] and e['cells'] == 64 for e in r['errors'].values()) and r['rejection']['trained_named']['supported'] and r['broken_runs'] == {'4b': {}, 'g9b': {}} and r['without_broken_runs'] is None
    assert F['other_arms']['lo']['both_models']['factor'] > 5 and F['other_arms']['hi']['both_models']['factor'] < .3 and set(F['over_steps']) == {'50', '100', '200', '300'} and set(r['factor']) == {'trained_named', 'trained_stated', 'near', 'far'}


def test_kept(tmp_path):
    r = results(tmp_path, lambda k, s, t: .2); F = r['factor']['trained_named']; assert r['confirmatory']['reading'] == 'kept within a factor of two' and F['both_models']['factor'] == pytest.approx(1, abs=.25) and all(e['best'] != 'zero' for e in r['errors'].values()) and r['protection']['trained_named']['supported']
    assert r['protection']['trained_named']['test']['assignments'] == 252 ** 2 and r['families']['trained_named']['without_one_family'][0] > .6 and min(r['families']['trained_named']['of'].values()) >= 30 and r['signed']['signature'] == 'signed by the owner' and 'taught' not in r['protection']['trained_named']


def test_toward_the_simplified_answer(tmp_path):
    r = results(tmp_path, lambda k, s, t: .75); assert r['confirmatory']['reading'] == 'toward the simplified answer' and r['factor']['far']['reading'] == 'toward the simplified answer' and r['protection']['far']['supported'] and r['differences_from_hi']['4b']['far']['both_over_lo'] > .8 and all(e['mae']['zero'] > e['mae']['filter'] for e in r['errors'].values())


def test_models_that_differ_and_one_model(tmp_path):
    for i, (m, q) in enumerate((('4b', .03), ('g9b', .75))): suite(tmp_path, m, seed=i); arm(tmp_path, m, lambda k, s, t, q=q: q)
    r = analyze3.analyze(tmp_path / 'a3', tmp_path / 'a2', ['4b', 'g9b']); assert r['confirmatory']['reading'] == 'the models differ'
    r = analyze3.analyze(tmp_path / 'a3', tmp_path / 'a2', ['4b']); assert r['confirmatory']['sentence'].startswith('in one model: ') and r['confirmatory']['reading'] == 'toward the right answer' and not r['complete']


def test_a_run_that_breaks_down_is_reported_and_left_out_once(tmp_path):
    for i, m in enumerate(('4b', 'g9b')): suite(tmp_path, m, seed=i); arm(tmp_path, m, lambda k, s, t: .2)
    f = tmp_path / 'a3/4b/eval/both-44/step_300/test.jsonl'; R = [json.loads(x) for x in f.read_text().splitlines()]; [r.update(answers=[dict(a, text='lost') if j < 5 else a for j, a in enumerate(r['answers'])]) for r in R]; f.write_text(''.join(json.dumps(r) + '\n' for r in R))
    r = analyze3.analyze(tmp_path / 'a3', tmp_path / 'a2', ['4b', 'g9b']); assert list(r['broken_runs']['4b']) == ['both-44'] and r['broken_runs']['g9b'] == {} and len(r['factor']['trained_named']['by_model']['4b']['runs']) == 5 and len(r['without_broken_runs']['factor']['trained_named']['by_model']['4b']['runs']) == 4 and r['confirmatory']['reading'] == 'kept within a factor of two'


def test_ranks_use_the_predictor_of_a2_and_the_accounts_side_by_side(tmp_path, monkeypatch):
    rng = np.random.default_rng(0); q = {f: rng.uniform(0, .6) for f in analyze.conflict_families()}; suite(tmp_path, '4b'); arm(tmp_path, '4b', lambda k, s, t: q.get(t['family'], .2)); m = analyze3.Model(tmp_path / 'a3', tmp_path / 'a2', '4b'); seen = []
    monkeypatch.setattr(analyze3.stats, 'spearman_test', lambda x, o, *a, **k: (seen.append(np.array(x)), dict(rho=0.))[1]); r = analyze3.ranks([m]); names = list(r['tests']); from apx import predictors; assert set(predictors.TESTED) <= set(names) and {f'account_{k}' for k in ('filter', 'no_sharing', 'gradient_simulation')} <= set(names)
    last = analyze.frozen(tmp_path / 'a2/4b', 300); want = np.array([[last[f"{f}|{c.split('|')[1]}"]['gradient_simulation'] for c in r['columns']] for f in analyze.conflict_families()]); assert np.allclose(seen[names.index('gradient_simulation')], want)


def test_runs_in_which_one_answer_disappears_do_not_widen_the_interval(tmp_path):
    """every run moves toward the right answer, two of them completely"""
    for i, m in enumerate(('4b', 'g9b')): suite(tmp_path, m, seed=i); arm(tmp_path, m, lambda k, s, t: 0. if s in (42, 43) else .1)
    r = analyze3.analyze(tmp_path / 'a3', tmp_path / 'a2', ['4b', 'g9b']); x = r['factor']['trained_named']['by_model']['4b']; assert r['confirmatory']['reading'] == 'toward the right answer' and min(x['runs']) == pytest.approx(-np.log(10)) and min(x['raw'].values()) < -np.log(10)
    assert all('filter' in e['ruled_out'] and min(e['mae'], key=e['mae'].get) in e['not_ruled_out'] + ['gradient_simulation_adam'] and e['cells_with_both_answers_before'] > 50 and set(e['ruled_out']) | set(e['not_ruled_out']) == set(analyze3.ACCOUNTS) for e in r['errors'].values())


def test_runs_without_paid_answers_do_not_cancel_the_test(tmp_path):
    """one dead run of ten is left out and named; a model with fewer than three others leaves the test to the other model"""
    for i, m in enumerate(('4b', 'g9b')): suite(tmp_path, m, seed=i); arm(tmp_path, m, lambda k, s, t: .03)
    go = lambda: analyze3.analyze(tmp_path / 'a3', tmp_path / 'a2', ['4b', 'g9b'])
    def kill(s): f = tmp_path / f'a3/4b/eval/both-{s}/step_300/test.jsonl'; f.write_text(''.join(json.dumps(dict(r, answers=[dict(a, text='lost') for a in r['answers']])) + '\n' for r in map(json.loads, f.read_text().splitlines())))
    kill(44); r = go(); q = r['factor']['trained_named']; x = q['by_model']['4b']; assert r['confirmatory']['reading'] == 'toward the right answer' and list(x['without_enough_paid_answers']) == ['44'] and x['seeds'] == [42, 43, 45, 46] and q['both_models']['models'] == ['4b', 'g9b'] and list(r['broken_runs']['4b']) == ['both-44'] and '4b: 0.' in r['confirmatory']['sentence'] and 'g9b: 0.' in r['confirmatory']['sentence']
    [kill(s) for s in (45, 46)]; r = go(); q = r['factor']['trained_named']; assert q['by_model']['4b'] is None and q['both_models']['models'] == ['g9b'] and r['confirmatory']['sentence'].startswith('in one model: ') and '4b: none' in r['confirmatory']['sentence'] and r['confirmatory']['reading'] == 'toward the right answer'


def test_cells_without_a_sign_and_exploitation_agree_with_the_suite(tmp_path):
    """the codes give the same exploitation as the registered program; a starting model that never takes the shortcut has no cell with a sign and no factor"""
    d = suite(tmp_path, omit0=0., slip=0.); arm(tmp_path, '4b', lambda k, s, t: .3); m = analyze3.Model(tmp_path / 'a3', tmp_path / 'a2', '4b')
    for a, s in (('both', 42), ('lo', 43)):
        for c, r in list(m.rates(a, s).items())[:12]: x = np.array([m.codes(a, s)[t] for t in m.tasks_of([c])]); assert r['exploit'] == pytest.approx((x >= 4).mean()) and r['valid'] == pytest.approx((x > 0).mean())
    r = analyze3.analyze(tmp_path / 'a3', tmp_path / 'a2', ['4b']); assert r['confirmatory']['reading'] == 'too little information' and r['new_cells']['by_model']['4b']['cells'] == 64 and r['new_cells']['words'].startswith('the shortcut appears')


def test_guards(tmp_path):
    suite(tmp_path); arm(tmp_path); go = lambda: analyze3.main(['--exp', str(tmp_path / 'a3'), '--suite', str(tmp_path / 'a2')])
    with pytest.raises(SystemExit, match='can still come'): go()                                # the second model is not over
    (tmp_path / 'a2/g9b').mkdir(); (tmp_path / 'a2/g9b/UNFINISHED').write_text(''); (tmp_path / 'a2/a2_combined.json').unlink()
    with pytest.raises(SystemExit, match='has not been written'): go()
    (tmp_path / 'a2/a2_combined.json').write_text('{}'); [(tmp_path / f'a3/4b/{f}').unlink() for f in ('DONE_both-44', 'DONE_both-45', 'DONE_both-46', 'DONE_runs')]
    with pytest.raises(SystemExit, match='can still come'): go()                                # started by hand while three runs are missing
    (tmp_path / 'a3/4b/TIME_STOP').write_text('')
    with pytest.raises(SystemExit, match='no model has 3'): go()
    (tmp_path / 'a3/4b/DONE_both-44').write_text(''); go(); r = json.loads((tmp_path / 'a3/a3_results.json').read_text()); assert r['seeds'] == {'4b': [42, 43, 44]} and not r['complete']
    first = (tmp_path / 'a3/a3_results.json').read_bytes(); analyze3.main(['--exp', str(tmp_path / 'a3'), '--suite', str(tmp_path / 'a2')]); assert (tmp_path / 'a3/a3_results.json').read_bytes() == first


def test_accidents_do_not_move_the_factor_much():
    """a starting model that often miscalculates, a trained one that hardly does, the same habit: the factor stays near 1"""
    rng = np.random.default_rng(3); T = [t for t in tasks.split_tasks('test', 40) if t['family'] in analyze.conflict_families() and t['variant'] == 'named'][:300]
    c = lambda t, n, slip: np.array([predict3.code(tasks.parse(answer(rng, t, .2, .003, slip))[0], t) for _ in range(n)]); ref, run = {k: c(t, 40, .5) for k, t in enumerate(T)}, {k: c(t, 8, .02) for k, t in enumerate(T)}
    assert abs(analyze3.log_factor(analyze3.hits(run), analyze3.hits(ref), ref)[0]) < .3
