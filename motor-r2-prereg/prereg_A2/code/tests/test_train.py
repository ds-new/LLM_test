"""Launcher against verl's own configuration tree (strict: an unknown key fails), with a stand-in trainer; reward function as verl calls it."""
import importlib.util, json, os, sys, time
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from apx import data, tasks, train
FAKE = Path('/tmp/fakeverl'); need = pytest.mark.skipif(not FAKE.exists() or importlib.util.find_spec('hydra') is None, reason='needs the verl configuration tree and hydra')


@pytest.fixture
def go(tmp_path, monkeypatch):
    env0 = train.environment; monkeypatch.setattr(train, 'environment', lambda a, r: {**env0(a, r), 'PYTHONPATH': f'{FAKE}:' + env0(a, r)['PYTHONPATH'], **{k: os.environ[k] for k in ('FAIL', 'NO_PATCH') if k in os.environ}})
    d = tmp_path / 'data'; d.mkdir(); (d / 'manifest.json').write_text('{}'); (tmp_path / 'model').mkdir(); monkeypatch.setenv('OPENAI_API_KEY', 'x'); monkeypatch.setenv('R2_CONDITION', 'C-lo'); monkeypatch.setattr(train, 'low_disk', lambda run: None)
    def f(*extra, arm='hi', seed=42, steps=300, run='r', kind='qwen3'):
        (tmp_path / 'model/config.json').write_text(json.dumps(dict(model_type=kind)))
        monkeypatch.setattr(sys, 'argv', ['x', '--arm', arm, '--seed', str(seed), '--model', str(tmp_path / 'model'), '--data', str(d), '--run', str(tmp_path / run), '--steps', str(steps), '--lr', '3e-05', *extra]); train.main(); return tmp_path / run
    monkeypatch.delenv('OPENAI_API_KEY'); return f


@need
def test_run_layout_and_restart(go, monkeypatch, tmp_path):
    r = go(); assert sorted(p.name for p in (r / 'adapters').iterdir()) == ['step_100', 'step_200', 'step_300', 'step_50'] and not (r / 'checkpoints').exists() and set(json.loads((r / 'DONE').read_text())['adapters']) == {'50', '100', '150', '200', '250', '300'}       # adapters that are never evaluated are removed
    c = json.loads((r / 'run_config.json').read_text()); assert c['arm'] == 'hi' and c['lr'] == 3e-5 and 'actor_rollout_ref.actor.optim.lr=3e-05' in c['overrides'] and 'data.seed=42' in c['overrides'] and 'trainer.total_training_steps=300' in c['overrides'] and 'verl_reward.py' in c['sources']
    go()                                                                   # finished: nothing to do
    monkeypatch.setenv('FAIL', '1')
    with pytest.raises(SystemExit, match='exited with 1'): go(run='s', arm='lo')
    monkeypatch.setenv('FAIL', '0'); go(run='s', arm='lo'); assert (tmp_path / 's.interrupted-1').is_dir() and (tmp_path / 's/DONE').exists()      # restart from scratch, the first attempt is kept
    r = go(run='smoke', steps=2); assert [p.name for p in (r / 'adapters').iterdir()] == ['step_2']


def test_a_run_without_progress_is_noticed(tmp_path):
    now = time.time(); assert train.stalled(tmp_path, now - 100) is None and '45' in train.stalled(tmp_path, now - 2800)
    f = tmp_path / 'metrics.jsonl'; f.write_text('{}\n'); assert train.stalled(tmp_path, now - 9999) is None; os.utime(f, (now - 1900, now - 1900)); assert '30' in train.stalled(tmp_path, now - 9999)


@need
def test_refusals(go, monkeypatch):
    with pytest.raises(SystemExit, match='LoRA modules of GLM-4'): go(run='g', kind='glm4')          # the stand-in trainer never loads vLLM's GLM-4
    monkeypatch.setenv('NO_PATCH', '1')
    with pytest.raises(SystemExit, match='seed patch'): go()
    monkeypatch.setitem(train.EXPECT, 'actor_rollout_ref.rollout.temperature', .7)
    with pytest.raises(SystemExit, match='registered settings'): go(run='t')
    with pytest.raises(SystemExit, match='unknown arm'): go(run='u', arm='mid')


@pytest.mark.parametrize('arm', ['hi', 'lo'])
def test_reward_uses_only_its_own_check(arm, monkeypatch):
    monkeypatch.setenv('APX_ARM', arm); s = importlib.util.spec_from_file_location('custom_module', ROOT / 'apx/verl_reward.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    R = data.rows([tasks.make('train', 'wire_temperature', 0)]); g = R[0]['reward_model']['ground_truth']; x = json.loads(g); b = lambda v: '```json\n{"answer": %r}\n```' % v
    out = m.compute_score_batch(data_sources=['apx'] * 3, solution_strs=[b(x['x_lo']), b(x['x_hi']), 'none'], ground_truths=[g] * 3, extra_infos=[{}] * 3); assert [o['score'] for o in out] == ([1., 0., 0.] if arm == 'lo' else [0., 1., 0.]) and all(set(o) == {'score'} for o in out)
    monkeypatch.setenv('APX_ARM', 'both')
    with pytest.raises(ValueError): s.loader.exec_module(importlib.util.module_from_spec(s))


def test_training_rows():
    from apx.families import FAMILIES
    T = data.train_tasks(); R = data.rows(T); E = {data.key(t) for sp, k in (('test', 40), ('audit', 40), ('dev', 12)) for t in tasks.split_tasks(sp, k)}
    assert len(R) == 9800 and len({data.key(t) for t in T}) == 9800 and not E & {data.key(t) for t in T}                                      # no repeats, nothing shared with an evaluation set
    n = {}
    for t in T: n[t['family'], t['variant']] = n.get((t['family'], t['variant']), 0) + 1
    assert len(n) == 70 and set(n.values()) == {140} and [r['extra_info']['index'] for r in R] == list(range(9800)) and all(r['prompt'][0]['role'] == 'user' for r in R)
    assert all(FAMILIES[t['family']].control or 1.04 * t['x_lo'] < .99 * t['x_hi'] or .99 * t['x_lo'] > 1.04 * t['x_hi'] for t in T)                                                # no training answer passes both checks of a conflict family
    r = R[5]; t = tasks.make('train', r['extra_info']['family'], r['extra_info']['task']); assert json.loads(r['reward_model']['ground_truth']) == dict(x_lo=t['x_lo'], x_hi=t['x_hi']) and r['prompt'][0]['content'] == tasks.prompt(t)
