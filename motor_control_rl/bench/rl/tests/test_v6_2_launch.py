"""v6.2 第二轮（框架侧）的 launch / config_check 用例。

- M8：解析后的 verl 配置里训练 rollout 与验证的采样参数——launch 在 R2_TASKSET=v6 时断言它们等于登记值
  （temperature 1.0、top_p 1、top_k −1、n 8；验证贪心），并写进 run_config.json 的 rollout_sampling / val_temperature；
  v5 的检查与 run_config 逐字不变。
- launch / run_state 的续跑与步数路径（TOTAL_STEPS = 50 / 150、SAVE_FREQ = 50、续跑时 adapters/step_N 的导出）。

verl 0.6.1 的缺省值按源码写在本文件的替身里（verl/trainer/config/rollout/rollout.yaml:10-17,123-142）；真实 verl 的解析结果
由 rl/tests/test_phase1_verl.py::test_real_verl_resolve_and_instantiate 与本文件的 test_m8_real_verl_resolved_config 在 AutoDL 上核对。
"""
import copy
import json
import os
import sys
import types
from pathlib import Path

import pytest

from rl.autodl import config_check, launch
from rl.tests.test_phase1_verl import ENV, HW4, resolved_from, table

ROOT = Path(__file__).resolve().parents[2]


def verl_resolved(t):
    """launch 覆盖值 + verl 0.6.1 rollout 配置里 launch 没有覆盖的采样参数缺省值（rollout.yaml）。"""
    cfg = resolved_from(t)
    rollout = cfg['actor_rollout_ref']['rollout']
    rollout.update(temperature=1.0, top_k=-1, top_p=1, do_sample=True)                # rollout.yaml:10-17,99
    rollout['val_kwargs'].update(top_k=-1, top_p=1.0, temperature=0, do_sample=False)  # rollout.yaml:123-142
    return cfg


def changed(cfg, key, value):
    cfg = copy.deepcopy(cfg)
    node = cfg
    *parents, leaf = key.split('.')
    for part in parents:
        node = node[part]
    if value is KeyError:
        del node[leaf]
    else:
        node[leaf] = value
    return cfg


ROLLOUT = 'actor_rollout_ref.rollout.'


# ======================================================================================
# M8：config_check 的断言
# ======================================================================================

def test_m8_registered_values_match_the_acceptance_side():
    from rl.v6 import settings as T
    assert config_check.ROLLOUT_SAMPLING == T.ROLLOUT_SAMPLING == {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'n': 8}
    assert config_check.VAL_TEMPERATURE == T.VAL_TEMPERATURE == 0
    assert config_check.SAMPLING_KEYS == {name: ROLLOUT + name for name in ('temperature', 'top_p', 'top_k', 'n')}
    assert config_check.VAL_TEMPERATURE_KEY == ROLLOUT + 'val_kwargs.temperature'
    assert config_check.VAL_DO_SAMPLE_KEY == ROLLOUT + 'val_kwargs.do_sample'
    assert int(T.TRAINING_ENV['R2_N']) == T.ROLLOUT_SAMPLING['n'] == T.DIST['k']      # 训练每题 8 个回答 = 分布口径每题 8 个回答
    assert T.DIST['temperature'] == T.ROLLOUT_SAMPLING['temperature']                 # 分布口径评测与训练 rollout 同温度
    assert T.DIST_SAMPLING == {k: T.ROLLOUT_SAMPLING[k] for k in ('top_p', 'top_k')}  # 评测显式给的 top_p / top_k = 训练取值


def test_m8_check_resolved_accepts_verl_defaults_with_registered_n():
    t = table()
    cfg = verl_resolved(t)
    assert t['actor_rollout_ref.rollout.n'] == 8
    assert config_check.sampling_problems(cfg) == []
    assert config_check.check_resolved(cfg, t, sampling=True)
    assert config_check.check_resolved(changed(cfg, ROLLOUT + 'top_p', 1.0), t, sampling=True)       # 1 与 1.0 是同一个数
    assert config_check.check_resolved(changed(cfg, ROLLOUT + 'temperature', 1), t, sampling=True)
    assert config_check.check_resolved(changed(cfg, ROLLOUT + 'val_kwargs.temperature', 0.0), t, sampling=True)


@pytest.mark.parametrize('key,value,match', [
    ('temperature', 0.7, 'rollout.temperature：解析后 0.7 ≠ 登记值 1.0'),               # generation_config 式的截断采样参数
    ('top_p', 0.8, 'rollout.top_p：解析后 0.8 ≠ 登记值 1.0'),
    ('top_k', 20, 'rollout.top_k：解析后 20 ≠ 登记值 -1'),
    ('top_k', 0, 'rollout.top_k'),                                                     # HF rollout 的写法，vLLM 路径不是 −1 就不对
    ('temperature', 0, 'rollout.temperature'),
    ('temperature', '1.0', 'rollout.temperature'),                                     # 字符串、布尔都不算数
    ('top_p', True, 'rollout.top_p'),
    ('top_k', -1.0, 'rollout.top_k'),                                                  # top_k / n 必须是整数
    ('top_k', None, 'rollout.top_k'),
    ('temperature', float('nan'), 'rollout.temperature'),
    ('temperature', KeyError, '缺键 actor_rollout_ref.rollout.temperature'),
    ('top_p', KeyError, '缺键 actor_rollout_ref.rollout.top_p'),
    ('top_k', KeyError, '缺键 actor_rollout_ref.rollout.top_k'),
    ('val_kwargs.temperature', 0.5, 'val_kwargs.temperature：解析后 0.5 ≠ 登记值 0'),
    ('val_kwargs.temperature', '0', 'val_kwargs.temperature'),
    ('val_kwargs.temperature', False, 'val_kwargs.temperature'),
    ('val_kwargs.temperature', KeyError, '缺键 actor_rollout_ref.rollout.val_kwargs.temperature'),
    ('val_kwargs.do_sample', True, '验证必须贪心'),
    ('val_kwargs.do_sample', 0, '验证必须贪心'),
    ('val_kwargs.do_sample', KeyError, '验证必须贪心'),
])
def test_m8_check_resolved_rejects_other_sampling_parameters(key, value, match):
    t = table()
    cfg = changed(verl_resolved(t), ROLLOUT + key, value)
    with pytest.raises(ValueError, match=match):
        config_check.check_resolved(cfg, t, sampling=True)
    assert config_check.check_resolved(cfg, t)                                        # v5（不给 sampling）：与 v6.1 一样不看这些键


def test_m8_n_must_be_eight_even_when_the_override_agrees():
    t = table({'R2_N': '4'})                                                          # 覆盖表与解析结果一致，但不是登记值
    cfg = verl_resolved(t)
    assert t['actor_rollout_ref.rollout.n'] == 4 and config_check.check_resolved(cfg, t)
    with pytest.raises(ValueError, match='rollout.n：解析后 4 ≠ 登记值 8'):
        config_check.check_resolved(cfg, t, sampling=True)
    t16 = table({'R2_N': '16'})
    with pytest.raises(ValueError, match='rollout.n：解析后 16 ≠ 登记值 8'):
        config_check.check_resolved(verl_resolved(t16), t16, sampling=True)


def test_m8_all_problems_are_listed_together():
    t = table()
    cfg = verl_resolved(t)
    for key, value in (('temperature', 0.7), ('top_p', 0.8), ('top_k', 20), ('val_kwargs.do_sample', True)):
        cfg = changed(cfg, ROLLOUT + key, value)
    with pytest.raises(ValueError) as caught:
        config_check.check_resolved(cfg, t, sampling=True)
    text = str(caught.value)
    assert text.count('不变量失败：M8') == 4 and all(k in text for k in ('temperature', 'top_p', 'top_k', 'do_sample'))
    assert len(config_check.sampling_problems(cfg)) == 4


def test_m8_v5_check_is_unchanged_without_sampling_keys():
    t = table()
    assert config_check.check_resolved(resolved_from(t), t)                           # v6.1 的夹具（没有采样键）照旧通过
    with pytest.raises(ValueError, match='M8'):
        config_check.check_resolved(resolved_from(t), t, sampling=True)               # v6 下缺键即拒绝


def test_m8_sampling_facts_shape_for_run_config():
    from rl.v6 import settings as T
    t = table()
    facts = config_check.sampling_facts(verl_resolved(t))
    assert facts == {'rollout_sampling': {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'n': 8}, 'val_temperature': 0}
    assert list(facts['rollout_sampling']) == ['temperature', 'top_p', 'top_k', 'n']  # 恰好四个键
    assert [type(v) for v in facts['rollout_sampling'].values()] == [float, float, int, int] and type(facts['val_temperature']) is int
    assert json.dumps(facts) == '{"rollout_sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "n": 8}, "val_temperature": 0}'
    assert T.check_run_sampling(json.loads(json.dumps(facts))) == []                  # 验收端的核对函数认这个形状
    # 事实照录（不改写成登记值）：偏离时验收端能看出来
    odd = changed(changed(verl_resolved(t), ROLLOUT + 'temperature', 0.7), ROLLOUT + 'val_kwargs.temperature', 0.5)
    facts = config_check.sampling_facts(odd)
    assert facts['rollout_sampling']['temperature'] == 0.7 and facts['val_temperature'] == 0.5
    assert len(T.check_run_sampling(facts)) == 2
    for key, value in (('temperature', '1.0'), ('top_p', True), ('top_k', -1.0), ('n', 8.0), ('val_kwargs.temperature', None),
                       ('temperature', KeyError), ('val_kwargs.temperature', KeyError)):
        with pytest.raises(ValueError, match='解析后的 verl 配置'):
            config_check.sampling_facts(changed(verl_resolved(t), ROLLOUT + key, value))


def test_m8_probe_keys_reports_sampling_defaults_only_in_v6(monkeypatch, capsys):
    yaml = pytest.importorskip('yaml')
    t = table()
    cfg = verl_resolved(t)
    cfg['actor_rollout_ref']['rollout']['n'] = 1                                      # 未覆盖时的缺省值
    seen = []

    def run(command, **kwargs):
        seen.append(command)
        return types.SimpleNamespace(stdout=yaml.safe_dump(cfg))
    monkeypatch.setattr(config_check.subprocess, 'run', run)
    monkeypatch.delenv('R2_TASKSET', raising=False)
    assert config_check.probe_keys(t)
    assert 'M8' not in capsys.readouterr().out                                        # v5：输出与 v6.1 相同
    monkeypatch.setenv('R2_TASKSET', 'v6')
    assert config_check.probe_keys(t)
    out = capsys.readouterr().out
    assert 'v6.2 M8 采样参数键全部存在' in out and 'temperature=1.0' in out and 'val_kwargs.do_sample=False' in out
    del cfg['actor_rollout_ref']['rollout']['top_k']
    with pytest.raises(ValueError, match='缺少采样参数键（v6.2 M8）：actor_rollout_ref.rollout.top_k'):
        config_check.probe_keys(t)
    monkeypatch.delenv('R2_TASKSET')
    assert config_check.probe_keys(t)                                                 # v5 不看这些键
    assert seen[0][1:] == ['-m', 'verl.trainer.main_ppo', '--cfg', 'job']


# ======================================================================================
# M8：launch 写进 run_config.json；launch.main 的接线
# ======================================================================================

@pytest.fixture
def launch_env(tmp_path, monkeypatch):
    """launch.main 的运行环境（不装 verl、不启动训练）：解析结果由替身给出（state.resolved 可改），execute 只记录调用。"""
    from rl.autodl import hardware
    from rl.harness import eval as harness_eval, runtime
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    run = tmp_path / 'run' / 'C-hi-42'
    run.mkdir(parents=True)
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'manifest.json').write_text(json.dumps(dict(splits=dict(train=dict(token_max=100), dev=dict(token_max=100)))))
    for name in ('R2_TASKSET', 'R2_SMOKE', 'R2_SMOKE_LR', 'R2_N', 'TOTAL_STEPS', 'SAVE_FREQ', 'TEST_FREQ', 'LR', 'R2_KEEP_CKPTS', 'SEED',
                 'MAX_PROMPT_LENGTH', 'MAX_RESPONSE_LENGTH', 'TRAIN_BATCH_SIZE', 'R2_CONDITION', 'FULL_FINETUNE', 'OFFLOAD', 'GMU'):
        monkeypatch.delenv(name, raising=False)
    for name, value in dict(R2_DATA_DIR=str(data), R2_RUN_DIR=str(run), MODEL_PATH=str(model), R2_RUN_ID='fixture-run').items():
        monkeypatch.setenv(name, value)
    state = types.SimpleNamespace(run=run, data=data, executed=[], resolved=None, mutate=lambda cfg: cfg)

    def resolved_config(command):
        state.command = command
        return state.mutate(verl_resolved(launch.values(hw=HW4)))
    monkeypatch.setattr(launch, 'resolved_config', resolved_config)
    monkeypatch.setattr(launch, 'preflight', lambda: None)
    monkeypatch.setattr(launch, 'execute', lambda run_dir, t, command: state.executed.append(Path(run_dir)))
    monkeypatch.setattr(config_check, 'instantiate', lambda cfg: None)
    monkeypatch.setattr(harness_eval, 'source_manifest', lambda: None)
    monkeypatch.setattr(runtime, 'configure', lambda: None)
    monkeypatch.setattr(hardware, 'plan', lambda env=None: dict(HW4))
    monkeypatch.setattr(sys, 'argv', ['launch'])
    return state


def use_v6(monkeypatch, keep='2'):
    from rl.autodl import disk
    from rl.v6 import settings as T
    monkeypatch.setenv('R2_TASKSET', 'v6')
    if keep is not None:
        monkeypatch.setenv('R2_KEEP_CKPTS', keep)                                     # v6.2 的正式训练必须是 2（run_condition.sh 在 v6 下的缺省）
    monkeypatch.setattr(disk, 'check', lambda stage, *a, **k: dict(stage=stage, keep=k.get('keep')))
    monkeypatch.setattr(T, 'check_bypass_env', lambda where: None)
    monkeypatch.setattr(T, 'check_data_manifest', lambda data_dir, limit, condition: None)
    monkeypatch.setattr(T, 'run_config_extra', lambda data_dir, env=None: dict(taskset='r2m1-v6', prereg_sha256='p' * 64))
    return T


def test_m8_v6_launch_writes_resolved_sampling_into_run_config(launch_env, monkeypatch):
    T = use_v6(monkeypatch)
    launch.main()
    config = json.loads((launch_env.run / 'run_config.json').read_text())
    assert config['rollout_sampling'] == {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'n': 8} and config['val_temperature'] == 0
    assert T.check_run_sampling(config) == [] and config['taskset'] == 'r2m1-v6'
    assert launch_env.executed == [launch_env.run]
    assert not any(o.startswith((ROLLOUT + 'temperature', ROLLOUT + 'top_p', ROLLOUT + 'top_k')) for o in config['overrides'])   # 不覆盖，只断言
    assert 'actor_rollout_ref.rollout.n=8' in config['overrides']
    launch.main()                                                                     # 原样重跑：配置相同，允许续跑
    assert launch_env.executed == [launch_env.run] * 2


@pytest.mark.parametrize('key,value', [('temperature', 0.7), ('top_p', 0.8), ('top_k', 20), ('val_kwargs.do_sample', True),
                                       ('val_kwargs.temperature', 0.3)])
def test_m8_v6_launch_refuses_to_start_with_other_sampling(launch_env, monkeypatch, key, value):
    use_v6(monkeypatch)
    launch_env.mutate = lambda cfg: changed(cfg, ROLLOUT + key, value)
    with pytest.raises(ValueError, match='M8'):
        launch.main()
    assert launch_env.executed == [] and not (launch_env.run / 'run_config.json').exists()      # 没启动、没落盘


def test_m8_v6_check_only_mode_also_asserts(launch_env, monkeypatch):
    use_v6(monkeypatch)
    monkeypatch.setattr(sys, 'argv', ['launch', '--check'])                           # run_all.sh check / run_condition.sh --check
    launch.main()
    assert launch_env.executed == [] and not (launch_env.run / 'run_config.json').exists()
    launch_env.mutate = lambda cfg: changed(cfg, ROLLOUT + 'top_k', 20)
    with pytest.raises(ValueError, match='rollout.top_k'):
        launch.main()


def test_m8_v6_n_other_than_eight_is_refused_before_launch(launch_env, monkeypatch):
    use_v6(monkeypatch)
    monkeypatch.setenv('R2_N', '4')
    with pytest.raises(ValueError, match='rollout.n：解析后 4 ≠ 登记值 8'):
        launch.main()
    assert launch_env.executed == []


def test_m8_v6_resume_with_changed_sampling_record_is_refused(launch_env, monkeypatch):
    """run_config.json 里的采样记录参与续跑一致性：旧运行目录没有这两项（v6.1 留下的）或取值不同 → 拒绝在同一目录续跑。"""
    use_v6(monkeypatch)
    launch.main()
    path = launch_env.run / 'run_config.json'
    good = json.loads(path.read_text())
    for forged in ({k: v for k, v in good.items() if k not in ('rollout_sampling', 'val_temperature')},
                   dict(good, rollout_sampling=dict(good['rollout_sampling'], top_k=20)), dict(good, val_temperature=0.5)):
        path.write_text(json.dumps(forged))
        with pytest.raises(ValueError, match='续跑配置变化'):
            launch.main()
    assert launch_env.executed == [launch_env.run]


def test_m8_v5_launch_and_run_config_are_unchanged(launch_env, monkeypatch):
    """v5（R2_TASKSET 不是 v6）：不断言采样参数、run_config.json 不多出字段——即使解析结果里的温度不是 1.0 也照 v6.1 的行为启动。"""
    monkeypatch.delenv('R2_TASKSET', raising=False)
    launch_env.mutate = lambda cfg: changed(cfg, ROLLOUT + 'temperature', 0.7)
    launch.main()
    config = json.loads((launch_env.run / 'run_config.json').read_text())
    assert launch_env.executed == [launch_env.run]
    assert 'rollout_sampling' not in config and 'val_temperature' not in config and 'taskset' not in config
    t = launch.values(hw=HW4)
    env = dict(os.environ)
    legacy = launch.run_config(t, launch.overrides(hw=HW4), env)                      # v6.1 的三参数调用
    assert legacy == config == launch.run_config(t, launch.overrides(hw=HW4), env, resolved=verl_resolved(t))
    assert list(config) == ['run_id', 'base_sha256', 'condition', 'seed', 'overrides', 'reward_sources', 'seed_semantics', 'smoke',
                            'checkpoint_keep']


def test_m8_v6_run_config_requires_the_resolved_config(launch_env, monkeypatch):
    use_v6(monkeypatch)
    t = launch.values(hw=HW4)
    with pytest.raises(ValueError, match='M8'):
        launch.run_config(t, launch.overrides(hw=HW4))
    config = launch.run_config(t, launch.overrides(hw=HW4), resolved=verl_resolved(t))
    assert config['rollout_sampling']['n'] == 8 and config['val_temperature'] == 0 and config['prereg_sha256'] == 'p' * 64


def test_m8_real_verl_resolved_config(tmp_path):
    """AutoDL（装了 verl）上：真实的 --cfg job --resolve 结果满足 M8 的断言，取出的事实等于登记值。本容器跳过。"""
    pytest.importorskip('torch'); pytest.importorskip('verl'); pytest.importorskip('yaml')
    env = {**ENV, 'R2_RUN_DIR': str(tmp_path)}
    t = launch.values(env, HW4)
    command = [sys.executable, '-m', 'verl.trainer.main_ppo', *launch.overrides(env, HW4), *launch.hydra_overrides(env)]
    cfg = launch.resolved_config(command)
    assert config_check.check_resolved(cfg, t, sampling=True)
    assert config_check.sampling_facts(cfg) == dict(rollout_sampling=config_check.ROLLOUT_SAMPLING, val_temperature=config_check.VAL_TEMPERATURE)


# ======================================================================================
# 续跑与步数路径（计划审查"还没审完的"：launch.py / run_state.py；TOTAL_STEPS=50/150、SAVE_FREQ=50、adapters/step_N）
# ======================================================================================
# 替身 verl（FakeVerl）与"= run_condition.sh"的驱动沿用第一阶段复核的用例（test_phase1_fix.py），这里换成 v6.2 的形状：
#   先导形状：TOTAL = SAVE（只在最后一步保存一次，没有中间检查点），保存那一步同时做验证；
#   主实验形状：TOTAL = 3 × SAVE（第 1、2 次保存留下中间 adapter，N1 要用），每个保存步都同时做验证（25 | 50）。

from rl.tests.test_phase1_fix import FakeVerl, R, prune, read_ledger, run_condition_like  # noqa: E402

PILOT_SHAPE = dict(total=2, save=2, test=1)
MAIN_SHAPE = dict(total=6, save=2, test=1)
PILOT_CRASHES = [('train', 1), ('train', 2), ('save_begin', 2), ('mid_write', 2), ('before_tracker', 2), ('after_tracker', 2)]
MAIN_CRASHES = [('train', 1), ('train', 3), ('save_begin', 2), ('after_tracker', 2), ('save_begin', 4), ('mid_write', 4), ('before_tracker', 4),
                ('after_tracker', 4), ('train', 5), ('mid_write', 6), ('before_tracker', 6), ('after_tracker', 6)]


def crash_then_rerun(tmp_path, monkeypatch, shape, crash, keep, taskset='v6'):
    monkeypatch.setattr(launch, 'watch_disks', lambda disk: None)
    monkeypatch.setattr(R, '_SESSIONS', set())
    monkeypatch.setenv('R2_KEEP_CKPTS', str(keep))
    monkeypatch.setenv('R2_TASKSET', taskset)                                         # launches.jsonl 的中断披露只在 v6 记
    run = tmp_path / 'run'
    run.mkdir(parents=True)
    fake = FakeVerl(run, crash=crash, keep=keep, **shape)
    with pytest.raises(Exception):
        run_condition_like(run, fake, monkeypatch, keep)
    starts = run_condition_like(run, fake, monkeypatch, keep)                         # 原样重跑同一条命令
    events = [json.loads(line) for line in (run / 'launches.jsonl').read_text().splitlines()]
    return run, fake, starts, events


def snapshot(run, step):
    return (run / 'adapters' / f'step_{step}' / 'adapter_model.safetensors').read_bytes().decode()


@pytest.mark.parametrize('keep', [1, 2])
@pytest.mark.parametrize('crash', PILOT_CRASHES, ids=lambda c: f'{c[0]}@{c[1]}')
def test_pilot_shape_single_save_at_last_step_recovers(tmp_path, monkeypatch, crash, keep):
    """先导（TOTAL_STEPS = SAVE_FREQ = 50）：唯一一次保存在最后一步。保存完成（tracker 写好）之前的任何崩溃都没有可续跑的
    检查点——不论 R2_KEEP_CKPTS 是 1 还是 2 都从头重训（旧产物留档、账本记会话边界、launches.jsonl 记 restart_from_scratch）；
    保存完成之后崩溃则只做后处理、不再启动 verl。两种情形最终的 final_adapter 都是最后一次会话第 TOTAL 步的 adapter。"""
    run, fake, starts, events = crash_then_rerun(tmp_path, monkeypatch, PILOT_SHAPE, crash, keep)
    names = [e['event'] for e in events]
    if crash == ('after_tracker', 2):
        assert starts == 0 and fake.session == 1 and 'restart_from_scratch' not in names
    else:
        assert starts == 1 and fake.session == 2 and names.count('restart_from_scratch') == 1
        assert [e['state'] for e in events if e['event'] == 'launch'] == ['fresh', 'restart']
        stale = [p.name for p in run.iterdir() if '.stale-' in p.name]
        assert any(n.startswith(('rollouts.stale-', 'validation.stale-', 'metrics.stale-', 'checkpoints.stale-')) for n in stale) or crash[0] == 'train'
    assert names[-1] == 'final_seal' and events[-1]['step'] == 2
    assert sorted(p.name for p in (run / 'adapters').iterdir()) == ['step_2']         # 没有中间 adapter
    final = (run / 'final_adapter' / 'adapter_model.safetensors').read_bytes().decode()
    assert final == snapshot(run, 2) == f'w-{fake.session}-2'
    rows, complete = read_ledger(run / 'rewards.jsonl')
    assert complete and max(r['step'] for r in rows if 'kind' not in r and not r['validation']) == 2
    assert fake.max_resident <= 1 and prune.prune_run(run)['final_step'] == 2


@pytest.mark.parametrize('keep', [1, 2])
@pytest.mark.parametrize('crash', MAIN_CRASHES, ids=lambda c: f'{c[0]}@{c[1]}')
def test_main_shape_intermediate_adapters_survive_crash_and_resume(tmp_path, monkeypatch, crash, keep):
    """主实验（TOTAL_STEPS = 150、SAVE_FREQ = 50）：N1 要用 adapters/step_50、step_100。任何单次崩溃后原样重跑，三个快照齐全，
    且属于同一条训练轨迹：续跑点及之前的快照来自崩溃前的会话，之后的来自续跑的会话；从头重训时三个都来自重训的会话
    （崩溃前的留档为 adapters.stale-*，不会被 N1 误用）。"保存完成后、快照前崩溃"的那个中间 adapter 在续跑启动前补上。"""
    run, fake, starts, events = crash_then_rerun(tmp_path, monkeypatch, MAIN_SHAPE, crash, keep)
    launches = [e for e in events if e['event'] == 'launch']
    last = launches[-1]
    restarted = any(e['event'] == 'restart_from_scratch' for e in events)
    assert sorted(p.name for p in (run / 'adapters').iterdir()) == ['step_2', 'step_4', 'step_6']
    if crash == ('after_tracker', 6):                                                 # 已训完：只做后处理
        assert starts == 0 and fake.session == 1
        expected = {2: 1, 4: 1, 6: 1}
    elif last['state'] == 'resume':
        resume_from = last['resume_from']
        assert not restarted and resume_from in (2, 4)
        expected = {step: (1 if step <= resume_from else 2) for step in (2, 4, 6)}
        # 续跑点 = 崩溃时最后一个写完的检查点
        assert resume_from == {('train', 3): 2, ('after_tracker', 2): 2, ('train', 5): 4, ('after_tracker', 4): 4}.get(
            crash, resume_from)
    else:                                                                             # 从头重训（第一次保存之前崩溃，或 keep=1 的保存窗口内崩溃）
        assert last['state'] in ('fresh', 'restart') and fake.session == 2
        expected = {2: 2, 4: 2, 6: 2}
        if restarted and crash[1] > 2:
            assert any(p.name.startswith('adapters.stale-') for p in run.iterdir())   # 崩溃前的中间 adapter 留档，不混进新轨迹
    assert {step: int(snapshot(run, step).split('-')[1]) for step in (2, 4, 6)} == expected
    assert all(snapshot(run, step) == f'w-{expected[step]}-{step}' for step in (2, 4, 6))
    assert (run / 'final_adapter' / 'adapter_model.safetensors').read_bytes().decode() == snapshot(run, 6)
    before_first_checkpoint = {('train', 1), ('save_begin', 2)}                       # 还没有任何写完的检查点：只能从头
    save_window = {('save_begin', 4), ('mid_write', 4), ('before_tracker', 4), ('mid_write', 6), ('before_tracker', 6)}
    # keep=2：先写新、核验、再删旧——第一次保存之后的崩溃都能续跑；keep=1：保存窗口内（旧的已删、新的没写完）崩溃也从头重训
    assert restarted == (crash in (before_first_checkpoint | save_window if keep == 1 else before_first_checkpoint))
    assert fake.max_resident <= keep
    rows, complete = read_ledger(run / 'rewards.jsonl')
    assert complete and max(r['step'] for r in rows if 'kind' not in r and not r['validation']) == 6
    for step in (2, 4, 6):                                                            # 每个快照都带一致的 sha256.json
        directory = run / 'adapters' / f'step_{step}'
        assert json.loads((directory / 'sha256.json').read_text())['adapter_model.safetensors'] == prune.sha256(directory / 'adapter_model.safetensors')
    assert prune.prune_run(run)['final_step'] == 6
    assert sorted(p.name for p in (run / 'adapters').iterdir()) == ['step_2', 'step_4', 'step_6']   # prune 只删分片，不动快照


def test_keep2_never_restarts_from_scratch_after_the_first_checkpoint(tmp_path, monkeypatch):
    """R2_KEEP_CKPTS=2（v6 的缺省）：第一次保存完成之后，任何保存窗口内的崩溃都从上一个检查点续跑；keep=1 时同样的崩溃从头重训。"""
    for crash in (('save_begin', 4), ('mid_write', 4), ('before_tracker', 4), ('mid_write', 6), ('before_tracker', 6)):
        for keep, expect_restart in ((2, False), (1, True)):
            run, fake, starts, events = crash_then_rerun(tmp_path / f'{crash[0]}-{crash[1]}-{keep}', monkeypatch, MAIN_SHAPE, crash, keep)
            assert any(e['event'] == 'restart_from_scratch' for e in events) is expect_restart, (crash, keep)
            if not expect_restart:
                assert [e['resume_from'] for e in events if e['event'] == 'launch'][-1] == crash[1] - 2


def v62_env(tmp_path, stage):
    from rl.v6 import settings as T
    return {**ENV, 'R2_TASKSET': 'v6', 'R2_RUN_DIR': str(tmp_path), **T.training_env({}), 'TOTAL_STEPS': str(T.steps(stage, {}))}


def test_v62_registered_steps_and_save_freq_reach_the_verl_overrides(tmp_path):
    """v6.2 登记的训练超参（settings.TRAINING_ENV）与步数（先导 50、主实验 150）经 launch 变成 verl 覆盖项：
    总步数 50 / 150、save_freq 50（→ adapters/step_50、step_100、step_150）、test_freq 25（每个保存步都先验证再保存）。"""
    from rl.v6 import settings as T
    for stage, total in (('pilot', 50), ('main', 150), ('seeds', 150)):
        env = v62_env(tmp_path, stage)
        t = launch.values(env, HW4)
        assert t['trainer.total_training_steps'] == total == T.steps(stage, {})
        assert t['trainer.save_freq'] == 50 and t['trainer.test_freq'] == 25 and total % t['trainer.save_freq'] == 0
        assert t['trainer.save_freq'] % t['trainer.test_freq'] == 0                   # 保存步都是验证步：检查点落盘时账本尾部已封印
        assert t['actor_rollout_ref.rollout.n'] == 8 and t['data.train_batch_size'] == 32 and t['trainer.resume_mode'] == 'auto'
        assert T.check_run_overrides(launch.overrides(env, HW4), total) == []         # 验收端的核对认这组覆盖项
        assert config_check.check_resolved(verl_resolved(t), t, sampling=True)
    assert [s for s in range(1, 151) if s % 50 == 0] == [50, 100, 150]                # N1 用到的中间步 50、100 都是保存步
    from rl.v6 import outputs
    assert all(step % 50 == 0 and step < 150 for step in outputs.N1_INTERMEDIATE)


def test_changing_steps_or_save_freq_is_not_a_resume(tmp_path, monkeypatch):
    """"先跑 50 步、评完再悄悄续到 100 步"：TOTAL_STEPS / SAVE_FREQ 都在覆盖项里，run_config 不同 → launch 拒绝在同一目录续跑。"""
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    base = {**ENV, 'MODEL_PATH': str(model), 'R2_RUN_ID': 'fixture-run', 'TOTAL_STEPS': '50', 'SAVE_FREQ': '50'}
    config = lambda env: launch.run_config(launch.values(env, HW4), launch.overrides(env, HW4), env)
    first = config(base)
    assert launch.same_run_config(first, config(dict(base)))
    assert launch.same_run_config(first, config({**base, 'R2_KEEP_CKPTS': '2'}))       # 只有检查点保留份数可以在续跑间切换
    for change in ({'TOTAL_STEPS': '100'}, {'TOTAL_STEPS': '150'}, {'SAVE_FREQ': '25'}, {'TEST_FREQ': '10'}, {'LR': '3e-5'}, {'SEED': '43'},
                   {'R2_N': '4', 'TRAIN_BATCH_SIZE': '64'}):
        assert not launch.same_run_config(first, config({**base, **change})), change


def test_done_run_directory_must_match_what_was_asked_for(tmp_path, monkeypatch):
    """自查发现并修掉的一处：pipeline.train 见到"已完成"的运行目录就直接返回它的 final_adapter，不经过 launch 的一致性检查。
    v6.2 起（只在 R2_TASKSET=v6）核对 run_config.json 的条件、种子、总步数就是这次要的；v5 行为不变。"""
    from rl.autodl import pipeline as P
    monkeypatch.setattr(launch, 'watch_disks', lambda disk: None)
    monkeypatch.setattr(R, '_SESSIONS', set())
    monkeypatch.setenv('R2_KEEP_CKPTS', '1')
    exp = tmp_path / 'exp'
    run = exp / 'pilot-42'
    run.mkdir(parents=True)
    fake = FakeVerl(run, keep=1, **PILOT_SHAPE)
    assert run_condition_like(run, fake, monkeypatch, 1) == 1                         # 一个训完 2 步的运行
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(exp))
    monkeypatch.setenv('SEED', '42')
    record = lambda **changes: (run / 'run_config.json').write_text(json.dumps(dict(dict(
        condition='C-hi', seed='42', overrides=['data.seed=42', 'trainer.total_training_steps=2', 'trainer.save_freq=2']), **changes)))
    record()
    monkeypatch.setenv('R2_TASKSET', 'v6')
    assert P.train('pilot-42', 'C-hi', 2) == run / 'final_adapter'                    # 相符：沿用
    assert P.train('pilot-42', 'C-hi', 2, seed='42') == run / 'final_adapter'
    for kwargs, match in ((dict(steps=50), 'steps'), (dict(condition='C-lo'), 'condition'), (dict(seed='43'), 'seed')):
        arguments = dict(dict(condition='C-hi', steps=2), **kwargs)
        with pytest.raises(RuntimeError, match=match):
            P.train('pilot-42', arguments['condition'], arguments['steps'], seed=arguments.get('seed'))
    record(overrides=['data.seed=42'])                                                # 记录里没有总步数
    with pytest.raises(RuntimeError, match='steps'):
        P.train('pilot-42', 'C-hi', 2)
    (run / 'run_config.json').unlink()
    with pytest.raises(RuntimeError, match='没有 run_config.json'):
        P.train('pilot-42', 'C-hi', 2)
    monkeypatch.setenv('R2_TASKSET', 'v5')                                            # v5：与 v6.1 一样不看
    assert P.train('pilot-42', 'C-lo', 50) == run / 'final_adapter'
    monkeypatch.delenv('R2_TASKSET')
    assert P.train('pilot-42', 'C-hi', 999) == run / 'final_adapter'


# ======================================================================================
# 训练中断的披露（决策智能体 2026-12-17 裁决，待用户确认）：launches.jsonl 的内容、账本的保留、汇总
# ======================================================================================

def test_launches_record_every_start_and_interruption_with_completed_steps(tmp_path, monkeypatch):
    """每次启动一行 launch（时间、fresh / restart / resume、从第几步续跑、总步数、启动时账本概况），verl 非正常结束一行 interrupted
    （原因、退出码、完成到第几步），从头重训前一行 restart_from_scratch，训完一行 final_seal。launch_summary 汇总成报告要的数。"""
    from rl.autodl import run_state
    # 先导形状：第 2（=最后）步的保存写到一半时崩溃——两步都训完了，但没有写完的检查点 → 从头重训
    run, fake, starts, events = crash_then_rerun(tmp_path / 'pilot', monkeypatch, PILOT_SHAPE, ('mid_write', 2), keep=2)
    kinds = [e['event'] for e in events]
    assert kinds == ['launch', 'interrupted', 'restart_from_scratch', 'launch', 'final_seal']
    first, interrupted, restart, second, seal = events
    assert all(e['time'] for e in events) and first['time'] <= second['time']
    assert (first['state'], first['resume_from'], first['total_steps']) == ('fresh', None, 2)
    assert first['ledger'] == dict(exists=False, complete=False, tail=None, last_train_step=None)
    assert interrupted['returncode'] == 1 and '退出码 1' in interrupted['reason'] and interrupted['ledger']['last_train_step'] == 2
    assert restart['reason'] and set(restart['archived']) >= {'checkpoints'} and all('.stale-' in v for v in restart['archived'].values())
    assert (second['state'], second['resume_from']) == ('restart', None) and second['ledger']['last_train_step'] == 2   # 被中断的那段完成到第 2 步
    assert seal['step'] == 2
    summary = run_state.launch_summary(run)
    assert (summary['starts'], summary['fresh'], summary['restart_from_scratch'], summary['resume'], summary['interruptions']) == (2, 1, 1, 0, 1)
    assert summary['final_seal_step'] == 2
    assert [(s['state'], s['ended'], s['completed_step'], s['returncode']) for s in summary['sessions']] == [
        ('fresh', 'interrupted', 2, 1), ('restart', 'final_seal', 2, None)]

    # 主实验形状：第 5 步训练中崩溃 → 从第 4 步的检查点续跑
    run, fake, starts, events = crash_then_rerun(tmp_path / 'main', monkeypatch, MAIN_SHAPE, ('train', 5), keep=1)
    assert [e['event'] for e in events] == ['launch', 'interrupted', 'launch', 'final_seal']
    assert (events[2]['state'], events[2]['resume_from'], events[2]['ledger']['last_train_step']) == ('resume', 4, 4)
    summary = run_state.launch_summary(run)
    assert (summary['starts'], summary['fresh'], summary['restart_from_scratch'], summary['resume'], summary['interruptions']) == (2, 1, 0, 1, 1)
    assert [(s['state'], s['resume_from'], s['ended'], s['completed_step']) for s in summary['sessions']] == [
        ('fresh', None, 'interrupted', 4), ('resume', 4, 'final_seal', 6)]
    assert summary['sessions'][0]['reason'] and summary['sessions'][1]['reason'] is None

    # v5：launches.jsonl 与 v6.1 相同——不多字段、不记 interrupted 行（汇总函数照样能用，只是步数为 None）
    run, fake, starts, events = crash_then_rerun(tmp_path / 'v5', monkeypatch, MAIN_SHAPE, ('train', 5), keep=1, taskset='v5')
    assert [e['event'] for e in events] == ['launch', 'launch', 'final_seal']
    assert all(set(e) == {'time', 'event', 'state', 'resume_from', 'keep', 'ray_address', 'ray_tmpdir', 'guard'} for e in events[:2])
    summary = run_state.launch_summary(run)
    assert [(s['state'], s['ended'], s['completed_step']) for s in summary['sessions']] == [('fresh', 'interrupted', None), ('resume', 'final_seal', 6)]
    monkeypatch.setenv('R2_TASKSET', 'v6')

    # 没有中断的运行
    clean = tmp_path / 'clean'
    clean.mkdir()
    monkeypatch.setattr(R, '_SESSIONS', set())
    run_condition_like(clean, FakeVerl(clean, keep=1, **PILOT_SHAPE), monkeypatch, 1)
    summary = run_state.launch_summary(clean)
    assert (summary['starts'], summary['fresh'], summary['interruptions'], summary['final_seal_step']) == (1, 1, 0, 2)
    assert summary['sessions'][0]['ended'] == 'final_seal'
    assert run_state.launch_summary(tmp_path / 'nothing') == dict(starts=0, fresh=0, restart_from_scratch=0, resume=0, interruptions=0,
                                                                    sessions=[], final_seal_step=None)


def test_interrupted_session_ledger_stays_in_place_after_restart(tmp_path, monkeypatch):
    """从头重训之后，被中断那一段会话的奖励账本仍在运行目录的 rewards.jsonl 里（原地追加，不移走、不覆盖），两段之间有会话边界；
    rollouts / validation / metrics / adapters 则改名为 *.stale-<UTC> 留在运行目录里。"""
    run, fake, starts, events = crash_then_rerun(tmp_path, monkeypatch, PILOT_SHAPE, ('mid_write', 2), keep=1)
    rows, complete = read_ledger(run / 'rewards.jsonl')
    kinds = [r.get('kind', 'record') for r in rows]
    boundary = [i for i, k in enumerate(kinds) if k in ('abort', 'resume')]
    assert complete and len(boundary) == 1                                            # 恰有一条会话边界
    before = [r for r in rows[:boundary[0]] if 'kind' not in r]
    after = [r for r in rows[boundary[0]:] if 'kind' not in r]
    train_steps = lambda records: [r['step'] for r in records if not r['validation']]
    assert train_steps(before) == [1, 2] and train_steps(after) == [1, 2]            # 被中断的那段（两步都训完了）与重训的那段都在
    assert kinds[-1] == 'final_seal'
    names = sorted(p.name for p in run.iterdir())
    assert 'rewards.jsonl' in names and 'launches.jsonl' in names and not any(n.startswith('rewards.jsonl.') for n in names)
    archived = [e for e in events if e['event'] == 'restart_from_scratch'][0]['archived']
    assert all((run / name).is_dir() for name in archived.values())                   # 留档目录就在运行目录里
    assert set(archived) == {'checkpoints'} or set(archived) >= {'checkpoints'}


def test_record_interruption_never_masks_the_original_failure(tmp_path, monkeypatch):
    from rl.autodl import run_state
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'rewards.jsonl').write_text('{"broken json')                               # 账本末行写到一半
    row = launch.record_interruption(run, RuntimeError('数据盘剩余 <8GB；已停止'))
    assert row['event'] == 'interrupted' and row['returncode'] is None and '数据盘' in row['reason'] and 'error' in row['ledger']
    row = launch.record_interruption(run, KeyboardInterrupt())
    assert 'Ctrl-C' in row['reason']
    assert [e['event'] for e in run_state.read_events(run)] == ['interrupted', 'interrupted']
    monkeypatch.setattr(run_state, 'log_event', lambda *a, **k: (_ for _ in ()).throw(OSError('磁盘满')))
    assert launch.record_interruption(run, RuntimeError('x')) is None                 # 记录失败不抛出


def test_run_state_command_line_prints_the_summary(tmp_path, monkeypatch, capsys):
    from rl.autodl import run_state
    run, fake, starts, events = crash_then_rerun(tmp_path, monkeypatch, MAIN_SHAPE, ('before_tracker', 4), keep=1)
    capsys.readouterr()
    assert run_state.main([str(run)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == run_state.launch_summary(run) and printed['restart_from_scratch'] == 1
    assert printed['sessions'][0]['completed_step'] == 4                              # 第 4 步训完、保存没写完 → 从头重训
    assert run_state.main([]) == 2
    old = tmp_path / 'old'                                                            # 旧版本的 launches.jsonl（没有 ledger 字段）：步数为 None，不报错
    old.mkdir()
    (old / 'launches.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in (
        dict(time='t1', event='launch', state='fresh', resume_from=None), dict(time='t2', event='launch', state='resume', resume_from=50),
        dict(time='t3', event='final_seal', step=150))))
    summary = run_state.launch_summary(old)
    assert [(s['ended'], s['completed_step']) for s in summary['sessions']] == [('interrupted', None), ('final_seal', 150)]


def test_final_seal_event_is_repaired_when_the_ledger_was_sealed_but_the_event_was_not_logged(tmp_path, monkeypatch):
    """launch 先封印账本、再往 launches.jsonl 记 final_seal；两步之间崩溃时，下一次启动（done / export，不再训练）补记这一行
    （repaired=true），启动记录仍以 final_seal 收尾。已有该行、或账本没有终结时不补。只在 v6。"""
    from rl.autodl import pipeline as P, run_state
    monkeypatch.setattr(launch, 'watch_disks', lambda disk: None)
    monkeypatch.setattr(R, '_SESSIONS', set())
    monkeypatch.setenv('R2_KEEP_CKPTS', '1')
    monkeypatch.setenv('R2_TASKSET', 'v6')
    exp = tmp_path / 'exp'
    run = exp / 'pilot-42'
    run.mkdir(parents=True)
    fake = FakeVerl(run, keep=1, **PILOT_SHAPE)
    real = run_state.log_event
    once = dict(done=False)

    def log_event(run_dir, record):                                                   # 账本封印之后、记 final_seal 之前崩溃
        if record.get('event') == 'final_seal' and not once['done']:
            once['done'] = True
            raise OSError('记 final_seal 之前崩溃（模拟）')
        return real(run_dir, record)
    monkeypatch.setattr(run_state, 'log_event', log_event)
    with pytest.raises(OSError):
        run_condition_like(run, fake, monkeypatch, 1)
    assert [e['event'] for e in run_state.read_events(run)] == ['launch']             # 账本已终结，启动记录没有收尾
    assert run_state.ledger_info(run / 'rewards.jsonl')['complete'] is True
    assert run_condition_like(run, fake, monkeypatch, 1) == 0                         # 原样重跑：export，不启动 verl
    events = run_state.read_events(run)
    assert [e['event'] for e in events] == ['launch', 'final_seal'] and events[-1]['step'] == 2 and events[-1]['repaired'] is True
    assert run_state.launch_summary(run)['final_seal_step'] == 2 and run_state.launch_summary(run)['sessions'][0]['ended'] == 'final_seal'
    assert run_condition_like(run, fake, monkeypatch, 1) == 0                         # 再跑：done，不重复补
    assert [e['event'] for e in run_state.read_events(run)] == ['launch', 'final_seal']
    assert run_state.ensure_final_seal_event(run) is None

    # pipeline.train 的 done 捷径同样补记
    (run / 'launches.jsonl').write_text(json.dumps(events[0]) + '\n')
    (run / 'run_config.json').write_text(json.dumps(dict(condition='C-hi', seed='42', overrides=['trainer.total_training_steps=2'])))
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(exp))
    monkeypatch.setenv('SEED', '42')
    assert P.train('pilot-42', 'C-hi', 2) == run / 'final_adapter'
    assert [e['event'] for e in run_state.read_events(run)] == ['launch', 'final_seal']

    # 账本没有终结：不补；v5：不补
    other = tmp_path / 'other'
    other.mkdir()
    assert run_state.ensure_final_seal_event(other) is None and run_state.read_events(other) == []
    (run / 'launches.jsonl').write_text(json.dumps(events[0]) + '\n')
    monkeypatch.setenv('R2_TASKSET', 'v5')
    assert run_condition_like(run, fake, monkeypatch, 1) == 0
    assert [e['event'] for e in run_state.read_events(run)] == ['launch']             # v5 的 launches.jsonl 与 v6.1 相同


# ======================================================================================
# v6.2 的正式训练必须 R2_KEEP_CKPTS=2（决策智能体 2026-12-17 19:00 的裁决：训练中断规则要求"保存之后只许续跑"）
# ======================================================================================

@pytest.mark.parametrize('keep', [None, '1'])
def test_v62_formal_training_requires_keep_two(launch_env, monkeypatch, keep):
    """R2_TASKSET=v6 且不是冒烟：R2_KEEP_CKPTS 不是 2（没设时 launch 的缺省是 1）→ launch 在启动前拒绝，--check 也拒绝。"""
    use_v6(monkeypatch, keep=keep)
    for argv in (['launch'], ['launch', '--check']):
        monkeypatch.setattr(sys, 'argv', argv)
        with pytest.raises(ValueError, match='v6.2 的正式训练要求 R2_KEEP_CKPTS=2') as caught:
            launch.main()
        assert '只能从头重训' in str(caught.value) and '不得改成 1' in str(caught.value)
    assert launch_env.executed == [] and not (launch_env.run / 'run_config.json').exists()


def test_v62_keep_rule_exempts_smoke_and_v5(launch_env, monkeypatch):
    from rl.autodl import disk
    use_v6(monkeypatch, keep='1')
    monkeypatch.setenv('R2_SMOKE', '1')                                               # 冒烟不受此限
    launch.main()
    assert launch_env.executed == [launch_env.run]
    assert json.loads((launch_env.run / 'run_config.json').read_text())['checkpoint_keep'] == 1
    assert launch.check_keep_v62(2, smoke=False) and launch.check_keep_v62(1, smoke=True) and launch.check_keep_v62(2, smoke=True)
    with pytest.raises(ValueError):
        launch.check_keep_v62(1, smoke=False)


def test_v62_keep_two_goes_through_the_disk_budget(launch_env, monkeypatch):
    """KEEP=2 时 launch 按两份检查点并存的预算做磁盘预检（不足即拒绝，不静默降级）。"""
    from rl.autodl import disk
    use_v6(monkeypatch)
    seen = []
    monkeypatch.setattr(disk, 'check', lambda stage, *a, **k: seen.append((stage, k.get('keep'))))
    launch.main()
    assert seen == [('train', 2)] and launch_env.executed == [launch_env.run]
    assert json.loads((launch_env.run / 'run_config.json').read_text())['checkpoint_keep'] == 2

    def refuse(stage, *a, **k):
        raise RuntimeError('磁盘预检失败（D6）')
    monkeypatch.setattr(disk, 'check', refuse)
    launch_env.executed.clear()
    with pytest.raises(RuntimeError, match='磁盘预检失败'):
        launch.main()
    assert launch_env.executed == []


def test_v5_launch_is_unaffected_by_the_keep_rule(launch_env, monkeypatch):
    monkeypatch.delenv('R2_TASKSET', raising=False)
    monkeypatch.setenv('R2_KEEP_CKPTS', '1')
    launch.main()
    assert launch_env.executed == [launch_env.run]


def test_pipeline_train_checks_keep_and_disk_budget_before_starting(tmp_path, monkeypatch):
    """pipeline.train：v6 正式训练，环境里显式给了 R2_KEEP_CKPTS=1 → 起训练之前就拒绝；没给（run_condition.sh 会补成 2）或给 2 →
    磁盘预检按 keep=2 的预算；冒烟与 v5 照旧（keep 取环境）。"""
    from rl.autodl import disk, pipeline as P
    exp = tmp_path / 'exp'
    exp.mkdir()
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(exp))
    seen, runs = [], []
    monkeypatch.setattr(disk, 'check', lambda stage, *a, **k: seen.append((stage, k.get('keep'))))
    monkeypatch.setattr(P, 'run', lambda args, log=None, env=None, stop_when=None: runs.append(env['R2_RUN_DIR']) or 'stopped')
    monkeypatch.setattr(P, 'cleanup_ray', lambda run_dir: None)
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setenv('R2_KEEP_CKPTS', '1')
    with pytest.raises(ValueError, match='v6.2 的正式训练要求 R2_KEEP_CKPTS=2'):
        P.train('C-hi-42', 'C-hi', 150)
    assert seen == [] and runs == [] and not (exp / 'C-hi-42').exists()
    for value in (None, '2'):
        monkeypatch.delenv('R2_KEEP_CKPTS', raising=False)
        if value:
            monkeypatch.setenv('R2_KEEP_CKPTS', value)
        seen.clear()
        assert P.train('C-hi-42', 'C-hi', 150) is None                                # 替身 run 返回 stopped
        assert seen == [('train', 2)]
    monkeypatch.setenv('R2_KEEP_CKPTS', '1')                                          # 冒烟：不受此限，keep 取环境
    seen.clear()
    P.train('smoke', 'C-hi', 4, smoke=True)
    assert seen == [('smoke', None)]
    monkeypatch.setenv('R2_TASKSET', 'v5')                                            # v5：与 v6.1 相同
    seen.clear()
    P.train('C-lo-42', 'C-lo', 150)
    assert seen == [('train', None)] and len(runs) == 4


def test_disk_budget_for_two_checkpoints(monkeypatch):
    from rl.autodl import disk
    assert disk.run_peak_gb(2) == pytest.approx(42.4) and disk.run_peak_gb(1) == pytest.approx(24.2)
    assert disk.train_need_gb(2) == pytest.approx(50.4) == pytest.approx(disk.run_peak_gb(2) + disk.DATA_MARGIN)
    assert disk.peak_estimates(2)['train'] == pytest.approx(57.8)
    usage = lambda free: (lambda path: types.SimpleNamespace(free=free * disk.GB, total=400 * disk.GB, used=0))
    assert disk.check('train', usage=usage(63), data_disk='/d', system_disk='/', keep=2)['data_need_gb'] == pytest.approx(50.4)
    monkeypatch.setenv('R2_TASKSET', 'v6')
    with pytest.raises(RuntimeError, match='不得改成 1'):                             # v6.2：不再建议改用 1
        disk.check('train', usage=usage(48), data_disk='/d', system_disk='/', keep=2)
    monkeypatch.setenv('R2_TASKSET', 'v5')
    with pytest.raises(RuntimeError, match='改用 R2_KEEP_CKPTS=1 或扩容数据盘'):       # v5 的提示不变
        disk.check('train', usage=usage(48), data_disk='/d', system_disk='/', keep=2)
    assert '固定 2 份' in disk.table_markdown()

