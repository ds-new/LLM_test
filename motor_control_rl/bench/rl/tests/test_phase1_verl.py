"""第一阶段 verl 0.6.1 + vLLM 0.11.0 集成（D1/D3/D4/D5/D13/D15、硬件参数化）。

本容器没有 torch/verl：verl 相关部分用桩模块；需要真实 verl 的测试用 importorskip，在 AutoDL 上运行。
"""
import copy
import importlib.util
import json
import sys
import types
import numpy as np
import pytest
from rl.autodl import launch, config_check, hardware

ENV = dict(R2_DATA_DIR='/data', R2_RUN_DIR='/run/C-hi-42')
HW4 = dict(gpus=4, low_memory=False)


def table(env=None, hw=None):
    return launch.values({**ENV, **(env or {})}, hw or HW4)


# ---------------- launch：D1/D4/D5/D13/D15 ----------------

def test_d1_vllm_lora_rollout():
    t = table()
    assert t['actor_rollout_ref.rollout.name'] == 'vllm'
    assert t['actor_rollout_ref.rollout.mode'] == 'sync'
    assert t['actor_rollout_ref.rollout.load_format'] == 'safetensors'
    assert t['actor_rollout_ref.rollout.layered_summon'] is True
    assert t['actor_rollout_ref.rollout.tensor_model_parallel_size'] == 1
    assert t['trainer.n_gpus_per_node'] == 4
    assert (t['actor_rollout_ref.model.lora_rank'], t['actor_rollout_ref.model.lora_alpha'],
            t['actor_rollout_ref.model.target_modules']) == (64, 128, 'all-linear')
    assert 'sglang' not in json.dumps(t)


def test_d4_d5_lengths_efficiency_no_kl():
    t = table()
    assert (t['data.max_prompt_length'], t['data.max_response_length']) == (3584, 1024)
    assert t['actor_rollout_ref.model.use_remove_padding'] is True
    assert t['actor_rollout_ref.actor.use_dynamic_bsz'] is True
    assert t['actor_rollout_ref.actor.ppo_max_token_len_per_gpu'] == 16384
    assert t['actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu'] == 24576
    assert t['actor_rollout_ref.actor.use_kl_loss'] is False and t['algorithm.use_kl_in_reward'] is False
    assert not any('kl_loss_coef' in k or 'kl_loss_type' in k for k in t)
    assert (t['trainer.save_freq'], t['trainer.test_freq']) == (50, 25)
    assert t['reward_model.launch_reward_fn_async'] is False


@pytest.mark.parametrize('condition', ['C-hi', 'C-lo', 'C-mf-rand', 'C-mf-topk'])
def test_kl_and_lengths_same_for_all_conditions(condition):
    base = table()
    other = table(dict(R2_CONDITION=condition))
    differ = {k for k in base if base[k] != other[k]}
    assert differ <= {'trainer.experiment_name'}


@pytest.mark.parametrize('gpus', [1, 2, 4, 8])
def test_research_design_independent_of_gpus(gpus):
    t = table(hw=dict(gpus=gpus, low_memory=gpus == 1))
    assert (t['data.train_batch_size'], t['actor_rollout_ref.rollout.n'], t['actor_rollout_ref.actor.ppo_mini_batch_size']) == (32, 8, 32)
    assert t['actor_rollout_ref.actor.optim.lr'] == 1e-5 and t['trainer.total_training_steps'] == 150
    assert t['trainer.n_gpus_per_node'] == gpus


def test_rollout_tp_must_divide_gpus():
    with pytest.raises(ValueError, match='ROLLOUT_TP'):
        table(dict(ROLLOUT_TP='3'))
    assert table(dict(ROLLOUT_TP='2'))['actor_rollout_ref.rollout.tensor_model_parallel_size'] == 2


def test_token_budget_must_fit_one_sequence():
    with pytest.raises(ValueError, match='token 上限'):
        table(dict(PPO_MAX_TOKEN_LEN='4000'))


def test_d13_seed_flows_to_data_seed():
    t = table(dict(SEED='43'))
    assert t['data.seed'] == 43 and t['data.shuffle'] is True
    assert t['trainer.experiment_name'] == 'C-hi-43'
    assert 'data.seed=43' in launch.overrides({**ENV, 'SEED': '43'}, HW4)


def test_d15_hydra_run_dir():
    assert launch.hydra_overrides(ENV) == ['hydra.run.dir=/run/C-hi-42/hydra']


def test_d4_manifest_token_max(tmp_path):
    manifest = dict(splits=dict(train=dict(token_max=3276), dev=dict(token_max=3250)))
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    assert launch.check_data_manifest(tmp_path, 3584)
    manifest['splits']['train']['token_max'] = 3600
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='token_max=3600'):
        launch.check_data_manifest(tmp_path, 3584)


def test_gen_data_limit_shared_with_launch(monkeypatch):
    from rl.autodl.gen_data import max_prompt_length
    monkeypatch.delenv('MAX_PROMPT_LENGTH', raising=False)
    assert max_prompt_length() == table()['data.max_prompt_length'] == 3584
    monkeypatch.setenv('MAX_PROMPT_LENGTH', '4096')
    assert max_prompt_length() == 4096


# ---------------- config_check：--cfg job --resolve 后的检查 ----------------

def resolved_from(t):
    """把 launch 覆盖值放进嵌套 dict，并补上 verl 用插值继承的键（_generated_ppo_trainer.yaml:106,112-113,189-190）。"""
    cfg = {}
    for key, value in t.items():
        node = cfg
        *parents, leaf = key.split('.')
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    actor = cfg['actor_rollout_ref']['actor']
    actor['use_remove_padding'] = cfg['actor_rollout_ref']['model']['use_remove_padding']
    cfg['actor_rollout_ref']['rollout']['log_prob_use_dynamic_bsz'] = actor['use_dynamic_bsz']
    return cfg


def test_check_resolved_accepts_launch_values():
    t = table()
    assert config_check.check_resolved(resolved_from(t), t)


@pytest.mark.parametrize('key,value,match', [
    ('actor_rollout_ref.rollout.name', 'sglang', 'rollout.name'),
    ('actor_rollout_ref.actor.use_remove_padding', False, 'use_remove_padding'),
    ('actor_rollout_ref.rollout.log_prob_use_dynamic_bsz', False, '动态批'),
    ('data.seed', None, 'data.seed'),
    ('actor_rollout_ref.actor.use_kl_loss', True, 'KL'),
])
def test_check_resolved_rejects(key, value, match):
    t = table()
    cfg = resolved_from(t)
    node = cfg
    *parents, leaf = key.split('.')
    for p in parents:
        node = node[p]
    node[leaf] = value
    with pytest.raises(ValueError, match=match):
        config_check.check_resolved(cfg, t)


def test_check_resolved_reports_missing_key():
    t = table()
    cfg = resolved_from(t)
    del cfg['data']['seed']
    with pytest.raises(ValueError, match='缺键 data.seed'):
        config_check.check_resolved(cfg, t)


def test_v5_key_existence_not_value():
    cfg = {'actor_rollout_ref': {'rollout': {'name': '???'}}}
    assert config_check.has_key(cfg, 'actor_rollout_ref.rollout.name')
    assert not config_check.has_key(cfg, 'actor_rollout_ref.rollout.seed')
    assert not config_check.has_key(cfg, 'data.seed')


def test_instantiate_is_noop_without_verl():
    if importlib.util.find_spec('verl') is not None:
        pytest.skip('安装了 verl：见 test_real_verl_*')
    assert config_check.instantiate({}) is None


# ---------------- verl_adapter：D3 global_steps 补丁 ----------------

class FakeProto:
    """模拟 verl 0.6.1 DataProto 的 meta 语义：pop 新建空 meta（protocol.py:755-759），
    repeat 共享 meta（:1016-1020），union 同键断言相等（py_functional.py:157-160）。"""
    def __init__(self, rows, meta=None):
        self.rows, self.meta_info = rows, ({} if meta is None else meta)

    def pop(self):
        return FakeProto(list(self.rows))

    def repeat(self, n):
        return FakeProto([r for r in self.rows for _ in range(n)], self.meta_info)

    def union(self, other):
        for k, v in other.meta_info.items():
            if k in self.meta_info:
                assert self.meta_info[k] == v
            self.meta_info[k] = v
        return self


class FakeTrainer:
    def __init__(self, step):
        self.global_steps = step

    def _get_gen_batch(self, batch):  # 与 ray_trainer.py:512-527 同语义：返回新批，原批保留 meta
        return batch.pop()


@pytest.fixture
def adapter(monkeypatch):
    manager = types.ModuleType('verl.workers.reward_manager')
    manager.register = lambda name: lambda cls: cls
    batch = types.ModuleType('verl.workers.reward_manager.batch')

    class Base:
        calls = 0

        def verify(self, data):
            return data.non_tensor_batch['extra_info']

        def __call__(self, data, return_dict=False):
            Base.calls += 1
            return self.verify(data)
    batch.BatchRewardManager = Base
    monkeypatch.setitem(sys.modules, 'verl.workers.reward_manager', manager)
    monkeypatch.setitem(sys.modules, 'verl.workers.reward_manager.batch', batch)
    spec = importlib.util.spec_from_file_location('phase1_adapter', config_check.ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.Base = Base
    yield module
    from rl.autodl.reward import reward_fn
    reward_fn._POISON = None   # R8：置毒状态是 reward_fn 进程级共享状态，用例之间复位


def test_patch_carries_true_step_to_reward_batch(adapter):
    class T(FakeTrainer):
        pass
    assert adapter.install_global_steps_patch(T) is True
    assert adapter.install_global_steps_patch(T) is False  # 幂等
    trainer = T(7)
    batch = FakeProto(['a', 'b'])
    gen = trainer._get_gen_batch(batch)
    gen.meta_info['global_steps'] = trainer.global_steps   # ray_trainer.py:1030
    output = gen.repeat(8)
    output.meta_info = {'timing': {}}; output.meta_info.pop('timing')  # rollout 输出只有 timing（被弹出）
    rewarded = batch.repeat(8).union(output)
    assert rewarded.meta_info == {'global_steps': 7}
    assert T._get_gen_batch.__wrapped__ is FakeTrainer._get_gen_batch


def test_unpatched_verl_loses_step(adapter):
    trainer = FakeTrainer(7)
    batch = FakeProto(['a'])
    trainer._get_gen_batch(batch).meta_info['global_steps'] = 7
    assert 'global_steps' not in batch.repeat(8).meta_info   # 审查 V2 的原始缺陷


@pytest.mark.parametrize('step', [True, -1, 1.5, None])
def test_patch_rejects_bad_step(adapter, step):
    class T(FakeTrainer):
        pass
    adapter.install_global_steps_patch(T)
    with pytest.raises(ValueError, match='global_steps'):
        T(step)._get_gen_batch(FakeProto(['a']))


def test_patch_refuses_conflicting_step(adapter):
    class T(FakeTrainer):
        pass
    adapter.install_global_steps_patch(T)
    with pytest.raises(ValueError, match='不同的 global_steps'):
        T(3)._get_gen_batch(FakeProto(['a'], {'global_steps': 2}))


def test_patch_requires_interface(adapter):
    with pytest.raises(RuntimeError, match='_get_gen_batch'):
        adapter.install_global_steps_patch(type('NoGen', (), {}))


def reward_data(meta, split='train', n=2, last_tokens=(2, 2)):
    return types.SimpleNamespace(
        non_tensor_batch=dict(extra_info=[dict(split=split) for _ in range(n)], uid=['g']*n),
        meta_info=meta, batch=dict(prompts=np.zeros((n, 1)), attention_mask=np.ones((n, 2)),
                                   responses=np.array([[t] for t in last_tokens])))


def manager(adapter, eos=frozenset({2})):
    obj = adapter.R2BatchRewardManager()
    obj.tokenizer = types.SimpleNamespace(eos_token_id=2)
    obj.r2_eos_ids = eos
    return obj


def test_verify_requires_step_for_train_and_validation(adapter, monkeypatch):
    monkeypatch.setenv('R2_N', '2')
    with pytest.raises(ValueError, match='global_steps'):
        manager(adapter).verify(reward_data({}))
    with pytest.raises(ValueError, match='global_steps'):
        manager(adapter).verify(reward_data({'validate': True}, split='dev', n=1, last_tokens=(2,)))
    with pytest.raises(ValueError, match='非法'):
        manager(adapter).verify(reward_data({'global_steps': 0}))  # 训练步从 1 开始（ray_trainer.py:997）
    rows = manager(adapter).verify(reward_data({'global_steps': 5}))
    assert [r['step'] for r in rows] == [5, 5]
    rows = manager(adapter).verify(reward_data({'global_steps': 0, 'validate': True}, split='dev', n=1, last_tokens=(2,)))
    assert rows[0]['step'] == 0 and rows[0]['validation'] is True


def test_verify_validation_flag_must_match_split(adapter, monkeypatch):
    monkeypatch.setenv('R2_N', '2')
    with pytest.raises(ValueError, match='验证标志'):
        manager(adapter).verify(reward_data({'global_steps': 5, 'validate': True}))


def test_eos_set_includes_generation_config_ids(adapter, monkeypatch):
    monkeypatch.setenv('R2_N', '2')
    data = reward_data({'global_steps': 5}, last_tokens=(151645, 151643))
    rows = manager(adapter, eos=frozenset({151645, 151643})).verify(data)
    assert [r['finish_reason'] for r in rows] == ['stop', 'stop']
    data = reward_data({'global_steps': 5}, last_tokens=(151645, 151643))
    rows = manager(adapter, eos=frozenset({151645})).verify(data)
    assert [r['finish_reason'] for r in rows] == ['stop', 'length']


def test_eos_single_implementation_no_silent_fallback(adapter, monkeypatch, tmp_path):
    """R8：EOS 集合唯一实现 = reward_fn.generation_eos_ids（generation_config 全部 eos ∪ tokenizer.eos）；
    找不到模型目录/generation_config 时报错，不再静默只用 tokenizer 的 EOS（原测试 test_eos_without_model_path_uses_tokenizer）。"""
    monkeypatch.delenv('MODEL_PATH', raising=False)
    obj = adapter.R2BatchRewardManager()
    obj.tokenizer = types.SimpleNamespace(eos_token_id=151645)
    with pytest.raises(ValueError, match='MODEL_PATH'):
        obj._eos()
    obj.tokenizer = types.SimpleNamespace(eos_token_id=151645, name_or_path=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        obj._eos()
    (tmp_path/'generation_config.json').write_text('{"eos_token_id": [151645, 151643]}')
    assert obj._eos() == {151645, 151643}
    assert not hasattr(adapter, 'eos_token_ids')   # 适配层不再有重复的 EOS 实现


def test_extra_info_keys_backward_compatible(adapter, monkeypatch):
    monkeypatch.setenv('R2_N', '2')
    rows = manager(adapter).verify(reward_data({'global_steps': 5}))
    assert set(rows[0]) == {'split', 'group_id', 'sample_index', 'step', 'validation', 'finish_reason'}


def test_manager_poisons_after_first_failure(adapter, monkeypatch):
    monkeypatch.setenv('R2_N', '2')
    obj = manager(adapter)
    adapter.Base.calls = 0
    with pytest.raises(ValueError):
        obj(reward_data({}))
    calls = adapter.Base.calls
    with pytest.raises(RuntimeError, match='拒绝再次判分'):   # R8：与 reward_fn 共用置毒状态与报错
        obj(reward_data({'global_steps': 5}))   # verl reward.py:184-186 的重调
    assert adapter.Base.calls == calls


# ---------------- 硬件参数化 ----------------

CPUS = dict(logical=112, physical=56, quota=None)


def test_hardware_defaults_target_machine():
    p = hardware.plan(env={}, memories=[81920]*4, cpus=CPUS)
    assert (p['gpus'], p['reward_workers'], p['low_memory']) == (4, 56-2*4-4, False)
    d = hardware.defaults()['hardware']
    assert (d['gpus'], d['physical_cores'], d['logical_cpus']) == (4, 56, 112)


def test_hardware_env_overrides_and_limits():
    p = hardware.plan(env=dict(GPUS='2', R2_REWARD_WORKERS='10'), memories=[81920]*4, cpus=CPUS)
    assert (p['gpus'], p['reward_workers']) == (2, 10)
    with pytest.raises(ValueError, match='超出'):
        hardware.plan(env=dict(GPUS='8'), memories=[81920]*4, cpus=CPUS)
    with pytest.raises(ValueError, match='整除'):
        hardware.plan(env=dict(GPUS='3'), memories=[81920]*4, cpus=CPUS)
    assert hardware.plan(env={}, memories=[40960], cpus=CPUS)['low_memory']
    assert hardware.plan(env={}, memories=[81920]*4, cpus=dict(CPUS, quota=16.0))['reward_workers'] == 4


def test_cuda_visible_devices(monkeypatch):
    monkeypatch.setattr(hardware.subprocess, 'check_output', lambda *a, **k: '81920\n40960\n81920\n81920\n')
    assert hardware.gpu_memories({'CUDA_VISIBLE_DEVICES': '1,3'}) == [40960, 81920]
    assert hardware.gpu_memories({}) == [81920, 40960, 81920, 81920]


def test_cpu_counts_physical_and_quota(tmp_path, monkeypatch):
    proc = tmp_path/'proc'; proc.mkdir()
    blocks = [f'processor\t: {i}\nphysical id\t: {i % 2}\ncore id\t: {i // 4}\n' for i in range(8)]
    (proc/'cpuinfo').write_text('\n'.join(blocks))
    cg = tmp_path/'cg'; cg.mkdir(); (cg/'cpu.max').write_text('300000 100000\n')
    monkeypatch.setattr(hardware.os, 'sched_getaffinity', lambda pid: set(range(8)), raising=False)
    c = hardware.cpu_counts(proc, cg)
    assert c == dict(logical=8, physical=4, quota=3.0)
    assert hardware.usable_cores(c) == 3


def test_exports_do_not_override_existing(monkeypatch, capsys):
    monkeypatch.setattr(hardware, 'plan', lambda: dict(gpus=4, reward_workers=44, gen_workers=54, eval_workers=44))
    hardware.main(['--exports'])
    out = capsys.readouterr().out
    assert 'export GPUS="${GPUS:-4}"' in out and 'export R2_REWARD_WORKERS="${R2_REWARD_WORKERS:-44}"' in out


# ---------------- serve / 追加种子 / numpy 兼容 ----------------

def test_serve_vllm_arguments():
    from rl.autodl.serve import arguments, MODULE
    env = dict(R2_EVAL_MODEL_PATH='/m', OPENAI_MODEL='r2', R2_SERVE_HOST='127.0.0.1', R2_SERVE_PORT='8000', OPENAI_API_KEY='k')
    a = arguments(env)
    assert MODULE == 'vllm.entrypoints.openai.api_server'
    assert a['--served-model-name'] == 'r2' and a['--max-model-len'] == str(3584+1024)
    assert a['--tensor-parallel-size'] == '1' and '--generation-config' not in a


def test_extra_seeds_only_hi_lo(tmp_path):
    from rl.autodl import extra_seeds
    jobs = list(extra_seeds.jobs(['C-hi', 'C-lo'], [43, 44], tmp_path, 150))
    assert [(j['R2_CONDITION'], j['SEED']) for j in jobs] == [('C-hi', '43'), ('C-hi', '44'), ('C-lo', '43'), ('C-lo', '44')]
    assert jobs[0]['R2_RUN_DIR'] == str(tmp_path/'C-hi-43')
    # v6.3 training.seeds_v6_3：C-mf 两臂也追加种子；不在四臂之内的条件仍拒绝
    assert [j['R2_CONDITION'] for j in extra_seeds.jobs(['C-mf-topk'], [43], tmp_path, 150)] == ['C-mf-topk']
    with pytest.raises(ValueError, match='C-hi'):
        list(extra_seeds.jobs(['C-bogus'], [43], tmp_path, 150))
    for bad in ('43,43', '-1', 'x', ''):
        with pytest.raises(ValueError):
            extra_seeds.parse_seeds(bad)


def test_numpy_compat_alias(monkeypatch):
    from rl.autodl import cpu_check
    sentinel = object()
    monkeypatch.delattr(cpu_check.np, 'trapezoid', raising=False)
    monkeypatch.setattr(cpu_check.np, 'trapz', sentinel, raising=False)
    assert cpu_check.numpy_compat() is True and cpu_check.np.trapezoid is sentinel
    assert cpu_check.numpy_compat() is False


# ---------------- 真实 verl（AutoDL 上运行；本容器跳过） ----------------

def test_real_verl_resolve_and_instantiate(tmp_path, monkeypatch):
    pytest.importorskip('torch'); pytest.importorskip('verl')
    pytest.importorskip('yaml')
    import os
    model = os.environ.get('MODEL_PATH')
    env = {**ENV, 'R2_RUN_DIR': str(tmp_path)}
    if model:
        env['MODEL_PATH'] = model
    t = launch.values(env, HW4)
    command = [sys.executable, '-m', 'verl.trainer.main_ppo', *launch.overrides(env, HW4), *launch.hydra_overrides(env)]
    cfg = launch.resolved_config(command)
    assert config_check.check_resolved(cfg, t)
    assert config_check.instantiate(copy.deepcopy(cfg), model=bool(model) and os.path.isdir(model))


def test_real_verl_step_patch_behavior():
    pytest.importorskip('torch'); pytest.importorskip('verl')
    assert config_check.probe_step_patch()['global_steps'] == 7


def load_adapter_with(monkeypatch, version, file='/fake/verl/workers/reward_manager/__init__.py'):
    """模拟"真实 verl 已加载"：reward_manager 模块带 __file__，verl.__version__ 可控。"""
    manager = types.ModuleType('verl.workers.reward_manager'); manager.__file__ = file
    manager.register = lambda name: lambda cls: cls
    batch = types.ModuleType('verl.workers.reward_manager.batch')
    batch.BatchRewardManager = type('Base', (), {})
    verl = types.ModuleType('verl'); verl.__version__ = version
    trainer_mod = types.ModuleType('verl.trainer.ppo.ray_trainer')
    trainer_mod.RayPPOTrainer = type('RayPPOTrainer', (FakeTrainer,), {'_save_checkpoint': lambda self: None})
    ppo = types.ModuleType('verl.trainer.ppo'); ppo.ray_trainer = trainer_mod
    tracking = types.ModuleType('verl.utils.tracking')                        # v6.1（V94）：指标落盘补丁的目标类
    tracking.FileLogger = type('FileLogger', (), {'log': lambda self, data, step: None})
    utils = types.ModuleType('verl.utils'); utils.tracking = tracking
    for name, module in {'verl': verl, 'verl.workers.reward_manager': manager, 'verl.workers.reward_manager.batch': batch,
                         'verl.trainer': types.ModuleType('verl.trainer'), 'verl.trainer.ppo': ppo,
                         'verl.trainer.ppo.ray_trainer': trainer_mod, 'verl.utils': utils, 'verl.utils.tracking': tracking}.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location('phase1_adapter_real', config_check.ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, trainer_mod.RayPPOTrainer


def test_stub_environment_skips_patch(adapter):
    assert adapter.PATCHED_VERL_VERSION is None


def test_real_verl_import_installs_patch(monkeypatch):
    module, trainer = load_adapter_with(monkeypatch, '0.6.1')
    assert module.PATCHED_VERL_VERSION == '0.6.1'
    assert getattr(trainer._get_gen_batch, '_r2_global_steps_patch', False)
    assert getattr(trainer._save_checkpoint, '_r2_checkpoint_rotation_patch', False)   # D6
    assert getattr(sys.modules['verl.utils.tracking'].FileLogger.log, '_r2_file_logger_flush_patch', False)   # V94
    batch = FakeProto(['a'])
    trainer(4)._get_gen_batch(batch)
    assert batch.meta_info['global_steps'] == 4


def test_real_verl_wrong_version_refused(monkeypatch):
    with pytest.raises(RuntimeError, match='0.6.0'):
        load_adapter_with(monkeypatch, '0.6.0')
