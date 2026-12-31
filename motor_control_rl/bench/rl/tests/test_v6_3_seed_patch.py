"""v6.3 种子补丁草稿（rl/autodl/seed_patch/sitecustomize.py）：用替身模块测打补丁的逻辑；真实 verl / vLLM 上的验证在 C3 彩排里做。"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / 'autodl' / 'seed_patch' / 'sitecustomize.py'


def _load(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location('_r2_seed_patch_under_test', PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, 'meta_path', [f for f in sys.meta_path if type(f).__name__ != '_Finder'])
    return mod


def test_patch_overrides_vllm_seed_and_seeds_lora_init(monkeypatch):
    mod = _load(monkeypatch, {'R2_SEED_PATCH': '0'})               # 未开启：不装钩子
    assert mod.install() is False
    monkeypatch.setenv('R2_SEED_PATCH', '1'); monkeypatch.setenv('R2_SAMPLING_SEED', '43'); monkeypatch.setenv('R2_LORA_INIT_SEED', '1043')
    seen = {}

    class LLM:
        def __init__(self, model=None, seed=0):
            seen['seed'] = seed
    fake_vllm = types.SimpleNamespace(LLM=LLM)
    assert mod.patch_module('vllm.entrypoints.llm', fake_vllm) is True
    fake_vllm.LLM(model='m', seed=0)
    assert seen['seed'] == 43 and mod.patch_module('vllm.entrypoints.llm', fake_vllm) is False     # 不重复打
    torch = pytest.importorskip('torch')
    fake_peft = types.SimpleNamespace(get_peft_model=lambda model, cfg: torch.rand(3))
    assert mod.patch_module('peft', fake_peft) is True
    a, b = fake_peft.get_peft_model(None, None), fake_peft.get_peft_model(None, None)
    assert torch.equal(a, b)                                       # 同一种子 → 同一初始化
    monkeypatch.setenv('R2_LORA_INIT_SEED', '1044')
    other = types.SimpleNamespace(get_peft_model=lambda model, cfg: torch.rand(3))
    mod.patch_module('peft', other)
    assert not torch.equal(a, other.get_peft_model(None, None))     # 不同种子 → 不同初始化


def test_patch_needs_integer_seeds(monkeypatch):
    mod = _load(monkeypatch, {'R2_SEED_PATCH': '1', 'R2_SAMPLING_SEED': 'x'})
    class LLM:
        def __init__(self, seed=0):
            self.seed = seed
    m = types.SimpleNamespace(LLM=LLM)
    assert mod.patch_module('vllm.entrypoints.llm', m) is False and m.LLM(seed=0).seed == 0


def test_launch_env_and_semantics(monkeypatch):
    from rl.autodl import launch
    from rl.v6 import settings as T
    env = {'R2_TASKSET': 'v6', 'PYTHONPATH': '/x'}
    got = launch.seed_patch_env(env, 43)
    assert got == {'PYTHONPATH': str(launch.SEED_PATCH_DIR) + ':/x', 'R2_SEED_PATCH': '1', 'R2_SAMPLING_SEED': '43', 'R2_LORA_INIT_SEED': '1043'}
    assert launch.seed_patch_env({'R2_TASKSET': 'v5'}, 43) == {} and launch.seed_semantics({'R2_TASKSET': 'v6'}) == T.SEED_SEMANTICS_V63
    child = launch.verl_env(env, '/tmp/run', False, seed=44)
    assert child['R2_LORA_INIT_SEED'] == '1044' and child['RAY_ADDRESS'] == 'local'
    assert 'R2_SEED_PATCH' not in launch.verl_env(env, '/tmp/run', False)        # 没有种子（只做配置检查的调用）时不加
    monkeypatch.setattr(T, 'SEED_PATCH', False)                                  # 退路：只改数据顺序
    assert launch.seed_patch_env(env, 43) == {} and 'vLLM 采样种子固定为 0' in launch.seed_semantics({'R2_TASKSET': 'v6'})


def test_acceptance_checks_seed_patch_evidence(tmp_path, monkeypatch):
    import json
    from rl.v6 import collect as C, settings as T
    run = tmp_path / 'C-lo-43'; run.mkdir()
    config = dict(seed='43', seed_semantics=T.SEED_SEMANTICS_V63)
    with pytest.raises(ValueError, match='缺 C-lo-43/seed_patch.jsonl'):
        C.check_seed_patch(tmp_path, 'C-lo-43', config)
    write = lambda rows: (run / T.SEED_PATCH_EVIDENCE).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    write([dict(kind='vllm', seed=43, pid=1), dict(kind='lora', seed=1043, pid=2), dict(kind='vllm', seed=43, pid=3)])
    assert C.check_seed_patch(tmp_path, 'C-lo-43', config) == dict(records=3, sampling_seed=43, lora_init_seed=1043)
    write([dict(kind='vllm', seed=43, pid=1)])                                   # LoRA 那一处没生效
    with pytest.raises(ValueError, match='生效记录'):
        C.check_seed_patch(tmp_path, 'C-lo-43', config)
    write([dict(kind='vllm', seed=0, pid=1), dict(kind='lora', seed=1043, pid=2)])   # 采样种子不对
    with pytest.raises(ValueError, match='生效记录'):
        C.check_seed_patch(tmp_path, 'C-lo-43', config)
    with pytest.raises(ValueError, match='种子语义'):
        C.check_seed_patch(tmp_path, 'C-lo-43', dict(config, seed_semantics='旧写法'))
    monkeypatch.setattr(T, 'SEED_PATCH', False)
    assert C.check_seed_patch(tmp_path, 'C-lo-43', config) is None


def test_patch_writes_evidence_file(monkeypatch, tmp_path):
    mod = _load(monkeypatch, {'R2_SEED_PATCH': '1', 'R2_SAMPLING_SEED': '45', 'R2_RUN_DIR': str(tmp_path)})
    class LLM:
        def __init__(self, seed=0):
            self.seed = seed
    m = types.SimpleNamespace(LLM=LLM)
    mod.patch_module('vllm.entrypoints.llm', m)
    assert m.LLM(seed=0).seed == 45
    import json
    rows = [json.loads(x) for x in (tmp_path / 'seed_patch.jsonl').read_text().splitlines()]
    assert rows[0]['kind'] == 'vllm' and rows[0]['seed'] == 45
