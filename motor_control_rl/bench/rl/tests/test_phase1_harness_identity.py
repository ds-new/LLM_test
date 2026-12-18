"""第一阶段 D10 / M4：评测身份只绑定 harness、生成器、判分器、env 代码与评测配置。"""
import shutil
from pathlib import Path
import pytest
from rl.harness import eval as eval_module

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def copy_root(tmp_path, monkeypatch):
    root = tmp_path/'bench'
    for pattern in ('FREEZE_R2M1_v5.json', 'tasks/generators/*', 'verifiers/generated/*.py', 'env/fidelity/*.py',
                    'env/pmsm_env/*.py', 'rl/*.py', 'rl/harness/*.py', 'rl/autodl/*.py', 'rl/autodl/reward/*.py',
                    'rl/tools/*.py', 'rl/tests/*.py', 'vendor/pmsm_svpwm_native/configuration.json',
                    'vendor/pmsm_svpwm_native/tools/*', 'vendor/pmsm_m1/tools/*',
                    'vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/*'):
        for p in ROOT.glob(pattern):
            if p.is_file():
                target = root/p.relative_to(ROOT); target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
    monkeypatch.setattr(eval_module, 'ROOT', root)
    return root


@pytest.mark.parametrize('name', ['rl/autodl/launch.py', 'rl/autodl/reward/reward_fn.py', 'rl/autodl/eval_identity.py',
                                  'rl/tests/test_reward.py', 'rl/tools/pack_autodl.py', 'rl/autodl/new_hotfix.py'])
def test_training_hotfix_does_not_change_eval_identity(copy_root, name):
    before = eval_module.source_manifest()
    path = copy_root/name
    path.write_bytes((path.read_bytes() if path.exists() else b'') + b'\n# hotfix\n')
    assert eval_module.source_manifest() == before


@pytest.mark.parametrize('name', ['rl/harness/prompt.py', 'rl/harness/parse.py', 'rl/make_eval_sets.py',
                                  'vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/pmsm_control.h',
                                  'vendor/pmsm_m1/tools/native_sim.c', 'vendor/pmsm_svpwm_native/configuration.json'])
def test_eval_relevant_change_changes_identity(copy_root, name):
    before = eval_module.source_manifest()
    path = copy_root/name
    path.write_bytes(path.read_bytes() + b'\n')
    assert eval_module.source_manifest() != before


def test_frozen_change_rejected(copy_root):
    path = copy_root/'verifiers/generated/est.py'
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='冻结'):
        eval_module.source_manifest()
