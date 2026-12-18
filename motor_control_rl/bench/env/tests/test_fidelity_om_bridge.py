"""L4 接判分器（fidelity_om.bridge）：替身只在上下文内生效，退出后恢复真实 env/fidelity；cache 模式不运行仿真。
om_envint：由 om_work/l4/tests/test_bridge.py 迁入。出题用的密钥改为临时文件（monkeypatch tasks.generators.common.SECRET_PATH），
不在 bench/tasks/hidden 下生成密钥；生成器运行目录也改到临时目录。"""
import sys
import pytest
import fidelity
import fidelity_om as L4
from fidelity_om.bridge import l4_as_fidelity


@pytest.fixture
def task(tmp_path, monkeypatch):
    from tasks.generators import common, tuning, runtime
    monkeypatch.setattr(common, 'SECRET_PATH', tmp_path / 'secret')
    monkeypatch.setattr(runtime, 'ROOT', tmp_path / 'gen_runtime')        # 冻结生成器的运行目录（缺省在 bench/notes 下）
    monkeypatch.delenv('R2_REQUIRE_SECRET', raising=False)
    return tuning.generate(12345, 3)


def test_record_and_restore(task):
    from verifiers.generated import score
    with l4_as_fidelity('record') as calls:
        s = score(task, {'gains': task['public']['default_gains']}, 'L3')
    assert sys.modules['fidelity'] is fidelity and len(calls) == 1 and calls[0]['slot_level'] == 'L3'
    assert s['status'] == 'infra_failure' and s['l3_calls'] == 0 and s['passed'] is False   # record 模式绝不给出通过


def test_cache_mode_miss_is_infra_failure(task, tmp_path):
    from verifiers.generated import score
    with l4_as_fidelity('cache', cache=L4.ResultCache(tmp_path / 'c'), build_tag='pmsmdrive-none'):
        s = score(task, {'gains': task['public']['default_gains']}, 'L3')
    assert sys.modules['fidelity'] is fidelity
    assert s['status'] == 'infra_failure' and not s['passed'] and 'cache_miss' in s['evaluations'][0]['reason']
