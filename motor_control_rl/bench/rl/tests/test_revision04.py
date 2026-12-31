"""修复回归：合成数据均非训练成绩。"""
import json
import shutil
import subprocess
import sys
import pytest
from rl.harness.parse import strict_submission
from rl.tools import pack_autodl as pack
from rl.tools import import_autodl_results as imp
from rl.tests.test_pack import results, refresh


# parse-v3（D7）：单个 ```json 代码块现在是唯一合法格式（另见 test_phase1_harness_parse），
# 原第 4 例改为“两个 json 代码块”仍须拒绝；前三例（无代码块）仍拒绝。
@pytest.mark.parametrize('text', ['{} {}', '{} {"vdc_v":100}', '解释 {}', '```json\n{}\n```\n```json\n{}\n```'])
def test_strict_boundary(text):
    assert strict_submission(text)[1] is None


@pytest.mark.parametrize('field,value', [('l3_calls', -1), ('l3_calls', True), ('cost_cpu_s', -1), ('cost_cpu_s', float('nan')), ('cost_cpu_s', float('inf'))])
def test_bad_cost(results, field, value):
    source, key, fp = results
    path = source/'pilot-42/rewards.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]; rows[0][field] = value
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows)); refresh(source)
    with pytest.raises(ValueError):
        imp.verify_results(source, key=key, fp=fp)


def test_signed_eval_replay(results):
    source, key, fp = results
    for split in imp.required('pilot', '42')[2]['pilot-post']:   # D11：先导阶段只评 dev
        for name in ('manifest.json', 'samples.jsonl', 'summary.json'):
            shutil.copyfile(source/'pre'/split/name, source/'pilot-post'/split/name)
    refresh(source)
    with pytest.raises(ValueError, match='绑定'):
        imp.verify_results(source, key=key, fp=fp)


def test_external_bundle_anchor(tmp_path):
    archive = tmp_path/'bundle.tar.gz'
    pack.build(pack.ROOT, archive)
    assert pack.check(archive, pack.sha(archive.read_bytes()))
    with pytest.raises(ValueError, match='包外'):
        pack.check(archive, '0'*64)


def test_clean_original_bundle(tmp_path):
    from rl.tools.check_clean_bundle import check_clean_bundle
    archive = tmp_path/'bundle.tar.gz'
    pack.build(pack.ROOT, archive)
    check_clean_bundle(archive)


def test_required_vendor_files():
    files = pack.inventory(pack.ROOT)
    assert 'vendor/pmsm_foc/identification/summary.json' in files
    assert 'vendor/pmsm_foc/tools/foc.py' in files


def test_worker_multiple_json_zero(monkeypatch):
    from rl.autodl.reward import reward_fn as reward
    monkeypatch.setattr(reward, 'reconstruct', lambda ref: {})
    monkeypatch.setattr(reward, 'score_attempts', lambda task, raw, *args, **kw: [dict(reward=int(bool(raw)))])
    assert reward.worker(({}, '{} {"vdc_v":200}', {}, 'L3', False))[-1]['reward'] == 0


def test_adapter_requires_stable_identity(monkeypatch):
    import importlib.util
    import types
    import numpy as np
    manager = types.ModuleType('verl.workers.reward_manager')
    manager.register = lambda name: lambda cls: cls
    batch = types.ModuleType('verl.workers.reward_manager.batch')
    class Base:
        def verify(self, data):
            return data.non_tensor_batch['extra_info']
    batch.BatchRewardManager = Base
    monkeypatch.setitem(sys.modules, 'verl.workers.reward_manager', manager)
    monkeypatch.setitem(sys.modules, 'verl.workers.reward_manager.batch', batch)
    spec = importlib.util.spec_from_file_location('fixture_adapter', pack.ROOT/'rl/autodl/reward/verl_adapter.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    obj = module.R2BatchRewardManager(); obj.tokenizer = types.SimpleNamespace(eos_token_id=2)
    obj.r2_eos_ids = frozenset({2})   # R8：EOS 唯一实现读 generation_config.json，不再静默回退到 tokenizer；本测试只验身份
    data = types.SimpleNamespace(non_tensor_batch=dict(extra_info=[dict(split='train')]*2, uid=['g','g']),
        meta_info=dict(global_steps=1), batch=dict(prompts=np.zeros((2,1)), attention_mask=np.ones((2,2)), responses=np.array([[2],[2]])))
    monkeypatch.setenv('R2_CONDITION', 'C-mf-topk')
    monkeypatch.setenv('R2_N','2')
    assert [e['sample_index'] for e in obj.verify(data)] == [0,1]
    data.non_tensor_batch['r2_sample_index'] = [1,0]
    with pytest.raises(ValueError, match='生成序号'):
        obj.verify(data)
    data.non_tensor_batch['r2_sample_index'] = [0,0]
    with pytest.raises(ValueError, match='生成序号'):
        obj.verify(data)

    data.non_tensor_batch['r2_sample_index'] = [0,1.5]
    with pytest.raises(ValueError, match='整数'):
        obj.verify(data)
