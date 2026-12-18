"""第一阶段 D9 / H1 / H2 / H3 / H4 / M1：账本续跑、去重、置毒与熔断。合成数据，不调用仿真。"""
import json
import os
import pytest
from rl.autodl.reward import reward_fn as r
from rl.autodl.reward.ledger_auth import read_ledger, signature, ledger_key
from rl.autodl.audit_budget import totals, compare
from rl.tests.test_phase1_harness_reward import batch, rows, N, Inline, fake_worker  # noqa: F401  (fixture)

GROUPS = [('F-TUN', ['v:1:1']*N), ('F-DES', ['v:0:1']*N)]


def new_process(monkeypatch):
    """模拟 verl 崩溃后从检查点重启：新进程没有会话记录、未置毒、需重新预检（此处跳过真实预检）。"""
    monkeypatch.setattr(r, '_SESSIONS', set(), raising=False)
    monkeypatch.setattr(r, '_POISON', None, raising=False)


def reference_ledger(batch, condition='C-hi'):
    for step in (1, 2, 3, 4):
        batch(condition, GROUPS, step=step)
    r.Ledger(batch.path).finalize()
    return totals(batch.path)


def test_h1_replay_of_sealed_step_after_resume(batch, monkeypatch, tmp_path):
    """H1：第 3 步已封印、检查点在第 2 步；续跑先验证（step=2）再重放第 3 步。"""
    for step in (1, 2, 3):
        batch('C-hi', GROUPS, step=step)
    new_process(monkeypatch)
    batch('C-hi', [('F-TUN', ['v:1:1'])], step=2, validation=True)
    batch('C-hi', GROUPS, step=3, group_ids={0: 'new-uuid-a', 1: 'new-uuid-b'})   # verl 每步 uuid 不同
    batch('C-hi', GROUPS, step=4)
    r.Ledger(batch.path).finalize()
    ledger, complete = read_ledger(batch.path)
    assert complete and [x['kind'] for x in ledger if 'kind' in x].count('resume') == 1
    replayed = totals(batch.path)
    monkeypatch.setenv('R2_REWARD_LOG', str(tmp_path/'ref.jsonl')); batch.path = tmp_path/'ref.jsonl'
    monkeypatch.setattr(r, '_SESSIONS', set(), raising=False)
    reference = reference_ledger(batch)
    # H3：身份不含 verl group_id；重放后有效 rollout 与暴露量与无崩溃运行一致，可比。
    assert compare(reference, replayed)['comparable']
    assert replayed['train']['rollouts'] == reference['train']['rollouts'] == 4*2*N
    assert replayed['train']['replay_l3_calls'] == 2*N and replayed['train']['superseded_rollouts'] == 2*N
    assert replayed['train']['l3_calls'] == reference['train']['l3_calls']


def test_h2_unsealed_tail_gets_signed_abort(batch, monkeypatch):
    """H2：第 3 步只写了部分记录、未封印即被杀；续跑写 abort 后允许重放第 3 步。"""
    batch('C-hi', GROUPS, step=1)
    batch('C-hi', GROUPS, step=2)
    ledger = r.Ledger(batch.path)
    from rl.tests.test_reward import ledger_record
    for i in range(3):
        ledger.append(ledger_record(step=3, sample_index=i, uid='partial', run_id='fixture-run'))
    new_process(monkeypatch)
    batch('C-hi', [('F-TUN', ['v:1:1'])], step=2, validation=True)
    batch('C-hi', GROUPS, step=3)
    r.Ledger(batch.path).finalize()
    ledger, complete = read_ledger(batch.path)
    aborts = [x for x in ledger if x.get('kind') == 'abort']
    assert complete and len(aborts) == 1 and aborts[0]['step'] == 3 and aborts[0]['step_records'] == 3
    t = totals(batch.path)['train']
    assert t['aborted_records'] == 3 and t['rollouts'] == 3*2*N
    assert 'partial' not in t['task_exposures']
    assert t['l3_calls_all'] == t['l3_calls'] + 3 and t['replay_l3_calls'] == 3


def test_same_session_duplicate_step_still_rejected(batch):
    """同一会话（同一进程）内重复判同一训练步仍拒绝：这是 verl 重调/重复入账的信号。"""
    batch('C-hi', GROUPS, step=1)
    batch('C-hi', GROUPS, step=2)
    with pytest.raises(ValueError, match='缺封印或重复'):
        batch('C-hi', GROUPS, step=1)


def test_read_ledger_rejects_replay_without_boundary(batch):
    batch('C-hi', GROUPS, step=1)
    batch('C-hi', GROUPS, step=2)
    data = rows(batch.path)
    from rl.autodl.reward.ledger_auth import seal, control
    # 伪造：无 resume 边界直接追加第 1 步（用正确签名）
    from rl.tests.test_reward import ledger_record
    forged = seal(ledger_record(step=1, run_id='fixture-run'), data[-1])
    batch.path.write_text(''.join(json.dumps(x)+'\n' for x in data+[forged]))
    with pytest.raises(ValueError, match='重复'):
        read_ledger(batch.path, allow_incomplete=True)


@pytest.mark.parametrize('attack', ['edit_abort', 'resign_abort', 'drop_abort'])
def test_abort_record_tamper(batch, monkeypatch, attack):
    batch('C-hi', GROUPS, step=1)
    from rl.tests.test_reward import ledger_record
    r.Ledger(batch.path).append(ledger_record(step=2, run_id='fixture-run'))
    new_process(monkeypatch)
    batch('C-hi', GROUPS, step=2)
    data = rows(batch.path)
    index = next(i for i, x in enumerate(data) if x.get('kind') == 'abort')
    if attack in ('edit_abort', 'resign_abort'):
        data[index]['step_records'] = 0
        if attack == 'resign_abort':
            data[index]['sig'] = signature(data[index], ledger_key())
    else:
        del data[index]
    batch.path.write_text(''.join(json.dumps(x)+'\n' for x in data))
    with pytest.raises(ValueError):
        read_ledger(batch.path, allow_incomplete=True)


def test_m1_poison_prevents_double_scoring(batch, monkeypatch):
    """M1：verl compute_reward 捕获异常后会无条件再调一次；第二次必须不判分、不入账。"""
    calls = []
    good = fake_worker(calls)
    def flaky(job):
        if len(calls) == 5:
            calls.append('crash')
            raise OSError('worker 崩溃')
        return good(job)
    monkeypatch.setattr(r, 'worker', flaky)
    class Lazy:   # 与 ProcessPoolExecutor.map 一样逐个产出结果：崩溃前已有 5 条入账
        def map(self, fn, jobs):
            return map(fn, jobs)
    monkeypatch.setattr(r, 'pool', lambda: Lazy())
    with pytest.raises(OSError):
        batch('C-hi', GROUPS, step=1)
    written = rows(batch.path)
    monkeypatch.setattr(r, 'pool', lambda: pytest.fail('置毒后不得再判分'))
    with pytest.raises(RuntimeError, match='已失败'):
        batch('C-hi', GROUPS, step=1)
    assert rows(batch.path) == written and len(written) == 5


def test_h4_infra_breaker_seals_then_raises(batch, monkeypatch):
    monkeypatch.setenv('R2_MIN_INFRA_FAILURES', '1')    # F9：默认还要求 ≥3 个；这里保留"只看比例"的原场景（新判据见 test_phase1_fix）
    answers = ['infra']*1 + ['v:1:1']*(N-1)
    batch('C-hi', GROUPS, step=1)
    with pytest.raises(RuntimeError, match='基础设施失败比例'):
        batch('C-hi', [('F-TUN', answers), ('F-DES', ['v:1:1']*N)], step=2)   # 1/16 = 6.25% > 2%
    assert rows(batch.path)[-1]['kind'] == 'seal'     # 先封印：续跑不会遇到未封印尾部
    with pytest.raises(RuntimeError, match='已失败'):
        batch('C-hi', GROUPS, step=3)


def test_h4_breaker_threshold_configurable(batch, monkeypatch):
    monkeypatch.setenv('R2_MAX_INFRA_FRACTION', '0.1')
    answers = ['infra'] + ['v:1:1']*(N-1)
    batch('C-hi', [('F-TUN', answers), ('F-DES', ['v:1:1']*N)], step=1)        # 6.25% ≤ 10%
    monkeypatch.setenv('R2_MAX_INFRA_FRACTION', '0.02')
    batch('C-hi', GROUPS, step=2)                                             # 0% 正常


def test_h4_breaker_counts_mf_l3_only_over_selected(batch, monkeypatch):
    monkeypatch.setenv('R2_MIN_INFRA_FAILURES', '1')    # F9：2 个失败低于默认下限 3；本用例只验证分母 = 被选中的 L3
    answers = ['infra', 'infra'] + ['v:0:0']*(N-2)
    with pytest.raises(RuntimeError, match='L3'):
        batch('C-mf-topk', [('F-TUN', answers)], step=1)


def test_preflight_failure_stops_and_poisons(batch, monkeypatch, tmp_path):
    monkeypatch.setattr(r, '_PREFLIGHT_OK', False)
    monkeypatch.setattr(r, 'preflight_worker', lambda _=None: dict(
        L1=dict(status='ok', infra=False, l3_calls=0, cost_cpu_s=0., reasons=[]),
        L3=dict(status='infra_failure', infra=True, l3_calls=1, cost_cpu_s=0., reasons=['ValueError: not in the subpath'])))
    with pytest.raises(RuntimeError, match='启动预检失败'):
        batch('C-hi', GROUPS, step=1)
    assert not batch.path.exists()
    assert json.loads((tmp_path/'rewards.jsonl.preflight.jsonl').read_text())['L3']['infra']
    monkeypatch.setattr(r, 'preflight_worker', lambda _=None: pytest.fail('置毒后不再预检'))
    with pytest.raises(RuntimeError, match='已失败'):
        batch('C-hi', GROUPS, step=1)


def test_preflight_success_runs_once(batch, monkeypatch):
    monkeypatch.setattr(r, '_PREFLIGHT_OK', False)
    seen = []
    def ok(_=None):
        seen.append(1)
        return dict(L1=dict(status='ok', infra=False, l3_calls=0, cost_cpu_s=0., reasons=[]),
                    L3=dict(status='ok', infra=False, l3_calls=1, cost_cpu_s=0., reasons=[]))
    monkeypatch.setattr(r, 'preflight_worker', ok)
    batch('C-hi', GROUPS, step=1)
    batch('C-hi', GROUPS, step=2)
    assert seen == [1]


def test_h4_runtime_dir_outside_trusted_root_rejected(monkeypatch, tmp_path):
    from rl.harness.runtime import configure
    monkeypatch.setenv('R2_RUNTIME_DIR', str(tmp_path/'outside'))
    with pytest.raises(ValueError, match='trusted 根目录'):
        configure()


def test_eos_set_from_generation_config(tmp_path):
    (tmp_path/'generation_config.json').write_text(json.dumps(dict(eos_token_id=[151645, 151643])))
    ids = r.generation_eos_ids(tmp_path, tokenizer_eos=151645)
    assert ids == {151645, 151643}
    assert r.finish_reason([1, 2, 151643], ids) == 'stop'
    assert r.finish_reason([1, 2, 3], ids) == 'length' and r.finish_reason([], ids) == 'length'
    (tmp_path/'generation_config.json').write_text('{}')
    with pytest.raises(ValueError):
        r.generation_eos_ids(tmp_path)


def test_reward_sources_cover_reward_code():
    sources = r.reward_sources()
    assert 'rl/autodl/reward/reward_fn.py' in sources and 'rl/harness/parse.py' in sources
    assert not any(k.startswith('rl/tests/') for k in sources)
