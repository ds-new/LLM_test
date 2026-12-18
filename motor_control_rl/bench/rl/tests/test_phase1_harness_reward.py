"""第一阶段 D8 / M2 / H6 / P9：奖励路由。合成回答 + 替身判分 worker，不调用仿真。"""
import json
import pytest
from rl.autodl.reward import reward_fn as r
from rl.autodl.reward.reward_fn import select_high

N = 8


def fake_worker(calls):
    """回答文本约定：'bad' 格式非法；'v:<L1奖励>:<L3奖励>' 合法；'infra' L3 基础设施失败；'reject' schema 越界。"""
    def worker(job):
        ref, text, extra, level, proxy = job
        assert proxy is False
        calls.append((extra['sample_index'], ref['family'], level))
        if text == 'bad':
            return [dict(passed=False, reward=0, status='rejected_input', evaluations=[], attempt=0,
                         parse_reason='no_json_block', l3_calls=0, cost_cpu_s=0.)]
        if text == 'reject':
            return [dict(passed=False, reward=0, status='rejected_input', evaluations=[], attempt=0,
                         parse_reason='ok', l3_calls=0, cost_cpu_s=0.)]
        if text == 'infra' and level == 'L3':
            return [dict(passed=False, reward=0, status='infra_failure', evaluations=[dict(status='infra_failure')],
                         attempt=a, parse_reason='ok', l3_calls=1, cost_cpu_s=.1) for a in (0, 1)]
        _, l1, l3 = text.split(':') if text.startswith('v:') else ('v', '1', '1')
        reward = int(l3 if level == 'L3' else l1)
        return [dict(passed=bool(reward), reward=reward, status='ok', evaluations=[], attempt=0, parse_reason='ok',
                     l3_calls=int(level == 'L3'), cost_cpu_s=.1)]
    return worker


class Inline:
    def map(self, fn, jobs):
        return list(map(fn, jobs))


@pytest.fixture
def batch(monkeypatch, tmp_path):
    monkeypatch.setattr(r, '_POISON', None, raising=False)
    monkeypatch.setattr(r, '_PREFLIGHT_OK', True, raising=False)
    monkeypatch.setattr(r, '_SESSIONS', set(), raising=False)
    monkeypatch.setattr(r, 'pool', lambda: Inline())
    monkeypatch.setenv('R2_REWARD_LOG', str(tmp_path/'rewards.jsonl'))
    monkeypatch.setenv('R2_RUN_ID', 'fixture-run')
    monkeypatch.delenv('R2_P', raising=False)
    calls = []
    monkeypatch.setattr(r, 'worker', fake_worker(calls))

    def run(condition, groups, step=1, validation=False, group_ids=None):
        monkeypatch.setenv('R2_CONDITION', condition)
        sources, texts, refs, extras = [], [], [], []
        for g, (family, answers) in enumerate(groups):
            ref = dict(family=family, difficulty=1, seed=g, namespace='test', key_fingerprint='test')
            for i, text in enumerate(answers):
                sources.append(family); texts.append(text); refs.append(ref)
                extras.append(dict(step=step, group_id=(group_ids or {}).get(g, f'uuid-{step}-{g}'),
                                   sample_index=i, finish_reason='stop', validation=validation))
        calls.clear()
        rewards = r.compute_score_batch(sources, texts, refs, extras)
        return rewards, list(calls)
    run.path = tmp_path/'rewards.jsonl'
    return run


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize('condition', ['C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand'])
def test_est_main_criterion_only_no_simulation(batch, condition):
    """D8/P9：F-EST 在任何条件下都只按主判据（level=main，零仿真），也不进入 L3 选择。"""
    _, calls = batch(condition, [('F-EST', ['v:1:1']*N), ('F-TUN', ['v:1:1']*N)])
    assert {level for _, family, level in calls if family == 'F-EST'} == {'main'}
    assert sum(1 for _, f, level in calls if f == 'F-EST') == N
    ledger = [x for x in rows(batch.path) if 'kind' not in x]
    assert all(x['level'] == 'main' and x['l3_calls'] == 0 for x in ledger if x.get('family') == 'F-EST')


def test_validation_est_main_and_l3_for_others(batch):
    _, calls = batch('C-lo', [('F-EST', ['v:1:1']), ('F-DES', ['v:1:1'])], validation=True)
    # D12：验证集非 EST 题同时在 L1 与 L3 上评估并记录（奖励取 L3）；EST 仍只按主判据
    assert sorted(level for _, _, level in calls) == ['L1', 'L3', 'main']
    assert {x['condition'] for x in rows(batch.path) if 'kind' not in x} == {'C-hi'}


def test_topk_only_legal_answers_top2_by_l1(batch):
    """M2/D8：L1 全 0 时旧实现按哈希在 8 个里任取 2 个（含非法）；现在只在合法回答里取。"""
    answers = ['bad', 'v:0:1', 'bad', 'reject', 'v:1:0', 'bad', 'v:0:1', 'v:1:1']
    rewards, calls = batch('C-mf-topk', [('F-DES', answers)])
    l3 = sorted(i for i, _, level in calls if level == 'L3')
    assert l3 == [4, 7]                                 # 两个 L1=1 的合法回答
    assert rewards == [0, 0, 0, 0, 0, 0, 0, 1]          # 选中者奖励取 L3，其余取 L1


def test_topk_l1_all_zero_never_picks_illegal(batch):
    answers = ['bad', 'v:0:1', 'bad', 'bad', 'v:0:1', 'bad', 'bad', 'bad']
    _, calls = batch('C-mf-topk', [('F-DES', answers)])
    assert sorted(i for i, _, level in calls if level == 'L3') == [1, 4]


@pytest.mark.parametrize('legal', [0, 1, 2, 3, 8])
def test_rand_exactly_two_legal_per_group(batch, legal):
    answers = ['v:0:1']*legal + ['bad']*(N-legal)
    _, calls = batch('C-mf-rand', [('F-TUN', answers), ('F-EST', ['v:1:1']*N)])
    chosen = [i for i, family, level in calls if level == 'L3']
    assert len(chosen) == min(2, legal) and all(i < legal for i in chosen)
    assert not [1 for _, family, level in calls if family == 'F-EST' and level == 'L3']


def test_rand_selection_independent_of_scores_and_group_uuid(batch, monkeypatch, tmp_path):
    _, a = batch('C-mf-rand', [('F-TUN', ['v:0:1']*N)], step=7, group_ids={0: 'uuid-a'})
    monkeypatch.setenv('R2_REWARD_LOG', str(tmp_path/'other.jsonl'))
    _, b = batch('C-mf-rand', [('F-TUN', ['v:1:0']*N)], step=7, group_ids={0: 'uuid-b'})
    pick = lambda calls: sorted(i for i, _, level in calls if level == 'L3')
    assert pick(a) == pick(b)


def test_rand_uniform_over_steps():
    """恰好 2 个且对每个回答位置近似均匀（2/8）。"""
    counts = [0]*N
    for step in range(4000):
        extras = [dict(uid='task', group_id='g', step=step, sample_index=i) for i in range(N)]
        chosen = select_high('C-mf-rand', [0]*N, extras)
        assert len(chosen) == 2
        for i in chosen:
            counts[i] += 1
    assert all(abs(c/4000 - .25) < .03 for c in counts)


def test_proxy_rejected_everywhere(batch, monkeypatch):
    with pytest.raises(ValueError, match='P5'):
        batch('C-proxy', [('F-EST', ['v:1:1']*N)])
    with pytest.raises(ValueError, match='C-proxy'):
        select_high('C-proxy', [1]*N, [dict(uid='t', group_id='g', step=1, sample_index=i) for i in range(N)])
    with pytest.raises(ValueError, match='C-proxy'):
        r.score_attempts({}, '{}', 'L1', scorer=lambda *a: None, proxy=True)
    from rl.autodl.reward.ledger_auth import validate
    from rl.tests.test_reward import ledger_record
    with pytest.raises(ValueError):
        validate(ledger_record(condition='C-proxy'), signed=False)


def test_budget_reported_by_family(batch):
    from rl.autodl.audit_budget import totals, compare
    batch('C-hi', [('F-TUN', ['v:1:1']*N), ('F-DES', ['bad']*4+['v:1:1']*4), ('F-EST', ['v:1:1']*N)])
    r.Ledger(batch.path).finalize()
    t = totals(batch.path)['train']
    assert t['l3_calls'] == 8+4      # 非法回答在冻结 scorer 中零调用（替身同样给 0）；EST 为 0
    assert t['by_family']['F-EST']['l3_calls'] == 0 and t['by_family']['F-TUN']['l3_calls'] == 8
    assert t['by_family']['F-DES']['l3_calls'] == 4 and t['by_family']['F-EST']['rollouts'] == N
    assert compare(totals(batch.path), totals(batch.path))['actual_l3_ratio_by_family']['F-EST'] is None


def test_missing_finish_reason_is_explicit_error(batch, monkeypatch):
    monkeypatch.setenv('R2_CONDITION', 'C-hi')
    ref = dict(family='F-TUN', difficulty=1, seed=1, namespace='test', key_fingerprint='test')
    extras = [dict(step=1, group_id='g', sample_index=i) for i in range(N)]
    with pytest.raises(ValueError, match='finish_reason'):
        r.compute_score_batch(['F-TUN']*N, ['{}']*N, [ref]*N, extras)


def test_duplicate_identity_in_batch_rejected(batch, monkeypatch):
    monkeypatch.setenv('R2_CONDITION', 'C-hi')
    ref = dict(family='F-TUN', difficulty=1, seed=1, namespace='test', key_fingerprint='test')
    extras = [dict(step=1, group_id=g, sample_index=i, finish_reason='stop') for g in ('a', 'b') for i in range(N)]
    with pytest.raises(ValueError, match='身份重复'):
        r.compute_score_batch(['F-TUN']*2*N, ['{}']*2*N, [ref]*2*N, extras)


def est_task():
    plant = dict(rs_ohm=.12, lq_h=.003, psi_f_wb=.3, inertia_kgm2=.01)
    public = dict(family='F-EST', relative_tolerance=.1, known={}, scenario={}, excitation={},
                  parameter_bounds={k: [v*.4, v*2.4] for k, v in plant.items()})
    return dict(public=public, hidden=dict(plant=plant))


@pytest.mark.parametrize('scale', [1., 1.05, .91, 1.2, .5])
def test_est_main_matches_frozen_primary_criterion(monkeypatch, scale):
    """est_main_score 与冻结 est.score 的主判据逐项一致；冻结侧的一致性仿真用替身代替（不跑仿真）。"""
    from verifiers.generated import est
    task = est_task()
    monkeypatch.setattr(est, 'run', lambda out, *a, **k: (dict(status='infra_failure'), {}))
    for field in task['hidden']['plant']:
        params = dict(task['hidden']['plant']); params[field] *= scale
        raw = json.dumps(dict(parameters=params))
        frozen = est.score(task, raw, 'L1')
        mine = r.est_main_score(task, raw)
        assert mine['passed'] == frozen['passed']
        assert mine['checks'] == frozen['checks']
        assert mine['l3_calls'] == 0 and mine['evaluations'] == [] and mine['status'] == 'ok'
    for bad in ('', '{"parameters":{"rs_ohm":1}}', '{"parameters":{"rs_ohm":true}}'):
        assert r.est_main_score(task, bad)['status'] == 'rejected_input'
