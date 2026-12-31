import json
import pytest
from rl.autodl.reward.reward_fn import select_high, score_attempts, Ledger


def test_selection():
    extras = [dict(uid='trusted-task',group_id=str(i//8), sample_index=i%8, step=1) for i in range(16)]
    scores = [i%8/8 for i in range(16)]
    assert select_high('C-hi', scores, extras) == set(range(16))
    assert select_high('C-lo', scores, extras) == set()
    assert select_high('C-mf-topk', scores, extras) == {6,7,14,15}
    assert select_high('C-mf-rand', scores, extras) == select_high('C-mf-rand', scores, extras)
    with pytest.raises(ValueError):
        select_high('C-mf-topk', scores[:7], extras[:7])


def test_retry():
    bad = dict(passed=True, status='infra_failure', evaluations=[], l3_calls=1, cost_cpu_s=2)
    rows = score_attempts({}, '{}', 'L3', scorer=lambda *a: bad)
    assert len(rows) == 2
    assert all(r['reward'] == 0 for r in rows)
    good = dict(bad, status='ok')
    seq = iter([bad, good])
    assert score_attempts({}, '{}', 'L3', scorer=lambda *a: next(seq))[-1]['reward'] == 1


def test_ledger(tmp_path):
    p = tmp_path/'rewards.jsonl'
    Ledger(p).append(ledger_record(l3_calls=2, cost_cpu_s=1))
    Ledger(p).append(ledger_record(l3_calls=1, cost_cpu_s=1))
    assert json.loads(p.read_text().splitlines()[-1])['l3_calls_total'] == 3


def test_seed_disjoint():
    from rl.autodl.gen_data import check_seeds
    from pathlib import Path
    manifests = [json.loads(p.read_text()) for p in Path('rl/eval_sets').glob('*.json')]
    check_seeds([dict(seed=42)],manifests)
    with pytest.raises(ValueError):
        check_seeds([dict(seed=10**9)],manifests)


def test_parser_invalid_no_reward(monkeypatch):
    from rl.autodl.reward import reward_fn as r
    monkeypatch.setattr(r,'reconstruct',lambda ref: {})
    seen=[]
    def fake(task,raw,level,**kw):
        seen.append(raw)
        return [dict(reward=int(bool(raw))) ]
    monkeypatch.setattr(r,'score_attempts',fake)
    for text,finish in [('[{}]','stop'),('{}','length'),('{','stop'),('{"x":1,"x":2}','stop')]:
        assert r.worker(({},text,dict(finish_reason=finish),'L3',False))[-1]['reward']==0
    assert seen==['']*4


def test_nested_infra():
    r=dict(passed=True,status='ok',evaluations=[dict(status='infra_failure')],l3_calls=2,cost_cpu_s=1)
    assert score_attempts({},'{}','L3',scorer=lambda *a:r)[-1]['reward']==0


@pytest.mark.parametrize('condition,high', [('C-hi',8),('C-lo',0),('C-mf-topk',2),('C-proxy',None)])
def test_batch_conditions(monkeypatch,tmp_path,condition,high):
    from rl.autodl.reward import reward_fn as r
    # D9：置毒/预检是进程级状态，这里显式复位并跳过真实 L3 预检；extras 补 finish_reason（D7 要求适配层提供）。
    monkeypatch.setattr(r,'_POISON',None)
    monkeypatch.setattr(r,'_PREFLIGHT_OK',True)
    class Inline:
        def map(self,fn,jobs):
            return map(fn,jobs)
    monkeypatch.setattr(r,'pool',lambda:Inline())
    def fake(job):
        level=job[3]
        return [dict(passed=True,reward=1,status='ok',evaluations=[],attempt=0,
                     parse_reason='ok',l3_calls=int(level=='L3'),cost_cpu_s=.1)]
    monkeypatch.setattr(r,'worker',fake)
    monkeypatch.setenv('R2_REWARD_LOG',str(tmp_path/'rewards.jsonl'))
    monkeypatch.setenv('R2_CONDITION',condition)
    ref=dict(family='F-TUN',difficulty=1,seed=1,namespace='test',key_fingerprint='test')
    extras=[dict(step=1,group_id='g',sample_index=i,finish_reason='stop') for i in range(8)]
    if high is None:
        # D8：C-proxy 本轮取消，奖励层拒绝（原断言为 C-proxy 下 8 次 L3）。
        with pytest.raises(ValueError,match='C-proxy'):
            r.compute_score_batch(['F-TUN']*8,['{}']*8,[ref]*8,extras)
        assert not (tmp_path/'rewards.jsonl').exists()
        return
    assert r.compute_score_batch(['F-TUN']*8,['{}']*8,[ref]*8,extras)==[1]*8
    rows=[json.loads(x) for x in (tmp_path/'rewards.jsonl').read_text().splitlines()]
    assert sum(x['l3_calls'] for x in rows if 'kind' not in x)==high
    assert rows[-1]['l3_calls_total']==high


def test_topk_tie_and_reorder():
    extras=[dict(uid='trusted-task',group_id='g',sample_index=i,step=1) for i in reversed(range(8))]
    chosen=select_high('C-mf-topk',[1]*8,extras)
    from rl.autodl.reward.reward_fn import selection_hash
    assert {extras[i]['sample_index'] for i in chosen}=={e['sample_index'] for e in sorted(extras,key=selection_hash)[:2]}


def test_rand_probability_bounds(monkeypatch):
    # D8：C-mf-rand 从“每个回答以概率 p 抽中”改为“每组在合法回答中恰好随机 k 个（R2_TOPK，默认 2）”；
    # 原 p=0/p=1/p 越界三条断言对应改为 k=0/k=8/k 越界，另加“设置 R2_P 必须报错”。
    extras=[dict(uid='trusted-task',group_id='g',step=5,sample_index=i) for i in range(8)]
    assert len(select_high('C-mf-rand',[1]*8,extras))==2
    monkeypatch.setenv('R2_TOPK','0')
    assert select_high('C-mf-rand',[1]*8,extras)==set()
    monkeypatch.setenv('R2_TOPK','8')
    assert select_high('C-mf-rand',[1]*8,extras)==set(range(8))
    monkeypatch.setenv('R2_TOPK','9')
    with pytest.raises(ValueError): select_high('C-mf-rand',[1]*8,extras)
    monkeypatch.setenv('R2_TOPK','2'); monkeypatch.setenv('R2_P','.25')
    with pytest.raises(ValueError,match='R2_P'): select_high('C-mf-rand',[1]*8,extras)


def test_ledger_partial_rejected(tmp_path):
    path=tmp_path/'ledger'
    path.write_bytes(b'{"l3_calls_total":4}')
    with pytest.raises(ValueError): Ledger(path).append(dict(l3_calls=1))
    assert path.read_bytes()==b'{"l3_calls_total":4}'


def ledger_record(**overrides):
    return dict(dict(step=1,uid='fixture',group_id='g',sample_index=0,family='F-TUN',condition='C-hi',validation=False,
                level='L3',passed=True,reward=1,status='ok',infra_failure=False,attempt=0,parse_reason='ok',
                l3_calls=1,cost_cpu_s=0.,scheduled_l3_fraction=1,run_id='fixture-run',training_seed=42),**overrides)
