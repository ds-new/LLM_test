"""完整性与禁重排回归；仅合成数据，不训练模型。"""
import json
import pytest
from rl.autodl.reward.reward_fn import Ledger
from rl.autodl.reward.ledger_auth import read_ledger, read_rows, signature, ledger_key
from rl.autodl.audit_budget import totals
from rl.autodl.reward.sample_identity import validate_group_order
from rl.tests.test_reward import ledger_record
from rl.tests.test_pack import results, refresh
from rl.tools import import_autodl_results as imp


def make_ledger(path):
    ledger=Ledger(path)
    for step in (1,2):
        ledger.append(ledger_record(step=step,cost_cpu_s=.125))
        ledger.append(ledger_record(step=step,level='L1',l3_calls=0,cost_cpu_s=.25))
        ledger.seal_step()
    ledger.finalize()
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize('attack',['tail','whole_step','seal','edit_seal','resign_seal','final','old_final'])
def test_truncation_and_seals(tmp_path,attack):
    path=tmp_path/'ledger'; rows=make_ledger(path)
    assert totals(path)['train']['l3_calls']==2
    if attack=='tail': rows=rows[:-2]
    if attack=='whole_step': rows=rows[:3]+rows[-1:]
    if attack=='seal': del rows[2]
    if attack in ('edit_seal','resign_seal'):
        rows[2]['total_records']+=1
        if attack=='resign_seal': rows[2]['sig']=signature(rows[2],ledger_key())
    if attack=='final': rows=rows[:-1]
    if attack=='old_final': rows=rows[:3]+rows[-1:]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError): totals(path)
    if attack in ('tail','final'):
        assert not read_ledger(path,allow_incomplete=True)[1]
    else:
        with pytest.raises(ValueError): read_ledger(path,allow_incomplete=True)


def test_closed_ledger_no_append(tmp_path):
    path=tmp_path/'ledger'; make_ledger(path)
    with pytest.raises(ValueError): Ledger(path).append(ledger_record(step=3))
    with pytest.raises(ValueError): Ledger(path).finalize()


@pytest.mark.parametrize('attack',['reverse','interleave','missing','duplicate','mixed_step','mixed_task'])
def test_group_contract(attack):
    extras=[dict(uid=str(g),group_id=str(g),step=1,sample_index=i) for g in range(2) for i in range(8)]
    validate_group_order(extras,8)
    if attack=='reverse': extras.reverse()
    if attack=='interleave': extras[1],extras[8]=extras[8],extras[1]
    if attack=='missing': extras.pop()
    if attack=='duplicate': extras[1]['sample_index']=0
    if attack=='mixed_step': extras[1]['step']=2
    if attack=='mixed_task': extras[1]['uid']='other'
    with pytest.raises(ValueError): validate_group_order(extras,8)


def test_incomplete_import_is_explicit_and_marked(results,tmp_path):
    source,key,fp=results
    path=source/'pilot-42/rewards.jsonl'
    path.write_text('\n'.join(path.read_text().splitlines()[:-1])+'\n'); refresh(source)
    with pytest.raises(ValueError,match='final_seal'): imp.verify_results(source,key=key,fp=fp)
    m=imp.verify_results(source,key=key,fp=fp,allow_incomplete=True)
    assert m['incomplete'] and not m['eligible_for_formal_conclusions']
    target=imp.import_results(source,tmp_path/'imported',key=key,fp=fp,allow_incomplete=True)
    receipt=json.loads(target.with_suffix('.import-status.json').read_text())
    assert receipt==dict(incomplete=True,eligible_for_formal_conclusions=False)


@pytest.mark.parametrize('condition',['C-hi','C-lo','C-mf-rand','C-mf-topk'])
@pytest.mark.parametrize('gpus',[1,2])
def test_balance_disabled(monkeypatch,condition,gpus):
    from rl.autodl import launch
    monkeypatch.setattr(launch.subprocess,'check_output',lambda *a,**kw:'81920\n81920\n')
    for k,v in dict(R2_CONDITION=condition,GPUS=str(gpus),R2_DATA_DIR='/tmp/data',R2_RUN_DIR='/tmp/run').items():
        monkeypatch.setenv(k,v)
    assert 'trainer.balance_batch=false' in launch.overrides()

@pytest.mark.parametrize('attack',['tail','seal','edit_seal','whole_step'])
def test_import_rejects_deleted_or_changed_closure(results,attack):
    source,key,fp=results
    path=source/'pilot-42/rewards.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if attack=='tail': rows=rows[:-1]
    if attack=='seal': del rows[1]
    if attack=='edit_seal': rows[1]['step_records']+=1
    if attack=='whole_step': rows=rows[-1:]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows)); refresh(source)
    with pytest.raises(ValueError): imp.verify_results(source,key=key,fp=fp)


@pytest.mark.parametrize('condition',['C-hi','C-lo','C-mf-rand','C-mf-topk'])
def test_batch_fails_before_scoring(monkeypatch,condition):
    from rl.autodl.reward import reward_fn as r
    monkeypatch.setattr(r,'_POISON',None)  # D9 置毒是进程级状态；每个用例从未失败状态开始
    monkeypatch.setenv('R2_CONDITION',condition)
    monkeypatch.setattr(r,'pool',lambda:pytest.fail('非法组不得开始判分'))
    ref=dict(family='F-TUN')
    extras=[dict(step=1,group_id='g',sample_index=i) for i in reversed(range(8))]
    with pytest.raises(ValueError,match='生成序号'):
        r.compute_score_batch(['F-TUN']*8,['{}']*8,[ref]*8,extras)
