"""裁决回归；均为合成输出/合成权重，绝非训练结果。"""
import json
import random
import shutil
import pytest
from rl.harness.parse import extract_submission, strict_submission
from rl.autodl.reward.reward_fn import select_high, Ledger
from rl.autodl.reward.ledger_auth import seal, read_rows, signature, ledger_key
from rl.autodl.audit_budget import totals, compare
from rl.tests.test_reward import ledger_record
from rl.tests.test_pack import results, refresh, rewrite
from rl.tools import import_autodl_results as imp, pack_autodl as pack


# parse-v3（D7）：宽松诊断抽取仍判 multiple_candidates；严格入口只看唯一 ```json 代码块：
# 无代码块 → no_json_block（零分）；第 3 例代码块外的 JSON 不参与判分，代码块内唯一对象被接受。
@pytest.mark.parametrize('text,strict,reward',[('{} {"vdc_v":200}',(None,None,'no_json_block'),0),
    ('{"vdc_v":200} {"vdc_v":200}',(None,None,'no_json_block'),0),
    ('```json\n{"vdc_v":200}\n```\n{"vdc_v":200}',('{"vdc_v":200}',{'vdc_v':200},'ok'),1)])
def test_multiple_candidates_every_entry(text,strict,reward,monkeypatch):
    assert extract_submission(text)==(None,None,'multiple_candidates')
    assert strict_submission(text)==strict
    from rl.autodl.reward import reward_fn as r
    monkeypatch.setattr(r,'reconstruct',lambda ref:{})
    monkeypatch.setattr(r,'score_attempts',lambda task,raw,*a,**kw:[dict(reward=int(bool(raw)))])
    assert r.worker(({},text,{},'L3',False))[0]['reward']==reward


@pytest.mark.parametrize('condition',['C-mf-topk','C-mf-rand'])
def test_permutation_invariance(condition):
    extras=[dict(uid='trusted-task',group_id='g',step=8,sample_index=i) for i in range(8)]
    scores=[1]*8
    expected={extras[i]['sample_index'] for i in select_high(condition,scores,extras)}
    rng=random.Random(281)
    for _ in range(100):
        rng.shuffle(extras)
        assert {extras[i]['sample_index'] for i in select_high(condition,scores,extras)}==expected


@pytest.mark.parametrize('attack',['positive_cost','negative_cost','bool_step','inf','delete','reorder','cumulative','unsigned'])
def test_ledger_tampering(tmp_path,attack):
    path=tmp_path/'ledger'
    Ledger(path).append(ledger_record())
    Ledger(path).append(ledger_record(sample_index=1,cost_cpu_s=.1))
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    if attack=='positive_cost': rows[0]['cost_cpu_s']=100
    if attack=='negative_cost': rows[0]['l3_calls']=-1
    if attack=='bool_step': rows[0]['step']=True
    if attack=='inf': rows[0]['cost_cpu_s']=float('inf')
    if attack=='delete': rows=rows[1:]
    if attack=='reorder': rows.reverse()
    if attack=='unsigned': del rows[0]['sig']
    if attack=='cumulative':
        rows[1]['l3_calls_total']=10
        rows[1]['sig']=signature(rows[1],ledger_key())
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError): totals(path)


def test_exposure_comparison(tmp_path):
    a=tmp_path/'a'; b=tmp_path/'b'
    Ledger(a).append(ledger_record()); Ledger(b).append(ledger_record(uid='other'))
    for path in (a,b):
        Ledger(path).seal_step(); Ledger(path).finalize()
    assert not compare(totals(a),totals(b))['comparable']


def test_release_anchor_and_rewritten_archive(tmp_path):
    archive=tmp_path/'bundle.tar.gz'; manifest=pack.build(pack.ROOT,archive)
    release=json.loads((pack.ROOT/'rl/releases'/(manifest['release_id']+'.json')).read_text())
    assert release['archive_sha256']==pack.sha(archive.read_bytes())
    changed=tmp_path/'changed.tar.gz'
    def mutation(member,data):
        if member.name=='trusted/rl/autodl/reward/reward_fn.py': data+=b'\n# changed\n'
        if member.name=='metadata/bundle_manifest.json':
            value=json.loads(data)
            for row in value['files']:
                if row['source']=='rl/autodl/reward/reward_fn.py':
                    raw=(pack.ROOT/row['source']).read_bytes()+b'\n# changed\n'
                    row.update(size=len(raw),sha256=pack.sha(raw))
            data=json.dumps(value).encode()
        return member,data
    rewrite(archive,changed,mutation)
    assert pack.check(changed) # 明确：内部一致性不足以证明来源。
    with pytest.raises(ValueError,match='包外'): pack.check(changed,release['archive_sha256'])


@pytest.mark.parametrize('field',['run_id','stage','condition','training_seed','base_sha256','adapter_sha256'])
def test_eval_identity_tamper(results,field):
    source,key,fp=results
    p=source/'pilot-post/dev/manifest.json'; config=json.loads(p.read_text())   # D11：先导只评 dev
    config['evaluation_identity'][field]='other'
    p.write_text(json.dumps(config)); refresh(source)
    with pytest.raises(ValueError): imp.verify_results(source,key=key,fp=fp)


def test_adapter_file_tamper(results):
    source,key,fp=results
    (source/'pilot-42/final_adapter/adapter_model.safetensors').write_bytes(b'other weights')
    refresh(source)
    with pytest.raises(ValueError,match='绑定'): imp.verify_results(source,key=key,fp=fp)


def test_release_record_mismatch(results):
    source,key,fp=results
    p=source/'manifest.json'; value=json.loads(p.read_text()); value['archive_sha256']='0'*64
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='发布'): imp.verify_results(source,key=key,fp=fp)


def test_assign_before_reorder():
    import types
    import numpy as np
    from rl.autodl.reward.sample_identity import assign_sample_indices
    data=types.SimpleNamespace(batch={'responses':np.arange(8)},non_tensor_batch={'uid':np.array(['g']*8)})
    assign_sample_indices(data)
    assert list(data.non_tensor_batch['r2_sample_index'])==list(range(8))
    order=[7,2,5,0,6,1,4,3]
    data.batch['responses']=data.batch['responses'][order]
    data.non_tensor_batch={k:v[order] for k,v in data.non_tensor_batch.items()}
    assert list(data.non_tensor_batch['r2_sample_index'])==list(data.batch['responses'])
    with pytest.raises(ValueError,match='覆盖'): assign_sample_indices(data)


@pytest.fixture
def full_results(results):
    from rl.autodl.eval_identity import artifact_digest, expected_identity
    from rl.harness.signing import sign, canonical, chain_digest
    source,key,fp=results
    for condition in imp.CONDITIONS:
        run=condition+'-42'
        shutil.copytree(source/'pilot-42',source/run)
        p=source/run/'run_config.json'; config=json.loads(p.read_text()); config['condition']=condition
        p.write_text(json.dumps(config))
        adapter=source/run/'final_adapter'
        (adapter/'adapter_model.safetensors').write_bytes(condition.encode())
        row=seal(ledger_record(condition=condition),key=key)
        (source/run/'rewards.jsonl').write_text(json.dumps(row)+'\n')
        Ledger(source/run/'rewards.jsonl').seal_step(); Ledger(source/run/'rewards.jsonl').finalize()
        label='post-'+run
        shutil.copytree(source/'pilot-post',source/label)
        for split in imp.SPLITS:
            directory=source/label/split
            p=directory/'manifest.json'; config=json.loads(p.read_text())
            config['evaluation_identity']=expected_identity(label,42,'b'*64,artifact_digest(adapter),'fixture-run')
            p.write_text(json.dumps(config)); mh=pack.sha(canonical(config))
            p=directory/'samples.jsonl'; row=json.loads(p.read_text()); row=sign(row,mh,key,None)
            p.write_text(json.dumps(row)+'\n')
            p=directory/'summary.json'; summary=json.loads(p.read_text())
            summary.update(run_manifest_hash=mh,signature_chain_sha256=chain_digest([row]))
            p.write_text(json.dumps(summary))
    for condition in ('C-mf-rand','C-mf-topk'):
        h=totals(source/'C-hi-42/rewards.jsonl',key); c=totals(source/(condition+'-42')/'rewards.jsonl',key)
        (source/('budget-'+condition+'.json')).write_text(json.dumps(compare(h,c)))
    refresh_full(source)
    return source,key,fp


def refresh_full(source):
    _,runs,_=imp.required('full','42')
    (source/'validation_curves.json').write_text(json.dumps(imp.validation_curves(source,runs,__import__('rl.harness.signing',fromlist=['results_key']).results_key())))
    refresh(source)
    p=source/'manifest.json'; m=json.loads(p.read_text()); m['mode']='full'; p.write_text(json.dumps(m))


def test_full_import_and_cross_condition_replay(full_results):
    source,key,fp=full_results
    assert imp.verify_results(source,key=key,fp=fp)['mode']=='full'
    for split in imp.SPLITS:
        for name in ('manifest.json','samples.jsonl','summary.json'):
            shutil.copyfile(source/'post-C-hi-42'/split/name,source/'post-C-lo-42'/split/name)
    refresh_full(source)
    with pytest.raises(ValueError,match='绑定'): imp.verify_results(source,key=key,fp=fp)


def test_same_adapter_across_conditions(full_results):
    source,key,fp=full_results
    for name in ('adapter_config.json','adapter_model.safetensors','sha256.json'):
        shutil.copyfile(source/'C-hi-42/final_adapter'/name,source/'C-lo-42/final_adapter'/name)
    refresh_full(source)
    with pytest.raises(ValueError,match='重复 adapter'): imp.verify_results(source,key=key,fp=fp)


def test_import_incomparable_signed_exposure(full_results):
    source,key,fp=full_results
    row=seal(ledger_record(condition='C-lo',uid='other-task'),key=key)
    (source/'C-lo-42/rewards.jsonl').write_text(json.dumps(row)+'\n')
    Ledger(source/'C-lo-42/rewards.jsonl').seal_step(); Ledger(source/'C-lo-42/rewards.jsonl').finalize()
    refresh_full(source)
    with pytest.raises(ValueError,match='不可比'): imp.verify_results(source,key=key,fp=fp)
