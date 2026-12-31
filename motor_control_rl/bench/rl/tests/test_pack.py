"""CPU 合成夹具；所有分数均为测试输入，非训练结果。"""
import io
import json
from pathlib import Path
import tarfile
import pytest
from rl.tools import pack_autodl as pack
from rl.tools import import_autodl_results as imp
from rl.harness.signing import canonical, sign, chain_digest
from rl.harness.stats import summarize
from rl.harness.eval import digest, uid


@pytest.fixture
def bundle_root(tmp_path):
    root=tmp_path/'root'
    for n,b in pack.inventory(pack.ROOT).items():
        p=root/n; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b)
    return root


@pytest.mark.parametrize('name',[
 'tasks/hidden/key','rl/baselines_x/data.py','rl/harness/samples.jsonl','rl/harness/summary.json',
 'rl/harness/manifest.json','reference_solutions/a.py','adversarial/a.py','reviews/a.py',
 'reports/a.py','analysis/a.py','notes/a.py','runs/a.py','queue/a.py','.git/config',
 'rl/harness/__pycache__/x.pyc','vendor/fidelity_cache/a.c','env/results/a.py',
 'env/workspaces/a.py','rl/harness/test_secret.py','rl/autodl/old.tar.gz',
 'tasks/generators/_validation/x.py','verifiers/generated/tests/truth.py',
 'vendor/pmsm_m1/cache/history.c'])
def test_exclusions(bundle_root,tmp_path,name):
    p=bundle_root/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text('excluded sentinel')
    out=tmp_path/'ok.tar.gz'; m=pack.build(bundle_root,out)
    assert name not in {r['source'] for r in m['files']}
    assert pack.check(out)==m


def rewrite(source, dest, mutation):
    with tarfile.open(source) as src,tarfile.open(dest,'w:gz') as dst:
        for member in src:
            data=src.extractfile(member).read()
            member,data=mutation(member,data)
            member.size=len(data); dst.addfile(member,io.BytesIO(data))


@pytest.mark.parametrize('attack',['content','manifest','absolute','traversal','symlink','device','duplicate','excluded'])
def test_archive_attacks(bundle_root,tmp_path,attack):
    src=tmp_path/'ok.tar.gz'; pack.build(bundle_root,src); dest=tmp_path/'bad.tar.gz'
    def mutation(m,b):
        if m.name=='metadata/bundle_manifest.json':
            if attack=='manifest':
                v=json.loads(b); v['files'][0]['sha256']='0'*64; b=json.dumps(v).encode()
        elif m.name=='trusted/FREEZE_R2M1_v5.json':
            if attack=='content': b+=b' '
            if attack=='absolute': m.name='/tmp/evil'
            if attack=='traversal': m.name='trusted/../evil'
            if attack=='symlink': m.type=tarfile.SYMTYPE; m.linkname='/tmp/evil'
            if attack=='device': m.type=tarfile.CHRTYPE
            if attack=='duplicate': m.name='metadata/bundle_manifest.json'
            if attack=='excluded': m.name='trusted/rl/harness/secret.py'
        return m,b
    rewrite(src,dest,mutation)
    with pytest.raises((ValueError,KeyError)): pack.check(dest)


def test_symlink_source(bundle_root,tmp_path):
    (bundle_root/'rl/harness/extra.py').symlink_to(tmp_path/'elsewhere')
    with pytest.raises(ValueError): pack.inventory(bundle_root)


@pytest.fixture
def results(tmp_path,monkeypatch):
    # 仅替换受信任本地评测集大小，仍执行真正 HMAC 验签与汇总重算。
    root=tmp_path/'repo'; root.mkdir()
    (root/'FREEZE_R2M1_v5.json').write_text('{}')
    (root/'rl/eval_sets').mkdir(parents=True)
    monkeypatch.setattr(imp,'ROOT',root)
    from rl.harness.signing import results_key
    key=results_key(); fp='a'*16
    release=dict(release_id='fixture-release',archive_sha256='a'*64,bundle_manifest_sha256=pack.sha(b'{}'))
    (root/'rl/releases').mkdir()
    (root/'rl/releases/fixture-release.json').write_text(json.dumps(release))
    monkeypatch.setenv('R2_RELEASE_RECORD',str(root/'rl/releases/fixture-release.json'))
    source=tmp_path/'source'; source.mkdir()
    names,runs,evals=imp.required('pilot','42')
    for n in names:
        p=source/n; p.parent.mkdir(parents=True,exist_ok=True); p.write_text('test fixture\n')
    (source/'pilot-42/run_config.json').write_text(json.dumps(dict(condition='C-hi',seed=42,run_id='fixture-run',base_sha256='b'*64)))
    from rl.tests.test_reward import ledger_record
    from rl.autodl.reward.ledger_auth import seal
    reward=seal(ledger_record(),key=key)
    (source/'pilot-42/rewards.jsonl').write_text(json.dumps(reward)+'\n')
    from rl.autodl.reward.reward_fn import Ledger
    Ledger(source/'pilot-42/rewards.jsonl').seal_step()
    Ledger(source/'pilot-42/rewards.jsonl').finalize()
    from rl.autodl.audit_budget import totals, compare
    t=totals(source/'pilot-42/rewards.jsonl',key)
    (source/'budget-pilot.json').write_text(json.dumps(compare(t,t)))
    (source/'validation_curves.json').write_text(json.dumps(imp.validation_curves(source,runs,key)))
    (source/'env_versions.json').write_text(json.dumps(dict(python='fixture',platform='fixture',packages={})))
    sources=dict(freeze_sha256=pack.sha(b'{}'),harness={'rl/harness/eval.py':'h'*64},env_code={'vendor/x.c':'e'*64})
    for split,start in zip(imp.SPLITS,(10**9,2*10**9,3*10**9)):
        sample=dict(family='F-TUN',difficulty=1,seed=start,split=split)
        dataset=dict(namespace='r2m1-v5',key_kind='trusted-key',key_fingerprint=fp,split=split,samples=[sample])
        (root/'rl/eval_sets'/ (split+'.json')).write_text(json.dumps(dataset))
        config=dict(eval_set_hash=digest(dataset),key_fingerprint=fp,key_kind='trusted-key',limit_per_cell=None,options=dict(policy='openai'),sources=sources)
        mh=pack.sha(canonical(config))
        score=dict(passed=False,status='ok',evaluations=[],l3_calls=1,cost_cpu_s=0.)
        row=dict(**sample,uid=uid(sample),scores={'L3':score},format_error=True,parse_reason='fixture',generation=dict(l3_calls=0,cost_cpu_s=0.))
        row=sign(row,mh,key,None)
        summary=summarize([row]); summary.update(key_kind='trusted-key',key_fingerprint=fp,policy='openai',completed=1,expected=1,run_manifest_hash=mh,signature_chain_sha256=chain_digest([row]))
        for label in evals:  # 每个阶段写全部 split（多余文件不影响 pilot 校验；full 夹具复用 pre/test 等）
            from rl.autodl.eval_identity import expected_identity
            config['evaluation_identity'] = expected_identity(label, 42, 'b'*64, None if label=='pre' else __import__('rl.autodl.eval_identity',fromlist=['artifact_digest']).artifact_digest(source/'pilot-42/final_adapter'), 'fixture-run')
            mh = pack.sha(canonical(config))
            row = sign({k:v for k,v in row.items() if k not in ('sig', 'prev_sig', 'manifest_hash')}, mh, key, None)
            summary = summarize([row])
            summary.update(key_kind='trusted-key',key_fingerprint=fp,policy='openai',completed=1,expected=1,run_manifest_hash=mh,signature_chain_sha256=chain_digest([row]))
            directory=source/label/split; directory.mkdir(parents=True,exist_ok=True)
            for n,v in [('manifest.json',config),('summary.json',summary)]: (directory/n).write_text(json.dumps(v))
            (directory/'samples.jsonl').write_text(json.dumps(row)+'\n')
            (directory/'summary.md').write_text('test fixture\n')
    refresh(source)
    return source,key,fp


def refresh(source):
    files=imp.scan(source); files.pop('manifest.json',None)
    (source/'manifest.json').write_text(json.dumps(dict(version=1,run_id='fixture-run',mode='pilot',seed=42,files=files,release_id='fixture-release',archive_sha256='a'*64,bundle_manifest_sha256=pack.sha(b'{}'))))


def test_import_success_duplicate_and_latest_source(results,tmp_path):
    source,key,fp=results
    dest=tmp_path/'imports'
    target=imp.import_results(source,dest,key=key,fp=fp)
    assert imp.verify_results(target,key=key,fp=fp)['run_id']=='fixture-run'
    with pytest.raises(FileExistsError): imp.import_results(source,dest,key=key,fp=fp)


@pytest.mark.parametrize('attack',['missing','hash','signature','summary','truncated','condition','budget','full','symlink'])
def test_import_rejects(results,attack,tmp_path):
    source,key,fp=results
    if attack=='missing': (source/'pilot-42/train.log').unlink(); refresh(source)
    if attack=='hash': (source/'pilot-42/train.log').write_text('changed')
    if attack in ('signature','truncated'):
        p=source/'pre/dev/samples.jsonl'   # D11：pilot 模式 pre 只评 dev
        r=json.loads(p.read_text()); r['sig']='0'*64
        p.write_text(json.dumps(r) if attack=='signature' else '{'); refresh(source)
    if attack=='summary':
        p=source/'pre/dev/summary.json'; r=json.loads(p.read_text()); r['l3']['successes']=1; p.write_text(json.dumps(r)); refresh(source)
    if attack=='condition':
        p=source/'pilot-42/run_config.json'; p.write_text('{"condition":"C-lo","seed":42}'); refresh(source)
    if attack=='budget': (source/'budget-pilot.json').write_text('{}'); refresh(source)
    if attack=='full':
        p=source/'manifest.json'; m=json.loads(p.read_text()); m['mode']='full'; p.write_text(json.dumps(m))
    if attack=='symlink': (source/'link').symlink_to(tmp_path/'external')
    with pytest.raises((ValueError,KeyError)): imp.import_results(source,tmp_path/'imports',key=key,fp=fp)
    assert not (tmp_path/'imports/fixture-run').exists()


def test_collect_and_roundtrip(results,tmp_path,monkeypatch):
    from rl.autodl import collect_results as collect
    source,key,fp=results
    monkeypatch.setattr(collect.importlib.metadata,'version',lambda name:'fixture-version')
    real=imp.verify_results
    monkeypatch.setattr(collect,'verify_results',lambda path:real(path,key=key,fp=fp))
    bundle=tmp_path/'bundle_manifest.json'; bundle.write_text('{}')
    monkeypatch.setattr(collect,'BUNDLE_MANIFEST',bundle)
    target=collect.collect(source,tmp_path/'collected','fixture-run','pilot',42)
    assert real(target,key=key,fp=fp)['run_id']=='fixture-run'
    assert imp.import_results(target,tmp_path/'imported',key=key,fp=fp).name=='fixture-run'
    with pytest.raises(FileExistsError): collect.collect(source,tmp_path/'collected','fixture-run','pilot',42)
