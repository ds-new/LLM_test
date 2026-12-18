"""回传完整性与可信评测签名检查；成功后独占创建导入目录。"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'env')]
sys.dont_write_bytecode=True
from rl.harness.signing import canonical, verify, chain_digest, results_key
from rl.harness.stats import summarize
from rl.make_eval_sets import fingerprint, validate
from rl.tools.pack_autodl import safe_name, regular, sha

CONDITIONS=('C-hi','C-lo','C-mf-rand','C-mf-topk')
SPLITS=('dev','test','ood')


def read_json(path):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out: raise ValueError('重复JSON键')
            out[k]=v
        return out
    return json.loads(path.read_text(),object_pairs_hook=pairs)


def scan(root):
    files={}
    for parent, dirs, names in os.walk(root,followlinks=False):
        for name in dirs+names:
            p=Path(parent)/name
            if p.is_symlink(): raise ValueError('拒绝符号链接')
        for name in names:
            p=Path(parent)/name; n=p.relative_to(root).as_posix()
            regular(root,n)
            if not safe_name(n): raise ValueError('非法结果路径')
            files[n]=dict(size=p.stat().st_size,sha256=sha(p.read_bytes()))
    return files


SEED_CONDITIONS=('C-hi','C-lo')
MODES=('pilot','full','seeds')


def required(mode, seed):
    """返回 (必需文件集合, {运行目录: 条件}, {评测阶段: splits})。

    D11：先导判据只用 dev（pre 与 pilot-post 只评 dev）；test/ood 只在最终评测使用一次（full 模式的 pre 与各 post）。
    seeds（D13 追加种子）：C-hi/C-lo 的训练与 post 评测；不含先导与 pre（pre 的评测身份绑定训练种子）。
    """
    if mode not in MODES: raise ValueError('非法模式')
    if mode=='seeds':
        runs={c+'-'+seed:c for c in SEED_CONDITIONS}
        evals={'post-'+c+'-'+seed:SPLITS for c in SEED_CONDITIONS}
        names={'env_versions.json','validation_curves.json'}
    else:
        runs={'pilot-'+seed:'C-hi'}
        evals={'pre':('dev',),'pilot-post':('dev',)}
        names={'env_versions.json','budget-pilot.json','validation_curves.json'}
    if mode=='full':
        runs.update({c+'-'+seed:c for c in CONDITIONS})
        evals['pre']=SPLITS
        evals.update({'post-'+c+'-'+seed:SPLITS for c in CONDITIONS})
        names.update('budget-'+c+'.json' for c in ('C-mf-rand','C-mf-topk'))
    for run in runs:
        names.update(run+'/'+n for n in ('train.log','rewards.jsonl','run_config.json','final_adapter/adapter_config.json','final_adapter/adapter_model.safetensors','final_adapter/sha256.json'))
    for label,splits in evals.items():
        for split in splits:
            names.update(label+'/'+split+'/'+n for n in ('manifest.json','samples.jsonl','summary.json','summary.md'))
    return names,runs,evals


def validation_curves(root, runs, key=None, allow_incomplete=False):
    """D12：各运行目录账本的验证 L1/L3 曲线（collect 写出，import 重算比对）。"""
    from rl.autodl.audit_budget import validation_curve
    return {run: validation_curve(Path(root)/run/'rewards.jsonl', key, allow_incomplete) for run in sorted(runs)}


EVAL_SOURCE_KEYS={'freeze_sha256','harness','env_code'}


def verify_eval(directory, split, key, fp, label, seed, run_id, base_sha256, adapter_sha256):
    from rl.harness.eval import digest, uid
    config=read_json(directory/'manifest.json')
    if set(config.get('sources',{}))!=EVAL_SOURCE_KEYS:
        raise ValueError('评测来源清单不是 D10 格式（freeze_sha256/harness/env_code）')
    from rl.autodl.eval_identity import expected_identity
    identity = config.get('evaluation_identity', {})
    if identity != expected_identity(label, seed, base_sha256, adapter_sha256, run_id):
        raise ValueError('评测阶段/条件/种子绑定不符')
    expected_set=read_json(ROOT/'rl/eval_sets'/ (split+'.json'))
    validate(expected_set)
    if config['eval_set_hash']!=digest(expected_set) or config['key_fingerprint']!=fp or config['key_kind']!='trusted-key':
        raise ValueError('评测集/密钥身份不符')
    if config['limit_per_cell'] is not None or config['options']['policy']!='openai':
        raise ValueError('必须完整模型评测')
    if config['sources']['freeze_sha256']!=sha((ROOT/'FREEZE_R2M1_v5.json').read_bytes()):
        raise ValueError('评测冻结身份不符')
    return_sources=config['sources']
    mh=sha(canonical(config)); rows=[]; previous=None
    for line in (directory/'samples.jsonl').read_text().splitlines():
        # 严格解析，不调用会截断文件的续跑读入函数。
        def unique(items):
            d={}
            for k,v in items:
                if k in d: raise ValueError('重复JSON键')
                d[k]=v
            return d
        row=json.loads(line,object_pairs_hook=unique)
        verify(row,mh,key,previous); rows.append(row); previous=row['sig']
    expected={uid(r):r for r in expected_set['samples']}
    if len(rows)!=len(expected) or {r['uid'] for r in rows}!=set(expected):
        raise ValueError('评测不完整或重复')
    for r in rows:
        if any(r[k]!=v for k,v in expected[r['uid']].items()) or 'L3' not in r['scores']:
            raise ValueError('评测任务/级别不符')
    summary=read_json(directory/'summary.json')
    computed=summarize(sorted(rows,key=lambda r:r['uid']))
    computed.update(key_kind='trusted-key',key_fingerprint=fp,policy='openai',completed=len(rows),expected=len(expected),run_manifest_hash=mh,signature_chain_sha256=chain_digest(rows))
    if summary!=computed: raise ValueError('评测汇总/签名链不符')
    return return_sources


def verify_results(root, key=None, fp=None, allow_incomplete=False):
    m=read_json(root/'manifest.json')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',m['run_id']): raise ValueError('非法run_id')
    if m['mode'] not in MODES or not str(m['seed']).isdigit(): raise ValueError('非法模式/种子')
    release_id=m.get('release_id','')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',release_id): raise ValueError('缺少发布身份')
    release=read_json(ROOT/'rl/releases'/(release_id+'.json'))
    if any(m.get(k)!=release[k] for k in ('release_id','archive_sha256','bundle_manifest_sha256')):
        raise ValueError('发布记录不符')
    actual=scan(root); actual.pop('manifest.json')
    if m['files']!=actual: raise ValueError('结果哈希/成员不符')
    names,runs,evals=required(m['mode'],str(m['seed']))
    if not names<=actual.keys() or any(actual[n]['size']==0 for n in names): raise ValueError('缺少必需文件或空文件')
    if key is None:
        path=os.environ.get('R2_SECRET_PATH')
        if not path or not Path(path).is_file() or os.environ.get('R2_REQUIRE_SECRET')!='1':
            raise ValueError('必须提供已有可信密钥并设置 R2_REQUIRE_SECRET=1')
        key=results_key(); fp=fingerprint()
    incomplete=False
    adapters={}
    base_sha256=None
    from rl.autodl.eval_identity import artifact_digest
    from rl.autodl.reward.ledger_auth import read_rows, read_ledger
    for run,condition in runs.items():
        config=read_json(root/run/'run_config.json')
        if config['condition']!=condition or str(config['seed'])!=str(m['seed']): raise ValueError('条件/种子不符')
        if config.get('run_id') != m['run_id']: raise ValueError('训练运行身份不符')
        if base_sha256 is None: base_sha256=config['base_sha256']
        if config['base_sha256'] != base_sha256: raise ValueError('基座摘要不一致')
        adapters[run]=artifact_digest(root/run/'final_adapter')
        ledger_rows,complete=read_ledger(root/run/'rewards.jsonl',key,allow_incomplete)
        incomplete |= not complete
        rows=[r for r in ledger_rows if 'kind' not in r]
        if any(r['run_id']!=m['run_id'] or r['training_seed']!=int(m['seed']) for r in rows):
            raise ValueError('账本运行身份不符')
        if not rows or any(r['condition']!=('C-hi' if r.get('validation') else condition) for r in rows):
            raise ValueError('判分条件不符')
        for r in rows:
            for field in ('step','uid','level','l3_calls','cost_cpu_s','validation','infra_failure'):
                if field not in r: raise ValueError('判分账本缺字段')
    if len(set(adapters.values())) != len(adapters): raise ValueError("不同训练条件/阶段重复 adapter 摘要")
    from rl.autodl.audit_budget import totals, compare
    pairs=[] if m['mode']=='seeds' else [('pilot','pilot-'+str(m['seed']),'pilot-'+str(m['seed']))]
    if m['mode']=='full': pairs += [(c,'C-hi-'+str(m['seed']),c+'-'+str(m['seed'])) for c in ('C-mf-rand','C-mf-topk')]
    if m['mode']=='seeds':
        if not compare(totals(root/('C-hi-'+str(m['seed']))/'rewards.jsonl',key,allow_incomplete),
                       totals(root/('C-lo-'+str(m['seed']))/'rewards.jsonl',key,allow_incomplete))['comparable']:
            raise ValueError('条件步数/rollout/任务暴露量不可比')
    if read_json(root/'validation_curves.json')!=validation_curves(root,runs,key,allow_incomplete):
        raise ValueError('验证曲线与账本重算不一致')
    for label,hi,other in pairs:
        h,c=totals(root/hi/'rewards.jsonl',key,allow_incomplete),totals(root/other/'rewards.jsonl',key,allow_incomplete)
        denominator=h['train']['l3_calls']
        expected=compare(h,c)
        if not expected['comparable']: raise ValueError('条件步数/rollout/任务暴露量不可比')
        if read_json(root/('budget-'+label+'.json'))!=expected: raise ValueError('预算审计不一致')
    if m['mode']=='full':
        baseline=totals(root/('C-hi-'+str(m['seed']))/'rewards.jsonl',key,allow_incomplete)
        for condition in CONDITIONS:
            if not compare(baseline,totals(root/(condition+'-'+str(m['seed']))/'rewards.jsonl',key,allow_incomplete))['comparable']:
                raise ValueError('条件步数/rollout/任务暴露量不可比')
    versions=read_json(root/'env_versions.json')
    if not all(k in versions for k in ('python','platform','packages')): raise ValueError('缺环境版本')
    sources=set()
    for label,splits in evals.items():
        adapter = None if label=='pre' else adapters['pilot-'+str(m['seed']) if label=='pilot-post' else label.removeprefix('post-')]
        for split in splits:
            sources.add(json.dumps(verify_eval(root/label/split,split,key,fp,label,m['seed'],m['run_id'],base_sha256,adapter),sort_keys=True))
    # D10：同一回传包内所有评测必须来自同一 harness/生成器/判分器/env 代码（pre 与 post 才可比）。
    if len(sources)>1: raise ValueError('评测来源清单（harness/env 代码）在阶段之间不一致')
    return dict(m,incomplete=incomplete,eligible_for_formal_conclusions=not incomplete)


def import_results(source, destination, **kwargs):
    m=verify_results(source,**kwargs)
    destination.mkdir(parents=True,exist_ok=True)
    target=destination/m['run_id']
    # mkdir 是不覆盖门禁；失败残留保留用于排查，不删除已有数据。
    target.mkdir()
    for n in scan(source):
        p=target/n; p.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(source/n,p)
    verify_results(target,**kwargs)
    # 标记单列为导入回执，避免修改已验签传输 manifest。
    receipt=destination/(m['run_id']+'.import-status.json')
    with receipt.open('x') as stream:
        json.dump(dict(incomplete=m['incomplete'],eligible_for_formal_conclusions=m['eligible_for_formal_conclusions']),stream)
    return target


def main():
    p=argparse.ArgumentParser(); p.add_argument('source',nargs='?',type=Path)
    p.add_argument('--dest',type=Path,default=ROOT/'rl/results'); p.add_argument('--verify-latest',action='store_true')
    p.add_argument('--allow-incomplete',action='store_true',help='仅接收缺最终封印的诊断数据，不能用于正式结论')
    a=p.parse_args()
    if a.verify_latest:
        candidates=[d for d in a.dest.iterdir() if d.is_dir()]
        latest=max(candidates,key=lambda d:d.stat().st_mtime_ns)
        verify_results(latest,allow_incomplete=a.allow_incomplete); print('校验通过:',latest)
    elif a.source: print('导入通过:',import_results(a.source,a.dest,allow_incomplete=a.allow_incomplete))
    else: p.error('指定source或--verify-latest')

if __name__=='__main__': main()
