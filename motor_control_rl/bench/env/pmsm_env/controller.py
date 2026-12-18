"""Episode 控制头工作区与公开测试；不提供隐藏判卷实现。"""
import os
from pathlib import Path
import tempfile
from .snapshot import snapshot
from .execution import command
import shutil
import sys
import uuid
import xml.etree.ElementTree as ET
from .switching import INCLUDE, REFERENCE, M1, DEFAULTS, build

ENV_ROOT=Path(__file__).resolve().parents[1]
WORKSPACES=ENV_ROOT/'workspaces'
HEADERS=('pmsm_control.h','pmsm_isr_adapter.h')
HIDDEN_SUITE_HANDLER=None  # 仅供 M3 在独立进程注入；公开 Schema 不开放 hidden

def get_source(env,args):
    root=WORKSPACES/env.episode_id
    if WORKSPACES.is_symlink() or root.is_symlink(): raise ValueError('工作区不允许符号链接')
    if not root.exists():
        if env._workspace_initialized: raise ValueError('候选工作区缺失，禁止恢复参考源码')
        root.mkdir(parents=True)
        for name in HEADERS:
            if env.task.get('initial_controller_source') is not None: (root/name).write_text(env.task['initial_controller_source'][name])
            else: shutil.copy2(INCLUDE/name,root/name)
        shutil.copy2(REFERENCE/'tools/c_api.c',root/'c_api.c')
        p=root/'c_api.c';p.write_text(p.read_text().replace('../PMSMDrive/Resources/Include/',''))
    env._workspace_initialized=True
    checked_headers(env,str(root))
    source={name:(root/name).read_text() for name in HEADERS}
    return {'episode_id':env.episode_id,'workspace_path':str(root.relative_to(ENV_ROOT.parent)),
            'controller_source':source,'candidate_hash':source_hash(source),'files':list(HEADERS)+['c_api.c'],'editable_files':list(HEADERS)}

def checked_headers(env,path):
    root=WORKSPACES/env.episode_id
    candidate=ENV_ROOT.parent/path if not Path(path).is_absolute() else Path(path)
    if candidate.absolute()!=root.absolute() or root.is_symlink() or WORKSPACES.is_symlink():
        raise ValueError('只接受当前 episode 工作区目录；拒绝路径逃逸')
    if root.resolve().parent!=WORKSPACES.resolve(): raise ValueError('工作区路径逃逸')
    for p in root.rglob('*'):
        if p.is_symlink(): raise ValueError('工作区不允许符号链接')
        if p.is_file() and p.stat().st_nlink!=1: raise ValueError('工作区不允许多重硬链接')
    return root

def compile_controller(env,args):
    if env.trust_mode!='trusted': raise ValueError('untrusted 模式拒绝执行候选代码：需要隔离执行器')
    if 'controller_source' in args: update_source(env,args['controller_source'])
    elif not (WORKSPACES/env.episode_id).exists(): get_source(env,{})
    path=args.get('workspace_path',str((WORKSPACES/env.episode_id).relative_to(ENV_ROOT.parent)))
    root=checked_headers(env,path)
    with tempfile.TemporaryDirectory(prefix='pmsm-call-') as call:
        with snapshot(root) as frozen:
            target=Path(call)/'source';shutil.copytree(frozen,target)
            digest=source_hash({n:(target/n).read_text() for n in HEADERS})
            result=_compile_controller(env,args,target)
            env._compiled_hash=digest
            return {**result,'candidate_hash':digest}

def _compile_controller(env,args,root):
    # M3 可在独立校验器注册 hidden handler；本环境不加载隐藏资产。
    if args.get('suite','public')!='public': raise ValueError('仅开放 public suite')
    path=args.get('workspace_path',str((WORKSPACES/env.episode_id).relative_to(ENV_ROOT.parent)))
    report_dir=ENV_ROOT/'results'/env.episode_id/('compile-'+uuid.uuid4().hex)
    report_dir.mkdir(parents=True)
    tests=[]
    try:
        lib,hit=build(DEFAULTS,root,library=True)
    except ValueError as exc:
        return {'passed':False,'tests':[],'compile_errors':str(exc)[-4000:],'regression_deltas':None}
    import subprocess
    report=report_dir/'public.xml'
    public=lib.parent/'public_tests';shutil.copytree(M1/'public_tests',public)
    shutil.copy2(lib,public/'controller.dylib')
    shutil.copy2(M1/'configuration.json',lib.parent/'configuration.json')
    try:
        proc=command([sys.executable,'-m','pytest','-q',str(public),'-p','no:cacheprovider','--junitxml',str(report)],
            timeout=30,cwd=lib.parent,check=False)
        if report.exists():
            for case in ET.parse(report).iter('testcase'):
                problem=next((x for x in case if x.tag in ('failure','error','skipped')),None)
                tests.append({'name':case.attrib['name'],'passed':problem is None,
                    'message':'通过' if problem is None else problem.attrib.get('message','失败')[:500]})
        if proc.returncode and not any(not t['passed'] for t in tests):
            tests.append({'name':'public_runner','passed':False,'message':(proc.stderr+proc.stdout)[-1000:]})
    except ValueError:
        tests.append({'name':'public_runner','passed':False,'message':'超过 30 s 上限'})
    deltas=None
    regression=None
    try:
        reference=env.run_switching(report_dir/'reference')
        candidate=env.run_switching(report_dir/'candidate',headers=root)
        regression={'reference':reference['summary'],'candidate':candidate['summary']}
        keys=('mean_speed_rpm','mean_torque_nm','energy_residual_j','shoot_through_count')
        deltas={k:candidate['summary'][k]-reference['summary'][k] for k in keys}
        # 同一模型回归预算：仅允许 CSV 舍入级差异；用于公开反馈，不是任务判卷。
        tolerances={'mean_speed_rpm':1e-5,'mean_torque_nm':1e-8,'energy_residual_j':1e-6,'shoot_through_count':0}
        energy=candidate['summary']
        tests.append({'name':'regression_energy_closure','passed':abs(energy['energy_residual_j'])<=1e-5*max(1.,abs(energy['input_energy_j'])),
            'message':'RK4 能量残差预算：输入能量的 1e-5（最低分母 1 J）'})
        for k in keys:
            ok=abs(deltas[k])<=tolerances[k]
            if k=='shoot_through_count': ok=ok and candidate['summary'][k]==0
            tests.append({'name':'regression_'+k,'passed':ok,'message':f'候选-参考={deltas[k]:.12g}；容差={tolerances[k]}'} )
    except ValueError as exc:
        tests.append({'name':'closed_loop_regression','passed':False,'message':str(exc)[-1000:]})
    result={'passed':bool(tests) and all(t['passed'] for t in tests),'tests':tests,
        'compile_errors':'','regression_deltas':deltas,'regression':regression,'build':{'cache_hit':hit},
        'artifacts':str(report_dir.relative_to(ENV_ROOT.parent))}
    (report_dir/'report.json').write_text(__import__('json').dumps(result,ensure_ascii=False,indent=2))
    return result


def source_hash(source):
    import hashlib,json
    return hashlib.sha256(json.dumps(source,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def update_source(env,source):
    """锁内整组提交；失败恢复旧工作区，不恢复参考源码。"""
    from .schema import validate,SOURCE_SCHEMA
    validate(source,SOURCE_SCHEMA)
    get_source(env,{})
    root=checked_headers(env,str(WORKSPACES/env.episode_id))
    staged=WORKSPACES/(env.episode_id+'-stage-'+uuid.uuid4().hex)
    backup=WORKSPACES/(env.episode_id+'-old-'+uuid.uuid4().hex)
    try:
        shutil.copytree(root,staged)
        for name in HEADERS: (staged/name).write_text(source[name])
        os.replace(root,backup)
        try: os.replace(staged,root)
        except BaseException:
            os.replace(backup,root)
            raise
    finally:
        if staged.exists(): shutil.rmtree(staged)
        if backup.exists(): shutil.rmtree(backup)
    env._candidate_active=True
