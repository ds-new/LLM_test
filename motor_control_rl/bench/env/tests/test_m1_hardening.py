"""独立回归：不加载红队或隐藏样本。"""
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import uuid
import pytest
from pmsm_env import PMSMEnv
from pmsm_env import controller as c, switching as s, tools as t
from pmsm_env.execution import command, deadline
from pmsm_env.snapshot import snapshot

def call(e,name,**args):
    if name=='simulate_dq': args.setdefault('voltage_limit_mode','avg_sqrt3')
    return e.step({'name':name,'arguments':args})[0]

@pytest.fixture
def workspace(tmp_path,monkeypatch):
    # artifacts must stay under bench for the public relative-path contract
    root=c.ENV_ROOT/'hardening-tests'/uuid.uuid4().hex
    root.mkdir(parents=True)
    monkeypatch.setattr(c,'WORKSPACES',root)
    e=PMSMEnv(); r=call(e,'get_controller_source'); assert r['ok']
    yield e,root/e.episode_id
    shutil.rmtree(root)

def test_trust_mode_rejects_before_build(monkeypatch):
    monkeypatch.setattr(c,'build',lambda *a,**k: pytest.fail('untrusted reached compiler'))
    r=call(PMSMEnv(trust_mode='untrusted'),'compile_and_test_controller')
    assert not r['ok'] and '隔离执行器' in r['error']['message']

@pytest.mark.parametrize('kind',['symlink','hardlink','digraph','macro'])
def test_compiler_dependency_and_links(workspace,tmp_path,kind):
    e,w=workspace; h=w/'pmsm_control.h'; outside=tmp_path/'outside.h';outside.write_text(h.read_text())
    if kind in ('symlink','hardlink'):
        h.unlink()
        if kind=='symlink': h.symlink_to(outside)
        else: os.link(outside,h)
    else:
        h.write_text(f'%:include "{outside}"\n' if kind=='digraph' else f'#define HEADER "{outside}"\n#include HEADER\n')
    r=call(e,'compile_and_test_controller')
    assert not r.get('passed',False)
    assert not r['ok'] or '依赖' in r['compile_errors']

def test_snapshot_is_independent_readonly(workspace):
    _,w=workspace
    with snapshot(w) as snap:
        old=(snap/'pmsm_control.h').read_bytes()
        (w/'pmsm_control.h').write_text('changed')
        assert (snap/'pmsm_control.h').read_bytes()==old
        assert (snap/'pmsm_control.h').stat().st_mode & 0o222 == 0

def test_cache_corruption_rebuild(tmp_path,monkeypatch):
    root=c.ENV_ROOT/'hardening-cache'/uuid.uuid4().hex
    shutil.copytree(s.M1/'tools',root/'tools');shutil.copy2(s.M1/'configuration.json',root/'configuration.json')
    monkeypatch.setattr(s,'M1',root)
    try:
        config={**s.DEFAULTS,'duration_s':.001}
        exe,_=s.build(config); exe.write_text('corrupt')
        rebuilt,hit=s.build(config)
        assert not hit and rebuilt.read_bytes()!=b'corrupt'
        assert s.build(config)[1]
        (rebuilt.parent/'sha256.json').write_text('{}')
        assert not s.build(config)[1]
    finally: shutil.rmtree(root)

def test_lifecycle_serialization_and_unique_ids(monkeypatch):
    e=PMSMEnv(); entered=threading.Event();release=threading.Event();real=t.simulate_dq
    def held(**kw): entered.set();assert release.wait(3);return real(**kw)
    monkeypatch.setattr(t,'simulate_dq',held)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        first=pool.submit(call,e,'simulate_dq',duration_s=.001)
        assert entered.wait(2)
        reset=pool.submit(e.reset); time.sleep(.02);assert not reset.done()
        release.set();assert first.result()['ok'];assert reset.result()['ok']
    assert not e.results and e.simulations==0
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results=list(pool.map(lambda _:call(e,'simulate_dq',duration_s=.001),range(2)))
    assert len({r['result_id'] for r in results})==2 and len(e.results)==2
    for r in results: uuid.UUID(r['result_id'][3:])
    old=e.episode_id;e.reset()
    with pytest.raises(ValueError,match='过期'): e.register(old,{},'dq')
    assert not e.results

def test_atomic_count_budget():
    e=PMSMEnv();e.reset({'budget':{'max_simulations':1}})
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results=list(pool.map(lambda _:call(e,'simulate_dq',duration_s=.001),range(2)))
    assert sum(r['ok'] for r in results)==1 and e.simulations==1

@pytest.mark.parametrize('name',['simulate_dq','simulate_switching','compile_and_test_controller'])
def test_preemptive_budget(name,workspace):
    e,_=workspace;e.budget['max_simulation_wall_s']=.000001;e.budget['max_compile_wall_s']=.000001
    start=time.monotonic();r=call(e,name)
    assert not r['ok'] or not r.get('passed',True)
    assert time.monotonic()-start<.5 and not e.results

def test_executor_whitelist_output_timeout_and_group(tmp_path,monkeypatch):
    monkeypatch.setenv('SENSITIVE_TEST_VALUE','secret')
    r=command([sys.executable,'-c','import os,json;print(json.dumps(dict(os.environ)))'])
    variables=json.loads(r.stdout)
    assert 'SENSITIVE_TEST_VALUE' not in variables and 'PMSM_CONTROLLER_LIBRARY' not in variables
    assert variables['HOME']!=os.environ['HOME']
    with pytest.raises(ValueError,match='输出'): command([sys.executable,'-c','print("x"*100000)'],max_output_bytes=1024)
    marker=tmp_path/'child'
    code=f'import subprocess,time,sys;subprocess.Popen([sys.executable,"-c",{("import time;from pathlib import Path;time.sleep(.5);Path("+repr(str(marker))+").write_text(\"bad\")")!r}]);time.sleep(10)'
    with pytest.raises(ValueError,match='超时'): command([sys.executable,'-c',code],timeout=.15)
    time.sleep(.6);assert not marker.exists()

def test_task_observation_and_initial_source(workspace):
    e,_=workspace
    e.reset({'hide_machine_params':True,'initial_controller_source':{'pmsm_control.h':'/* BUG */','pmsm_isr_adapter.h':'/* ADAPTER */'},'tool_profile':['get_controller_source','get_machine_params','simulate_dq']})
    r=call(e,'get_controller_source');path=c.ENV_ROOT.parent/r['workspace_path']
    assert (path/'pmsm_control.h').read_text()=='/* BUG */'
    assert (path/'pmsm_isr_adapter.h').read_text()=='/* ADAPTER */'
    assert 'machine' not in call(e,'get_machine_params')
    r=call(e,'simulate_dq',duration_s=.001)
    assert 'machine' not in r['metadata'] and 'gains' not in r['metadata']
    assert call(e,'compile_and_test_controller')['error']['code']=='tool_disabled'
    assert '/Users/' not in e.sanitize('/Users/test/private/header.h:12: error')

def test_candidate_build_cleanup_and_uniform_loading(workspace,monkeypatch):
    e,w=workspace
    header=w/'pmsm_control.h'
    # 旧专用环境变量存在时主动破坏接口；两种运行方式都必须看不到该变量。
    source=header.read_text().rsplit('#endif',1)[0].replace('static inline void pmsm_control_step(', 'static inline void original_control_step(')
    source+='\nextern char *getenv(const char*);\nvoid pmsm_control_step(const double*u,const double*p,const double*s,double*n,double*y){original_control_step(u,p,s,n,y);if(getenv("PMSM_CONTROLLER_LIBRARY"))y[0]=99;}\n#endif\n'
    header.write_text(source)
    monkeypatch.setenv('PMSM_CONTROLLER_LIBRARY','test-marker')
    paths=[];real=c.build
    def tracked(*a,**kw):
        lib,hit=real(*a,**kw);paths.append(lib);return lib,hit
    monkeypatch.setattr(c,'build',tracked)
    report=call(e,'compile_and_test_controller')
    assert report['ok'] and report['passed'],report
    assert paths and all(not p.exists() for p in paths)
    assert all('cache' not in p.parts for p in paths)

def test_child_rlimits():
    result=command([sys.executable,'-c','import resource,json;print(json.dumps({k:resource.getrlimit(getattr(resource,k))[0] for k in ["RLIMIT_CPU","RLIMIT_FSIZE","RLIMIT_NOFILE","RLIMIT_CORE"]}))'])
    limits=json.loads(result.stdout)
    assert limits['RLIMIT_CPU']<=30 and limits['RLIMIT_FSIZE']<=128*1024*1024
    assert limits['RLIMIT_NOFILE']<=256 and limits['RLIMIT_CORE']==0

def test_timeout_after_child_closes_pipes():
    with pytest.raises(ValueError,match='超时'):
        command([sys.executable,'-c','import os,time;os.close(1);os.close(2);time.sleep(10)'],timeout=.1)
