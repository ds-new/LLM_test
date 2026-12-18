import json
import shutil
import time
from pathlib import Path
import numpy as np
import pytest
from pmsm_env import PMSMEnv, simulate_dq
from pmsm_env.controller import ENV_ROOT, WORKSPACES
from pmsm_env.metrics import waveform_metrics


def call(e,name,**args):
    r,_,_=e.step({'name':name,'arguments':args})
    assert r['ok'],r
    return r

@pytest.fixture(scope='module')
def runs():
    e=PMSMEnv()
    a=call(e,'simulate_switching')
    z=call(e,'simulate_switching',deadtime_s=0)
    return e,a,z


def test_baseline_and_zero_deadtime(runs):
    e,a,z=runs
    bench=ENV_ROOT.parent
    run=json.loads((bench/'vendor/runs/latest.json').read_text())['run_id']
    old=np.genfromtxt(bench/'vendor/runs'/run/'baseline/control.csv',delimiter=',',names=True)
    mask=(old['time_s']>1.1)&(old['time_s']<=1.2)
    assert a['summary']['mean_speed_rpm']==pytest.approx(np.mean(old['speed_rpm'][mask]),abs=1e-5)
    assert a['summary']['mean_torque_nm']==pytest.approx(np.mean(old['torque_cycle_mean_nm'][mask]),abs=1e-8)
    dq=waveform_metrics(simulate_dq(voltage_limit_mode='switching_0p94'),1.1,1.2)
    # ADC/CMP/编码器量化、分频速度环和开关纹波仍存在；预留 1 rpm、0.05 Nm 工况模型差异。
    assert z['summary']['mean_speed_rpm']==pytest.approx(dq['mean_speed_rpm'],abs=1)
    assert z['summary']['mean_torque_nm']==pytest.approx(dq['mean_torque_nm'],abs=.05)
    assert abs(z['summary']['mean_speed_rpm']-dq['mean_speed_rpm']) < .05*abs(a['summary']['mean_speed_rpm']-dq['mean_speed_rpm'])
    for r in (a,z):
        assert r['summary']['shoot_through_count']==0
        assert abs(r['summary']['energy_residual_j'])/abs(r['summary']['input_energy_j'])<1e-5
        m=call(e,'read_waveform_metrics',result_id=r['result_id'],start_s=1.1,end_s=1.2)['metrics']
        assert m['mean_torque_nm']==r['summary']['mean_torque_nm']
        assert m['voltage_saturation_fraction']==r['summary']['voltage_saturation_fraction']
    report={'default':a['summary'],'zero_deadtime':z['summary'],'dq_0p94':dq}
    (ENV_ROOT/'m1-02-validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report))


def test_determinism_and_parameters(runs):
    e,a,_=runs
    b=call(e,'simulate_switching')
    assert a['summary']==b['summary'] and a['metadata']==b['metadata']
    assert b['build']['cache_hit']
    assert (ENV_ROOT.parent/a['artifacts']/'control.csv').read_bytes()==(ENV_ROOT.parent/b['artifacts']/'control.csv').read_bytes()
    r=call(e,'simulate_switching',duration_s=.01,target_speed_rpm=-100,ramp_s=.002,load_torque_nm=-1,load_time_s=.003,vdc_v=350,max_step_s=1e-6,gains={'kp_d_v_per_a':2})
    series=e.results[r['result_id']]['series']
    assert series['speed_reference_rpm'][-1]==-100 and series['load_nm'][-1]==-1
    assert r['summary']['mean_speed_rpm'] is None


def test_controller_and_mutation():
    e=PMSMEnv();source=call(e,'get_controller_source'); root=ENV_ROOT.parent/source['workspace_path']
    try:
        r=call(e,'compile_and_test_controller')
        assert r['passed'],r
        assert all(v==0 for v in r['regression_deltas'].values())
        assert e.compiles==1 and e.simulations==2 and e.simulation_wall_s>0
        p=root/'pmsm_control.h'
        p.write_text(p.read_text().replace('gate[1]=(t>=fall+dead && t<rise)?1.:0.;','gate[1]=gate[0];'))
        bad=call(e,'compile_and_test_controller',workspace_path=source['workspace_path'])
        assert not bad['passed'] and any(not t['passed'] for t in bad['tests'])
        p.write_text('syntax error')
        broken=call(e,'compile_and_test_controller')
        assert broken['compile_errors'] and len(broken['compile_errors'])<=4000
        old=e.episode_id; e.reset();new=call(e,'get_controller_source')
        assert e.episode_id!=old and new['workspace_path']!=source['workspace_path']
        shutil.rmtree(WORKSPACES/e.episode_id)
    finally:
        shutil.rmtree(root)


def test_escape_and_budget():
    e=PMSMEnv(); s=call(e,'get_controller_source');root=ENV_ROOT.parent/s['workspace_path']
    try:
        for path in ('../vendor','/tmp',str(root/'..')):
            r=e.step({'name':'compile_and_test_controller','arguments':{'workspace_path':path}})[0]
            assert not r['ok']
        (root/'pmsm_control.h').unlink();(root/'pmsm_control.h').symlink_to('/tmp/no-controller.h')
        assert not e.step({'name':'compile_and_test_controller','arguments':{}})[0]['ok']
    finally: shutil.rmtree(root)
    e.reset({'budget':{'max_compiles':0,'max_simulations':0}})
    for name in ('compile_and_test_controller','simulate_switching'):
        assert e.step({'name':name,'arguments':{}})[0]['error']['code']=='budget_exceeded'
    assert e.compiles==0 and e.simulations==0
    e.reset({'budget':{'max_simulations':1}});s=call(e,'get_controller_source')
    try:
        r=call(e,'compile_and_test_controller'); assert not r['passed'] and e.simulations==1
    finally: shutil.rmtree(WORKSPACES/e.episode_id)

@pytest.mark.parametrize('args',[{'deadtime_s':1.1e-6},{'duration_s':.00021},{'vdc_v':601},{'max_step_s':0},{'gains':{'bad':3}}])
def test_invalid_switching(args):
    assert not PMSMEnv().step({'name':'simulate_switching','arguments':args})[0]['ok']

@pytest.mark.perf
def test_switching_perf():
    e=PMSMEnv();start=time.perf_counter();a=call(e,'simulate_switching');first=time.perf_counter()-start
    key=a['build']['key'];cache=ENV_ROOT.parent/'vendor/pmsm_m1/cache'/key/'native_sim';stamp=cache.stat().st_mtime_ns
    start=time.perf_counter();b=call(e,'simulate_switching');second=time.perf_counter()-start
    assert b['build']['cache_hit'] and cache.stat().st_mtime_ns==stamp
    print(f'沙箱 switching first={first:.6f} s cached={second:.6f} s')
    assert first<5 and second<5


def test_timeout_and_failed_simulation_accounting(monkeypatch):
    import subprocess
    import pmsm_env.switching as switching
    def timeout(*args,**kwargs):
        raise subprocess.TimeoutExpired(args[0],kwargs['timeout'])
    monkeypatch.setattr(switching,'command',lambda *a,**k: (_ for _ in ()).throw(ValueError('命令超时')))
    with pytest.raises(ValueError,match='超时'):
        switching.command(['clang'],timeout=.001)
    e=PMSMEnv()
    r=e.step({'name':'simulate_switching','arguments':{}})[0]
    assert not r['ok'] and e.simulations==1 and e.simulation_wall_s>0
    assert not e.results


def test_external_include_rejected():
    e=PMSMEnv();s=call(e,'get_controller_source');root=ENV_ROOT.parent/s['workspace_path']
    try:
        p=root/'pmsm_control.h';p.write_text('#include "/tmp/external.h"\n')
        r=e.step({'name':'compile_and_test_controller','arguments':{}})[0]
        assert not r.get('passed',False) and r.get('compile_errors')
        assert not e.step({'name':'compile_and_test_controller','arguments':{'suite':'hidden'}})[0]['ok']
    finally: shutil.rmtree(root)
