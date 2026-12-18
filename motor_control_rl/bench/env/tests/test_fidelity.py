import json
import pytest
from fidelity import evaluate

@pytest.mark.parametrize('submission', [{'code':'x'}, {'id_reference_a':'1+1'}, {'id_reference_a':float('nan')}, {'id_reference_a':201}, {'gains':{'kp_d_v_per_a':True}}, {'gains':{'kp_d_v_per_a':-1}}])
@pytest.mark.parametrize('level', ['L0','L1','L2','L3'])
def test_invalid(submission, level):
    with pytest.raises(ValueError): evaluate(None, {}, submission, level, strict=True)

@pytest.mark.parametrize('level', ['L0','L1','L2','L3'])
def test_deterministic(level):
    a=evaluate(None, {'duration_s':.02}, {}, level)
    b=evaluate(None, {'duration_s':.02}, {}, level)
    assert a['metrics']==b['metrics']
    json.dumps(a, allow_nan=False)

def test_l2_matches_existing():
    from pmsm_env.metrics import waveform_metrics
    from pmsm_env.dq_model import simulate_dq
    expected=waveform_metrics(simulate_dq(voltage_limit_mode='switching_0p94'),1.1,1.2,error_band_rpm=30)
    assert evaluate(None,{}, {},'L2')['metrics']==expected

def test_l3_matches_existing(tmp_path):
    from pmsm_env.metrics import waveform_metrics
    from pmsm_env.switching import simulate_switching
    from pmsm_env.params import VENDOR
    import tempfile
    with tempfile.TemporaryDirectory(dir=VENDOR) as tmp:
        expected=waveform_metrics(simulate_switching(tmp+'/run'),1.1,1.2,error_band_rpm=30)
    assert evaluate(None,{}, {},'L3')['metrics']==expected

@pytest.mark.parametrize('scenario',[{'vdc_v':601},{'duration_s':.00025},{'gains':{}},{'speed_reference':{'kind':'step','final':900}}])
def test_scenario_rejection(scenario):
    with pytest.raises(ValueError): evaluate(None,scenario,{},'L0',strict=True)

def test_current_reference_and_plant():
    a=evaluate({'rs_ohm':.14},{'duration_s':.03,'iq_reference_limit_a':12},{'id_reference_a':-2},'L3')
    b=evaluate({'rs_ohm':.14},{'duration_s':.03,'iq_reference_limit_a':12},{'id_reference_a':-2},'L3')
    assert a['metrics']==b['metrics'] and b['cache_hit']

@pytest.mark.parametrize('plant',[{}, {'rs_ohm':0}, {'rs_ohm':float('inf')}, {'pole_pairs':5}, {'code':'x'}])
def test_bad_plant(plant):
    with pytest.raises(ValueError): evaluate(plant,{}, {},'L0',strict=True)

def test_l0_physics_and_nulls():
    from pmsm_env.params import load_params
    import math
    m,_=load_params()
    r=evaluate(None,{'target_speed_rpm':600,'load_torque_nm':3},{},'L0')
    assert r['metrics']['mean_torque_nm']==pytest.approx(3+m.friction_nm_per_rad_s*600*math.pi/30)
    assert r['metrics']['settling_time_s'] is None
    assert not evaluate(None,{}, {},'L0')['metadata']['steady_state_feasible']

def test_curve_alias():
    a=evaluate(None,{'target_speed_rpm':600,'ramp_s':.1,'load_torque_nm':3,'load_time_s':.2},{},'L0')
    b=evaluate(None,{'speed_reference':{'kind':'ramp','final':600,'ramp_s':.1},'load_torque':{'kind':'step','final':3,'start_s':.2}},{},'L0')
    assert a['metrics']==b['metrics']


def _parallel_evaluate(args):
    cache,gain=args
    from pathlib import Path
    from fidelity import native
    native.CACHE_ROOT=Path(cache)
    return evaluate(None,{'duration_s':.02},{'gains':{'kp_d_v_per_a':gain}},'L3')

@pytest.mark.parametrize('mixed',[False,True])
def test_process_cache_cold_and_hot(tmp_path,mixed):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    args=[(str(tmp_path/'cache'),2.+(i%3 if mixed else 0)) for i in range(6)]
    with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
        cold=list(pool.map(_parallel_evaluate,args))
        hot=list(pool.map(_parallel_evaluate,args))
    for i,(a,b) in enumerate(zip(cold,hot)):
        assert a['status']==b['status']=='ok'
        assert b['cache_hit'] and not b['compiled']
        assert a['metrics']==b['metrics']
        for j in range(6):
            if args[i]==args[j]: assert a['metrics']==cold[j]['metrics']
    assert sum(r['compiled'] for r in cold)==(3 if mixed else 1)

@pytest.mark.parametrize('level',['L0','L1','L2','L3'])
def test_rejection_contract(level):
    r=evaluate(None,{}, {'id_reference_a':float('nan')},level)
    assert r['status']=='rejected_input' and r['metrics'] is None
    assert not r['l3_call'] and not r['compiled']
    json.dumps(r,allow_nan=False)

@pytest.mark.parametrize('level',['L1','L2','L3'])
@pytest.mark.parametrize('return_series',[None,['id_a','iq_a','speed_rpm']])
def test_physical_failure_contract(level,return_series):
    from pmsm_env.schema import SIM_SCHEMA
    gains={k:v['maximum'] for k,v in SIM_SCHEMA['properties']['gains']['properties'].items()}
    r=evaluate(None,{'target_speed_rpm':900,'load_torque_nm':8},{'gains':gains},level,return_series=return_series)
    assert r['status']=='physical_failure',r
    assert r['metrics'] is None and r['cpu_s']>0 and r['wall_s']>0
    assert r['l3_call']==(level=='L3')
    if return_series is not None: assert r['series'] is None
    with pytest.raises(ValueError): evaluate(None,{}, {'gains':gains},level,strict=True)

def test_infra_failure_contract(monkeypatch):
    import fidelity
    def fail(*args,**kwargs): raise OSError('模拟基础设施故障')
    monkeypatch.setattr(fidelity,'simulate_switching',fail)
    r=evaluate(None,{}, {},'L3')
    assert r['status']=='infra_failure' and r['l3_call'] and r['metrics'] is None
    assert r['wall_s']>0 and r['cpu_s']>0


def test_immutable_measurement_runs(tmp_path,monkeypatch):
    from fidelity import report
    monkeypatch.setattr(report,'ROOT',tmp_path)
    old=b'{"cost":{"historical":true}}\n'
    (tmp_path/'ladder_results.json').write_bytes(old)
    a=tmp_path/'runs'/'a';a.mkdir(parents=True)
    report.save('test',{'value':1},run=a)
    original=(a/'results.json').read_bytes()
    b=tmp_path/'runs'/'b';b.mkdir()
    report.save('test',{'value':2},run=b)
    assert (a/'results.json').read_bytes()==original
    assert (tmp_path/'runs/legacy_before_R2_M0_05/ladder_results.json').read_bytes()==old
    assert json.loads((tmp_path/'ladder_results.json').read_text())['latest']['test']=='runs/b'
    with pytest.raises(FileExistsError): report.save('test',{},run=a)


def test_cache_retry_cleanup(tmp_path,monkeypatch):
    from fidelity import native
    monkeypatch.setattr(native,'CACHE_ROOT',tmp_path/'cache')
    original=native.command;attempts=[]
    def transient(argv,*args,**kwargs):
        if '-o' in argv:
            attempts.append(argv)
            if len(attempts)==1: raise OSError('模拟暂态编译I/O故障')
        return original(argv,*args,**kwargs)
    monkeypatch.setattr(native,'command',transient)
    r=evaluate(None,{'duration_s':.02},{},'L3')
    assert r['status']=='ok' and r['compiled'] and len(attempts)==2
    assert all(len(p.name)==64 for p in native.CACHE_ROOT.iterdir() if p.is_dir())


def test_cache_retry_bounded(tmp_path,monkeypatch):
    from fidelity import native
    monkeypatch.setattr(native,'CACHE_ROOT',tmp_path/'cache')
    original=native.command;attempts=[]
    def broken(argv,*args,**kwargs):
        if '-o' in argv:
            attempts.append(argv);raise OSError('模拟持续编译I/O故障')
        return original(argv,*args,**kwargs)
    monkeypatch.setattr(native,'command',broken)
    r=evaluate(None,{'duration_s':.02},{},'L3')
    assert r['status']=='infra_failure' and r['l3_call'] and len(attempts)==2
    assert not r['compiled'] and r['cpu_s']>0
    assert not any(p.is_dir() for p in native.CACHE_ROOT.iterdir())


def test_infra_failure_after_compile_keeps_cost(tmp_path,monkeypatch):
    from fidelity import native
    monkeypatch.setattr(native,'CACHE_ROOT',tmp_path/'cache')
    original=native.command
    def broken(argv,*args,**kwargs):
        if str(argv[0]).endswith('/native_sim'):raise OSError('模拟运行基础设施故障')
        return original(argv,*args,**kwargs)
    monkeypatch.setattr(native,'command',broken)
    r=evaluate(None,{'duration_s':.02},{},'L3')
    assert r['status']=='infra_failure' and r['l3_call'] and r['compiled']
    assert r['metrics'] is None and r['cpu_s']>0 and r['wall_s']>0
