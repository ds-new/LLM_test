import json
import time
from pathlib import Path
import numpy as np
import pytest
from pmsm_env import PMSMEnv, simulate_dq
from pmsm_env import metrics
from pmsm_env.tools import REGISTRY

BENCH = Path(__file__).resolve().parents[2]

@pytest.fixture(scope='module')
def baseline():
    return simulate_dq(voltage_limit_mode='avg_sqrt3',)

def test_average_crosscheck_and_energy(baseline):
    pointer=json.loads((BENCH/'vendor/runs/latest.json').read_text())
    old=np.genfromtxt(BENCH/'vendor/runs'/pointer['run_id']/'m0-time-history.csv',delimiter=',',names=True)
    for col in ('speed_rpm','electromagnetic_torque_nm'):
        actual=metrics.window_mean(baseline['series']['time_s'],baseline['series'][col],1.1,1.2)
        reference=float(np.mean(old[col][(old['time_s']>1.1)&(old['time_s']<=1.2)]))
        assert actual==pytest.approx(reference,abs=1e-8) # 同模型，仅浮点运算次序与CSV舍入
    e=baseline['metadata']['energy']
    assert abs(e['energy_residual_j'])/abs(e['input_energy_j'])<1e-5 # RK4 数值积分预算

def test_switching_crosscheck():
    r=simulate_dq(voltage_limit_mode='switching_0p94')
    pointer=json.loads((BENCH/'vendor/runs/latest.json').read_text())
    old=np.genfromtxt(BENCH/'vendor/runs'/pointer['run_id']/'baseline/control.csv',delimiter=',',names=True)
    t=r['series']['time_s']; mask=(old['time_s']>1.1)&(old['time_s']<=1.2)
    speed=metrics.window_mean(t,r['series']['speed_rpm'],1.1,1.2)
    torque=metrics.window_mean(t,r['series']['electromagnetic_torque_nm'],1.1,1.2)
    # 死区占PWM周期1%，电压误差为数V；弱磁边界速度敏感。5%速度/2%转矩为模型差异预算。
    assert speed==pytest.approx(float(np.mean(old['speed_rpm'][mask])),rel=.05)
    assert torque==pytest.approx(float(np.mean(old['torque_cycle_mean_nm'][mask])),rel=.02)
    print(json.dumps({'dq_speed_rpm':speed,'dq_torque_nm':torque,'c_speed_rpm':float(np.mean(old['speed_rpm'][mask])),'c_torque_nm':float(np.mean(old['torque_cycle_mean_nm'][mask]))}))

def test_determinism(baseline):
    other=simulate_dq(voltage_limit_mode='avg_sqrt3',)
    assert baseline['metadata']==other['metadata']
    for k in baseline['series']:
        np.testing.assert_array_equal(baseline['series'][k],other['series'][k])

def test_metrics():
    t=np.linspace(0,10,10001); y=1-np.exp(-t)
    assert metrics.rise_time(t,y,0,1)==pytest.approx(np.log(9),abs=.002)
    assert metrics.settling_time(t,y,1,.02)==pytest.approx(-np.log(.02),abs=.002)
    assert metrics.overshoot(y,0,1)==0
    z=.2; y2=1-np.exp(-z*t)* (np.cos(np.sqrt(1-z*z)*t)+z/np.sqrt(1-z*z)*np.sin(np.sqrt(1-z*z)*t))
    assert metrics.overshoot(y2,0,1)==pytest.approx(100*np.exp(-np.pi*z/np.sqrt(1-z*z)),abs=.001)
    assert metrics.window_mean([0,1,3],[0,1,3],0,3)==2
    assert metrics.window_mean([0,1,3],[0,1,3],0,3,method='time_weighted')==1.5
    assert metrics.rmse([1,2],[0,0])==pytest.approx(np.sqrt(2.5))
    assert metrics.steady_state_error([0,1,2],[0,2,4],5,0,2)==2
    assert metrics.peak_current([3,0],[4,2])==5
    assert metrics.saturation_fraction([0,1,2],[0,1,1])==.5
    assert metrics.settling_time([0,1],[0,0],1,.02) is None

@pytest.mark.parametrize('args',[{'duration_s':-1},{'vdc_v':float('nan')},{'vdc_v':2000},{'substeps':True},{'bogus':2},{'duration_s':.10001}])
def test_invalid(args):
    obs,done,info=PMSMEnv().step({'name':'simulate_dq','arguments':args})
    assert not obs['ok'] and not done
    json.dumps(obs,allow_nan=False)

def test_env():
    e=PMSMEnv(); initial=e.reset({'description':'测试','budget':{'max_tool_calls':8,'max_simulations':1,'max_simulation_wall_s':20}})
    assert len(initial['tools'])==8
    obs,_,_=e.step({'name':'simulate_dq','arguments':{'voltage_limit_mode':'avg_sqrt3','duration_s':.01}})
    assert obs['ok'] and 'series' not in obs
    rid=obs['result_id']
    obs,_,_=e.step({'name':'read_waveform_metrics','arguments':{'result_id':rid,'start_s':0,'end_s':.01}})
    assert obs['ok']
    obs,_,_=e.step({'name':'simulate_dq','arguments':{'voltage_limit_mode':'avg_sqrt3',}})
    assert obs['error']['code']=='budget_exceeded'
    payload={'answer':[1,{'a':'原样'}]}
    obs,done,_=e.step({'name':'submit','arguments':payload})
    assert done and obs['submission']==payload
    assert not e.step({'name':'get_machine_params','arguments':{}})[0]['ok']

def test_budgets_and_schema():
    for name,tool in REGISTRY.items():
        assert callable(tool.function) and tool.schema['name']==name
        try:
            import jsonschema
        except ImportError:
            assert tool.schema['parameters']['type']=='object'
        else:
            jsonschema.Draft202012Validator.check_schema(tool.schema['parameters'])
    e=PMSMEnv(); e.reset({'budget':{'max_tool_calls':0}})
    assert e.step({'name':'get_machine_params','arguments':{}})[0]['error']['code']=='budget_exceeded'
    e.reset({'budget':{'max_simulation_wall_s':0}})
    assert e.step({'name':'simulate_dq','arguments':{'voltage_limit_mode':'avg_sqrt3',}})[0]['error']['code']=='budget_exceeded'
    assert 'get_controller_source' in REGISTRY

@pytest.mark.perf
def test_perf():
    start=time.perf_counter(); simulate_dq(voltage_limit_mode='avg_sqrt3',); elapsed=time.perf_counter()-start
    print(f'沙箱 simulate_dq wall time: {elapsed:.6f} s')
    assert elapsed<5

def test_parameters_frozen_and_control_options():
    from dataclasses import FrozenInstanceError
    from pmsm_env import load_params
    m,c=load_params()
    with pytest.raises(FrozenInstanceError): m.rs_ohm=1
    r=simulate_dq(voltage_limit_mode='avg_sqrt3',duration_s=.02,control_step_s=.0002,substeps=8,id_reference_a=-2,
        iq_reference_limit_a=3,gains={'kp_speed_a_per_rad_s':.2},
        speed_reference={'kind':'step','final':-500,'start_s':.005},
        load_torque={'kind':'ramp','final':-2,'ramp_s':.01,'start_s':0})
    s=r['series']; assert s['speed_reference_rpm'][0]==0
    assert s['speed_reference_rpm'][-1]==-500
    assert s['load_torque_nm'][-1]==-2
    assert np.all(s['id_reference_a']==-2)
    assert np.max(np.abs(s['iq_reference_a']))<=3
    assert s['speed_rpm'][-1]<0
    assert np.all((s['duty_a']>=0)&(s['duty_a']<=1))
    assert r['metadata']['gains']['kp_speed_a_per_rad_s']==.2

@pytest.mark.parametrize('call',[None,[],{}, {'name':[],'arguments':{}},{'name':'no_tool','arguments':{}},
    {'name':'submit','arguments':{'bad':float('inf')}},
    {'name':'simulate_dq','arguments':{'voltage_limit_mode':'avg_sqrt3','gains':{'kp_d_v_per_a':-1}}},
    {'name':'simulate_dq','arguments':{'voltage_limit_mode':'avg_sqrt3','speed_reference':{'kind':'ramp','final':100,'ramp_s':0}}}])
def test_bad_calls(call):
    e=PMSMEnv(); obs,done,info=e.step(call)
    assert not obs['ok'] and not done
    assert info['budget']['tool_calls']==1
    json.dumps(obs,allow_nan=False)

def test_wall_budget_overrun_discards_result(monkeypatch):
    import pmsm_env.env as module
    ticks=iter([0.,2.])
    monkeypatch.setattr(module.time,'perf_counter',lambda:next(ticks))
    e=PMSMEnv(); e.reset({'budget':{'max_simulation_wall_s':1}})
    obs,_,info=e.step({'name':'simulate_dq','arguments':{'voltage_limit_mode':'avg_sqrt3','duration_s':.001}})
    assert obs['error']['code']=='budget_exceeded'
    assert info['budget']['simulation_wall_s']==2 and not e.results
    assert e.step({'name':'submit','arguments':{'a':1}})[1]
    e.reset()
    assert not e.results and e.simulations==0 and e.tool_calls==0

def test_metric_edge_cases_and_bad_reset():
    for t,y,start,end in [([0,1],[0,1],1,1),([0,1],[0,1],-1,1),([0,1],[0,1],0,.5),([0,0],[1,1],0,1)]:
        with pytest.raises(ValueError): metrics.window_mean(t,y,start,end)
    assert metrics.rise_time([0,1],[0,0],0,1) is None
    assert metrics.overshoot([0,-1,-1.2],0,-1)==pytest.approx(20)
    e=PMSMEnv(); assert not e.reset({'budget':{'max_simulations':True}})['ok']
    assert not e.step({'name':'get_machine_params','arguments':{}})[0]['ok']
    e.reset(); obs,_,_=e.step({'name':'get_machine_params','arguments':{}})
    assert obs['ok'] and obs['machine']['pole_pairs']==4
    json.dumps(obs,allow_nan=False)
