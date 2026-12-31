"""M2-05：公共工具边界，不读取参考解或红队数据。"""
import hashlib
import json
from pathlib import Path
import pytest
from pmsm_env import PMSMEnv, simulate_dq
from pmsm_env.tools import REGISTRY
from pmsm_env.observation import blocked


def call(env,name,**args):
    return env.step({'name':name,'arguments':args})[0]


@pytest.mark.parametrize('policy',[{'true_energy':False},{'true_torque':False},{'true_energy':False,'true_torque':False}])
@pytest.mark.parametrize('model',['dq','switching'])
def test_disabled_channels_every_surface(policy,model):
    env=PMSMEnv(_task={'observation_profile':policy,'budget':{'max_tool_calls':100}})
    args={'duration_s':.01}
    if model=='dq': args['voltage_limit_mode']='avg_sqrt3'
    response=call(env,'simulate_'+model,**args)
    assert response['ok'],response
    rid=response['result_id']
    metrics=call(env,'read_waveform_metrics',result_id=rid,start_s=.0001,end_s=.01)
    listing=call(env,'read_waveform_metrics',result_id=rid,list_columns=True)
    assert metrics['ok'] and listing['ok']
    names=[c['name'] for c in listing['columns']]
    for c in listing['columns']: assert c['unit'] and '11.1' in c['time_semantics']
    wave=call(env,'read_waveform_metrics',result_id=rid,start_s=.0001,end_s=.01,columns=names[:25])
    assert wave['ok'],wave
    def check(value):
        if isinstance(value,dict):
            for k,v in value.items():
                assert not blocked(k,env._observation_profile),k
                check(v)
        elif isinstance(value,list):
            for v in value: check(v)
    for surface in (response,metrics,wave,env.results[rid]): check(surface)
    assert 'artifacts' not in response
    assert ('energy' in response['metadata'])==policy.get('true_energy',True)
    assert ('mean_torque_nm' in metrics['metrics'])==policy.get('true_torque',True)
    assert ('electromagnetic_torque_nm' in names)==policy.get('true_torque',True)
    hidden=[]
    if not policy.get('true_energy',True): hidden+=['input_energy_j','copper_loss_j','load_energy_j','friction_loss_j','stored_energy_j','energy_residual_j']
    if not policy.get('true_torque',True): hidden+=['electromagnetic_torque_nm','torque_nm','torque_cycle_mean_nm','mean_torque_nm','load_torque_nm','load_nm']
    for name in hidden:
        assert name not in names
        for key in ('columns','metrics'):
            error=call(env,'read_waveform_metrics',result_id=rid,start_s=.0001,end_s=.01,**{key:[name]})
            assert error['error']['code']=='observation_unavailable'
            assert name not in json.dumps(error)


def test_profile_is_trusted_frozen_and_default_compatible():
    config={'observation_profile':{'true_energy':False,'true_torque':False}}
    env=PMSMEnv(_task=config)
    config['observation_profile']['true_energy']=True
    assert not env.reset({'observation_profile':{}})['ok']
    with pytest.raises(TypeError): env._observation_profile['true_energy']=True
    assert not PMSMEnv().reset(config)['ok']
    assert not call(env,'simulate_dq',voltage_limit_mode='avg_sqrt3',observation_profile={})['ok']
    default=call(PMSMEnv(),'simulate_dq',voltage_limit_mode='avg_sqrt3',duration_s=.001)
    assert 'stored_energy_j' in default['metadata']['energy']
    for invalid in ({'unknown':False},{'true_energy':0},None):
        with pytest.raises(ValueError): PMSMEnv(_task={'observation_profile':invalid})


def test_required_voltage_mode():
    assert 'voltage_limit_mode' in REGISTRY['simulate_dq'].schema['parameters']['required']
    assert 'default' not in REGISTRY['simulate_dq'].schema['parameters']['properties']['voltage_limit_mode']
    assert not call(PMSMEnv(),'simulate_dq',duration_s=.001)['ok']
    with pytest.raises(ValueError): simulate_dq(duration_s=.001)


def test_conventions_frozen_source_and_tool_profile():
    root=Path(__file__).resolve().parents[2]
    source=(root/'CONVENTIONS.md').read_text()
    result=call(PMSMEnv(),'get_conventions')['conventions']
    assert result==json.loads((root/'env/pmsm_env/conventions_v1.json').read_text())
    assert result['version']=='v1'
    assert result['source_sha256']==hashlib.sha256(source.encode()).hexdigest()
    for excerpt in result['excerpts']:
        assert excerpt['text'] in source
        assert excerpt['source_section']!='9'
    env=PMSMEnv(_task={'tool_profile':['get_machine_params']})
    assert call(env,'get_conventions')['error']['code']=='tool_disabled'


def test_driver_profile_propagation(tmp_path):
    from pmsm_env.driver import make_env_for_task
    task={'id':'T-DES-01','category':'design','difficulty':'easy','title':'test','prompt':'test',
          'submission_format':{},'success_criteria':{},'required_env_features':[],'hidden_data':[],
          'env_config':{'tool_profile':['simulate_dq'],'hide_machine_params':True,'budget':{},
                        'observation_profile':{'true_energy':False,'true_torque':False}}}
    (tmp_path/'T-DES-01.json').write_text(json.dumps(task))
    env,public=make_env_for_task('T-DES-01',tmp_path)
    assert env.reset({'observation_profile':{'true_energy':True}})['ok']
    r=call(env,'simulate_dq',voltage_limit_mode='avg_sqrt3',duration_s=.001)
    assert r['ok'] and 'energy' not in r['metadata']
    assert 'observation_profile' not in public


def test_compilation_observation_also_filtered():
    env=PMSMEnv(_task={'observation_profile':{'true_energy':False,'true_torque':False}})
    response=call(env,'compile_and_test_controller')
    assert response['ok'] and response['passed'],response
    assert 'artifacts' not in response
    assert all(not blocked(t['name'],env._observation_profile) for t in response['tests'])
    for summary in response['regression'].values():
        assert not any(blocked(k,env._observation_profile) for k in summary)
    assert not any(blocked(k,env._observation_profile) for k in response['regression_deltas'])
    doc=call(env,'get_conventions')['conventions']
    assert doc==json.loads((Path(__file__).resolve().parents[1]/'pmsm_env/conventions_v1.json').read_text())


def test_list_and_selected_metrics_contract():
    env=PMSMEnv()
    rid=call(env,'simulate_dq',voltage_limit_mode='avg_sqrt3',duration_s=.001)['result_id']
    assert not call(env,'read_waveform_metrics',result_id='missing',list_columns=True)['ok']
    assert not call(env,'read_waveform_metrics',result_id=rid)['ok']
    assert not call(env,'read_waveform_metrics',result_id=rid,list_columns=True,start_s=0)['ok']
    r=call(env,'read_waveform_metrics',result_id=rid,start_s=0,end_s=.001,metrics=['mean_speed_rpm'])
    assert r['ok'] and set(r['metrics'])=={'mean_speed_rpm'}
    r=call(env,'read_waveform_metrics',result_id=rid,start_s=0,end_s=.001,metrics=['unknown'])
    assert r['error']['code']=='observation_unavailable'
