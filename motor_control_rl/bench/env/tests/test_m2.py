"""M2 工具契约；不把隐藏数据写入测试报告。"""
import json
from pathlib import Path
import numpy as np
import pytest
from pmsm_env import PMSMEnv
from pmsm_env.driver import make_env_for_task,TASKS
from pmsm_env.params import load_params
from pmsm_env.controller import source_hash


def call(env,name,**arguments):
    if name=='simulate_dq': arguments.setdefault('voltage_limit_mode','avg_sqrt3')
    return env.step({'name':name,'arguments':arguments})[0]


def test_plant_determinism_nominal_controller_and_energy():
    from pmsm_env.dq_model import simulate_dq
    from pmsm_env.params import validated_plant
    variant={'rs_ohm':.1712843,'ld_h':.00321,'inertia_kgm2':.014}
    plant=validated_plant(variant)
    a=simulate_dq(voltage_limit_mode='avg_sqrt3',_plant=plant,duration_s=.04)
    b=simulate_dq(voltage_limit_mode='avg_sqrt3',_plant=plant,duration_s=.04)
    baseline=simulate_dq(voltage_limit_mode='avg_sqrt3',duration_s=.04)
    assert all(np.array_equal(a['series'][k],b['series'][k]) for k in a['series'])
    assert not np.array_equal(a['series']['speed_rpm'],baseline['series']['speed_rpm'])
    assert a['metadata']['gains']==baseline['metadata']['gains']
    energy=a['metadata']['energy']
    assert abs(energy['energy_residual_j'])<1e-5*max(1,abs(energy['input_energy_j']))
    # 重建下一控制步的标称前馈；与 plant 电感分离。
    m,c=load_params(); s=a['series']; n=10
    we=4*s['speed_rpm'][n]*2*np.pi/60
    rd=c.kp_d_v_per_a*(-s['id_a'][n])+s['id_pi_integrator_v'][n]-we*m.lq_h*s['iq_a'][n]
    assert s['vd_v'][n]==pytest.approx(rd,abs=1e-10)


def test_private_plant_crosscheck_c_zero_deadtime(tmp_path):
    from pmsm_env.dq_model import simulate_dq
    from pmsm_env.switching import simulate_switching
    from pmsm_env.params import validated_plant
    from pmsm_env.metrics import window_mean
    # 同 M1 工况，改电阻/惯量；零死区容差覆盖量化、多速率及周期均值口径差。
    plant=validated_plant({'rs_ohm':.1712843,'inertia_kgm2':.014})
    dq=simulate_dq(_plant=plant,voltage_limit_mode='switching_0p94')
    from pmsm_env.controller import ENV_ROOT
    import uuid
    c=simulate_switching(ENV_ROOT/'results'/('m2-cross-'+uuid.uuid4().hex),_plant=plant,deadtime_s=0)
    for key,other,tol in [('speed_rpm','mean_speed_rpm',1.),('electromagnetic_torque_nm','mean_torque_nm',.05)]:
        assert abs(window_mean(dq['series']['time_s'],dq['series'][key],1.1,1.2)-c['summary'][other])<tol


def test_missing_invalid_plant_and_reset_lock():
    assert not PMSMEnv().reset({'required_env_features':['F-PARAM']})['ok']
    for plant in ({},{'unknown':1},{'ld_h':0},{'rs_ohm':True}):
        with pytest.raises(ValueError): PMSMEnv(_plant=plant)
    env,public=make_env_for_task('T-EST-01')
    assert env.reset(public)['ok']
    call(env,'get_machine_params')
    assert not env.reset()['ok']
    assert env.tool_calls==1
    assert not call(env,'simulate_dq',_plant={'rs_ohm':1})['ok']


def test_wave_pages_budget_units_and_validation():
    env=PMSMEnv(); env.reset({'budget':{'max_tool_calls':5}})
    rid=call(env,'simulate_dq',duration_s=.5)['result_id']
    args=dict(result_id=rid,start_s=0,end_s=.5,columns=['id_a','vd_v','mechanical_angle_rad'],stride=2)
    a=call(env,'read_waveform_metrics',**args)['waveform']
    b=call(env,'read_waveform_metrics',**args,offset=a['next_offset'])['waveform']
    assert a['count']==2000 and b['count']==500 and b['next_offset'] is None
    assert env.tool_calls==3
    assert a['units']['id_a']=='A' and a['units']['vd_v']=='V'
    combined=a['data']['id_a']+b['data']['id_a']
    assert combined==env.results[rid]['series']['id_a'][1::2].tolist()
    assert 'αβ' in a['time_semantics']
    assert not call(env,'read_waveform_metrics',**args,limit=2001)['ok']
    assert not call(env,'read_waveform_metrics',**{**args,'columns':['invalid']})['ok']
    assert call(env,'read_waveform_metrics',**args)['error']['code']=='budget_exceeded'


def test_candidate_edits_hash_cache_and_failure_retention():
    env,public=make_env_for_task('T-DBG-01'); env.reset(public)
    original=call(env,'get_controller_source')
    source=original['controller_source']
    assert source==json.loads((TASKS/'hidden/T-DBG-01/initial_controller.json').read_text())
    a=call(env,'simulate_switching',duration_s=.02)
    assert a['ok'] and a['controller_mode']=='candidate'
    assert a['candidate_hash']==source_hash(source)
    edited={**source,'pmsm_control.h':source['pmsm_control.h']+'\n/* candidate revision */\n'}
    report=call(env,'compile_and_test_controller',controller_source=edited)
    assert report['ok'] and report['candidate_hash']==source_hash(edited)
    assert call(env,'get_controller_source')['controller_source']==edited
    # 编译回归已使用剩余两次仿真；另建普通环境检验缓存隔离。
    other=PMSMEnv(); other.reset({'initial_controller_source':edited})
    b=call(other,'simulate_switching',duration_s=.02)
    assert b['candidate_hash']!=a['candidate_hash'] and b['build']['key']!=a['build']['key']
    assert b['build']['cache_hit'] is False
    bad={**edited,'pmsm_control.h':'#error intentional_failure\n'}
    failed=call(other,'compile_and_test_controller',controller_source=bad)
    assert failed['ok'] and failed['passed'] is False
    assert call(other,'get_controller_source')['controller_source']==bad
    assert not call(other,'simulate_switching',duration_s=.02)['ok']
    assert not call(env,'submit',controller_source=source)['ok']
    assert call(env,'submit',controller_source=edited)['candidate_hash']==report['candidate_hash']
    first=other.episode_id; other.reset({'initial_controller_source':edited})
    assert other.episode_id!=first and call(other,'get_controller_source')['controller_source']==edited


def test_default_and_untrusted_candidate_modes():
    env=PMSMEnv(trust_mode='untrusted')
    assert call(env,'simulate_switching',duration_s=.001)['controller_mode']=='default'
    call(env,'get_controller_source')
    assert not call(env,'simulate_switching',duration_s=.001)['ok']
    assert not call(env,'compile_and_test_controller')['ok']


@pytest.mark.parametrize('path',sorted(TASKS.glob('T-*.json')),ids=lambda p:p.stem)
def test_all_tasks_all_allowed_tools_no_plant_literals(path):
    task=json.loads(path.read_text()); grading=json.loads((TASKS/'hidden'/path.stem/'grading.json').read_text())
    values=list(grading.get('machine_variant',{}).values())
    if grading.get('variants'):
        m,_=load_params(); v=grading['variants'][-1]
        values=[m.rs_ohm*v['rs_scale'],m.inertia_kgm2*v['inertia_scale']]
    literals=[str(v) for v in values]
    env,public=make_env_for_task(path.stem)
    observations=[public,env.reset(public)]; rid=None; source=None
    profile=task['env_config']['tool_profile']
    for name in ['get_machine_params','get_controller_source','simulate_dq','simulate_switching','read_waveform_metrics','compile_and_test_controller','submit']:
        if name not in profile: continue
        args={}
        if name.startswith('simulate_'): args={'duration_s':.01}
        if name=='read_waveform_metrics':
            assert rid
            args=dict(result_id=rid,start_s=.0001,end_s=.01)
            if 'simulate_dq' in profile: args['columns']=['id_a','iq_a','vd_v','vq_v']
        if name=='submit' and source: args={'controller_source':source}
        obs=call(env,name,**args); observations.append(obs)
        assert obs['ok'],name
        if 'result_id' in obs: rid=obs['result_id']
        if name=='get_controller_source': source=obs['controller_source']
    text=json.dumps(observations,ensure_ascii=False)
    assert 'physics_notes' not in text and 'hidden_data' not in text and 'tasks/hidden' not in text
    assert all(value not in text for value in literals)


def test_driver_fail_closed_missing_dependencies(tmp_path):
    task=json.loads((TASKS/'T-EST-01.json').read_text())
    (tmp_path/'T-EST-01.json').write_text(json.dumps(task))
    with pytest.raises(ValueError,match='启动失败'): make_env_for_task('T-EST-01',tmp_path)
    task['required_env_features'].append('F-UNKNOWN')
    (tmp_path/'T-EST-01.json').write_text(json.dumps(task))
    with pytest.raises(ValueError,match='启动失败'): make_env_for_task('T-EST-01',tmp_path)


def test_source_update_atomic_and_no_missing_workspace_fallback():
    from pmsm_env.controller import WORKSPACES
    env=PMSMEnv(); original=call(env,'get_controller_source')['controller_source']
    invalid={'pmsm_control.h':'new'}
    assert not call(env,'compile_and_test_controller',controller_source=invalid)['ok']
    assert call(env,'get_controller_source')['controller_source']==original
    root=WORKSPACES/env.episode_id
    root.rename(root.with_name(root.name+'-test-retained'))
    assert not call(env,'get_controller_source')['ok']
    assert not call(env,'compile_and_test_controller')['ok']


def test_driver_missing_plant_data_and_unknown_variant(tmp_path):
    import shutil
    task=json.loads((TASKS/'T-EST-01.json').read_text())
    directory=tmp_path/'hidden/T-EST-01'; directory.mkdir(parents=True)
    (tmp_path/'T-EST-01.json').write_text(json.dumps(task))
    for grading in ({},{'machine_variant':{'unrecognized_parameter':123}}):
        (directory/'grading.json').write_text(json.dumps(grading))
        with pytest.raises(ValueError,match='启动失败'): make_env_for_task('T-EST-01',tmp_path)
