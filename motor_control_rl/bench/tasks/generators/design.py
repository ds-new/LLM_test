from .common import *
from .runtime import run
from pmsm_env.params import load_params
from dataclasses import asdict

def generate(seed:int,difficulty:int):
    r,key=rng('F-DES',seed,difficulty);h,_=rng('F-DES',seed,difficulty,'hidden');d=difficulty;p=base('F-DES',d)
    # 假设设计空间，增加电感使交叉耦合项可辨别。
    m=dict(NOMINAL);m.update(rs_ohm=r.uniform(.12,.18),ld_h=r.uniform(.006,.008),lq_h=r.uniform(.009,.012),psi_f_wb=r.uniform(.23,.27))
    if seed >= 3_000_000_000:
        for k in ['ld_h','lq_h','psi_f_wb','inertia_kgm2']:
            m[k]*=1.30
    # 真实制造失配仅±0.1%，不隐藏不可推断的大幅设计变化。
    plant={k:v*h.uniform(.999,1.001) for k,v in m.items() if k in FIELDS}
    s=dict(target_speed_rpm=r.uniform(700,900),ramp_s=.25,load_torque_nm=r.uniform(*[(13,17),(16,20),(18,22),(19,23),(19,23)][d-1]),load_time_s=.4,duration_s=1.0,iq_reference_limit_a=20,deadtime_s=1e-6,max_step_s=2e-6)
    delta=[.10,.10,.10,.10,.08][d-1]
    p.update(prompt='求使末段速度达到目标的最低直流母线电压。提交 {"vdc_v":数值}，范围[10,600] V。指定级别仿真：提交电压应可行，降低 delta 比例后应不可行。固定默认控制器、id*=0 A；必须考虑d/q交叉耦合。参数为数据表值，制造误差±0.1%（假设）。',nominal=m,scenario=s,controller_gains={k:v for k,v in asdict(load_params()[1]).items() if k in BOUNDS},delta=delta,submission_bounds={'vdc_v':[10,600]},feasibility={'steady_state_error_fraction':.01,'peak_sampled_current_vector_a':30},success_criteria='status=ok，末0.1s转速均值误差≤目标1%，全程采样电流矢量峰值≤30 A；降低母线后上述至少一项物理指标不满足，基础设施失败不能作为不可行证据。')
    check=run(plant, {**s,'vdc_v':600}, {}, 'L0')
    if check['status']!='ok' or not check['metadata']['steady_state_feasible']: raise RuntimeError('L0稳态包络不可行')
    return pack(p,dict(physics_notes='本题实际调用evaluate L0验证稳态电压/电流可行；动态可解性只由另存L3自检支持，尚未证明全种子。',plant=plant,scoring={'kind':'minimum_bus','levels':['L1','L2','L3'],'delta':delta}),key)
