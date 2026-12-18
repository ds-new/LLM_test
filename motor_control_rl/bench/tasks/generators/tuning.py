from .common import *
from .runtime import run

def generate(seed:int,difficulty:int):
    r,key=rng('F-TUN',seed,difficulty);h,_=rng('F-TUN',seed,difficulty,'hidden');d=difficulty
    p=base('F-TUN',d)
    nominal={k:round(v*r.uniform(*((.95,1.05) if k=="psi_f_wb" else parameter_domain(seed))),8) if k in FIELDS else v for k,v in NOMINAL.items()}
    mismatch=[.01,.03,.06,.10,.15][d-1]
    plant={k:v*h.uniform(1-mismatch,1+mismatch) for k,v in nominal.items() if k in FIELDS}
    target=r.uniform(650,850)*(-1 if d==5 else 1)
    s=dict(vdc_v=400 if d<4 else 250,target_speed_rpm=target,ramp_s=.15,load_torque_nm=(0 if d==1 else r.uniform(4,8))*(-1 if d==5 else 1),load_time_s=.4,duration_s=.8,iq_reference_limit_a=18,deadtime_s=1e-6,max_step_s=2e-6)
    limits=dict(overshoot_percent=[4.0,3.88,3.84,3.78,3.70][d-1],settling_time_s=[.20,.55,.54,.53,.52][d-1],steady_state_error_fraction=.01,peak_sampled_current_vector_a=25,voltage_saturation_fraction=[.15,.12,.10,.08,.06][d-1])
    p.update(prompt='为给定电机整定速度/电流 PI。仅提交 {"gains":{七字段的非空子集}}；遗漏字段使用 default_gains。禁止改变 d轴参考（固定0 A）和工况。所有性能阈值及物理包络必须同时满足。标称参数存在独立有界失配，需留鲁棒裕量。',nominal=nominal,scenario=s,limits=limits,gain_bounds=BOUNDS,default_gains=dict(zip(BOUNDS,[3.5365,3.5102,155.1704,1256.637,.595705,14.9717,50.2655])),parameter_mismatch_fraction=mismatch,success_criteria='全记录超调与1%带调节时间不超过 limits；末0.1s算术均值转速误差≤目标绝对值1%；全记录采样电流矢量峰值≤25 A，电压指令饱和比例≤limits；status必须ok。零目标排除。')
    check=run(plant, s, {}, 'L0')
    if check['status']!='ok' or not check['metadata']['steady_state_feasible']: raise RuntimeError('L0稳态包络不可行')
    return pack(p,dict(physics_notes='本题实际调用evaluate L0验证稳态电压/电流可行；v5动态见证另见notes/task_designer/r2m1_v5/REPORT.md；尚未证明全种子。',plant=plant,scenarios=[s],scoring={'kind':'tuning','limits':limits,'levels':['L1','L2','L3']}),key)
