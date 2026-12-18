from pathlib import Path
import json
import tempfile
import os
import numpy as np
from .common import *
from .runtime import run, BENCH
from dataclasses import asdict
from pmsm_env.params import load_params
CACHE=Path(os.environ['R2_CACHE_DIR']) if os.environ.get('R2_CACHE_DIR') else BENCH/'tasks/hidden/r2_generated_v5'
COST=BENCH/'notes/task_designer/r2m1_v5/est_cost.jsonl'

def generate(seed:int,difficulty:int):
    r,key=rng('F-EST',seed,difficulty);h,_=rng('F-EST',seed,difficulty,'hidden');d=difficulty
    path=CACHE/(key+'.json')
    if path.exists(): return json.loads(path.read_text())
    p=base('F-EST',d)
    fields=[['inertia_kgm2'],['psi_f_wb','inertia_kgm2'],['rs_ohm','lq_h','psi_f_wb','inertia_kgm2'],['rs_ohm','lq_h','psi_f_wb','inertia_kgm2'],['rs_ohm','lq_h','psi_f_wb','inertia_kgm2']][d-1]
    plant={k:v*h.uniform(1.60,1.80) if seed >= 3_000_000_000 else v*h.uniform(.65,1.35) for k,v in NOMINAL.items() if k in fields}
    s=dict(vdc_v=400,target_speed_rpm=r.uniform(700,1000),ramp_s=.12,load_torque_nm=r.uniform(3,6),load_time_s=.16,duration_s=.24,iq_reference_limit_a=18,deadtime_s=1e-6,max_step_s=2e-6)
    submission={'id_reference_a':4.0}
    result,trace=run(plant,s,submission,'L3',True)
    if result['status']!='ok': raise RuntimeError(result['reason'])
    cols=['time_s','id_a','iq_a','vd_v','vq_v','speed_rpm']
    ix=np.linspace(9,len(trace['time_s'])-1,36,dtype=int)
    data=[[round(float(trace[c][i]),6) for c in cols] for i in ix]
    bounds={k:[NOMINAL[k]*.4,NOMINAL[k]*2.4] for k in fields}
    p.update(prompt='由所给L3波形估计 parameters 指定的电机参数，仅提交 {"parameters":{全部待估字段:数值}}。表中电压是下一周期指令，不是同行电流对应的实际施加电压；不得直接当作瞬时功率。可用平均模型拟合但需考虑死区偏差。',known={k:v for k,v in asdict(load_params()[0]).items() if k not in fields},scenario=s,excitation=submission,parameter_bounds=bounds,columns=cols,data=data,relative_tolerance=[.025,.02,.10,.08,.06][d-1],consistency={'channels':['id_a','iq_a','speed_rpm'],'scales':[20,20,1000],'normalized_rmse_max':.08},sample_semantics='每行time_s为周期终点t；id/iq/speed为t状态真值；vd/vq是本周期ISR新算的下一周期指令（采样角前推约定11.1），控制器内部有ADC量化；非区间平均电压。时间s，电流A，电压V，转速rpm。36点为完整控制日志等距索引抽样，无插值。',success_criteria='每个待估参数相对真实值误差≤relative_tolerance；另报波形一致性NRMSE，不替代真值主判据。')
    h=dict(plant=plant,scoring={'kind':'estimation','fields':fields,'relative_tolerance':p['relative_tolerance'],'consistency':p['consistency']},physics_notes='本题已实际通过evaluate在L3生成含1μs死区的完整轨迹，status=ok；辨识可解性另见自检报告，生成成功本身不证明可辨识。')
    task=pack(p,h,key)
    CACHE.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=CACHE,delete=False) as tmp:
        tmp.write(dumps(task));tempname=tmp.name
    os.replace(tempname,path)
    COST.parent.mkdir(parents=True,exist_ok=True)
    with COST.open('a') as f: f.write(dumps(dict(key=key,wall_s=result['wall_s'],cpu_s=result['cpu_s'],l3_calls=1))+'\n')
    return task
