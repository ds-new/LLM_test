"""M1 交叉校核证据：本次运行新 dq，读取已归档 M0（不覆盖）。"""
import json
from pathlib import Path
import time
import numpy as np
from pmsm_env import simulate_dq
from pmsm_env.metrics import window_mean

BENCH=Path(__file__).resolve().parents[1]

def main():
    pointer=json.loads((BENCH/'vendor/runs/latest.json').read_text())
    archive=BENCH/'vendor/runs'/pointer['run_id']
    py=np.genfromtxt(archive/'m0-time-history.csv',delimiter=',',names=True)
    c=np.genfromtxt(archive/'baseline/control.csv',delimiter=',',names=True)
    report={'m0_archive':str(archive.relative_to(BENCH)), 'reference_status':'读取M0历史复现，不代表本次重跑C或Modelica',
            'window':'1.1 < t <= 1.2 s；dq样本算术均值，C转矩为等长周期积分均值的算术均值'}
    for mode,old,torque_col in [('avg_sqrt3',py,'electromagnetic_torque_nm'),('switching_0p94',c,'torque_cycle_mean_nm')]:
        start=time.perf_counter(); r=simulate_dq(voltage_limit_mode=mode); elapsed=time.perf_counter()-start
        s=r['series']; speed=window_mean(s['time_s'],s['speed_rpm'],1.1,1.2)
        torque=window_mean(s['time_s'],s['electromagnetic_torque_nm'],1.1,1.2)
        old_speed=window_mean(old['time_s'],old['speed_rpm'],1.1,1.2)
        old_torque=window_mean(old['time_s'],old[torque_col],1.1,1.2)
        report[mode]={'speed_rpm':speed,'torque_nm':torque,'reference_speed_rpm':old_speed,'reference_torque_nm':old_torque,
            'speed_difference_rpm':speed-old_speed,'torque_difference_nm':torque-old_torque,
            'speed_difference_fraction':speed/old_speed-1,'torque_difference_fraction':torque/old_torque-1,
            'wall_s_sandbox':elapsed,'energy':r['metadata']['energy']}
        if mode=='avg_sqrt3':
            report[mode]['max_trajectory_speed_difference_rpm']=float(np.max(np.abs(s['speed_rpm']-old['speed_rpm'])))
    target=BENCH/'env/m1-validation.json'
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(target.read_text())

if __name__=='__main__': main()
