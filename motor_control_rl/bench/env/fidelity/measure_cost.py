"""独立运行：每级每情形30次；包含子进程CPU与编译/日志解析成本。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tempfile
from dataclasses import asdict
from fidelity import evaluate
from fidelity import native
from fidelity.report import save, begin_run, distribution, LEVELS
from pmsm_env.params import load_params, VENDOR

def main():
    run=begin_run('cost',dict(repetitions=30,cache='独立空命名空间；每组预热；cold_gains每次新增益；hot热缓存；scenario_runtime仅运行参数；scenario_compile编译参数',scenario='normalize默认值及逐行scenario',serial=True))
    records=[];summary={}
    gains={k:asdict(load_params()[1])[k] for k in native.GAIN_NAMES}
    # 独立缓存命名空间确保脚本重复运行时冷组仍真实编译；不删除已有缓存。
    native.CACHE_ROOT=Path(tempfile.mkdtemp(prefix='cost-',dir=VENDOR/'fidelity_cache'))
    for level in LEVELS:
        summary[level]={}
        for case in ('cold_gains','hot','scenario_runtime','scenario_compile'):
            evaluate(None,{}, {'gains':gains},level)
            rows=[]
            for i in range(30):
                g={**gains,'kp_d_v_per_a':gains['kp_d_v_per_a']*(1+(i+1)*.001)} if case=='cold_gains' else gains
                scenario=({'vdc_v':380.+i} if case=='scenario_runtime' else {'load_torque_nm':20.+i*.1} if case=='scenario_compile' else {})
                r=evaluate(None,scenario,{'gains':g},level)
                row=dict(level=level,case=case,index=i,scenario=scenario,gains=g,**{k:r[k] for k in ('status','reason','l3_call','compiled','wall_s','cpu_s','cache_hit','recompiled')})
                rows.append(row);records.append(row)
            summary[level][case]={**{k:distribution([r[k] for r in rows]) for k in ('wall_s','cpu_s')},'recompiled':sum(r['recompiled'] for r in rows),'cache_hits':sum(r['cache_hit'] for r in rows)}
            print(level,case,summary[level][case],flush=True)
    ratios={case:summary['L3'][case]['wall_s']['median']/summary['L1'][case]['wall_s']['median'] for case in summary['L1']}
    save('cost',dict(repetitions=30,records=records,summary=summary,ratios=ratios),run=run)
if __name__=='__main__': main()
