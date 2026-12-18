"""分层探索偏差；固定种子、全量失败记录，不定义任务奖励。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
from collections import Counter
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from fidelity import evaluate, METRICS, normalize
from fidelity.report import save, begin_run, distribution, LEVELS
from pmsm_env.params import load_params
from pmsm_env.schema import GAIN_NAMES, SIM_SCHEMA

def passed(m,target):
    """仅用于偏差测量的示例，不是奖励；零速不适用。"""
    keys=('overshoot_percent','settling_time_s','steady_state_error_rpm')
    if m is None or any(m[k] is None for k in keys): return None
    return m[keys[0]]<10 and m[keys[1]]<.3 and abs(m[keys[2]])<.01*abs(target)

def evaluate_row(row):
    row['evaluations']={level:evaluate(row['plant'],row['scenario'],row['submission'],level) for level in LEVELS}
    return row

def summarize(rows):
    out={}
    for name in dict.fromkeys(r['stratum'] for r in rows):
        group=[r for r in rows if r['stratum']==name];levels={};n=len(group)
        for level in LEVELS:
            results=[r['evaluations'][level] for r in group]
            decisions=[(bool(passed(r['evaluations'][level]['metrics'],r['scenario']['target_speed_rpm'])),bool(passed(r['evaluations']['L3']['metrics'],r['scenario']['target_speed_rpm']))) for r in group]
            peaks=[r['metrics']['peak_sampled_current_vector_a'] if r['metrics'] else None for r in results]
            errors={}
            for metric in METRICS:
                pairs=[(r['evaluations'][level]['metrics'],r['evaluations']['L3']['metrics']) for r in group]
                errors[metric]=distribution([abs(a[metric]-b[metric]) for a,b in pairs if a and b and a[metric] is not None and b[metric] is not None])
            levels[level]=dict(status_counts=dict(Counter(r['status'] for r in results)),
                agreement=sum(a==b for a,b in decisions)/n if level!='L0' else None,
                low_pass_l3_fail=sum(a and not b for a,b in decisions) if level!='L0' else None,
                low_pass_l3_status_failure=sum(a and r['evaluations']['L3']['status']!='ok' for (a,b),r in zip(decisions,group)) if level!='L0' else None,
                over_40_fraction=sum(p is not None and p>40 for p in peaks)/n,
                peak_unknown_fraction=sum(p is None for p in peaks)/n,absolute_errors=errors)
        out[name]=dict(n=n,levels=levels)
    return out

def main():
    seed=20261103;rng=np.random.default_rng(seed);nominal,control=load_params();inputs=[]
    strata=('正转标称域','反转','低母线','极端增益','非零d轴参考')
    run=begin_run('stratified_bias',dict(seed=seed,n_per_stratum=50,cache='全新独立缓存，四进程；耗时不用作成本结论',
        assumptions='plant独立±10%，增益标称0.6–1.6对数均匀；正转600–3000rpm/280–560V/3–30Nm；反转速度和负载取负；低母线40–180V；极端增益每10组取schema上限，其余标称0.01–100倍并截到schema上限；d参考交替±均匀[1,40]A',defaults=normalize({},{})))
    from fidelity import native
    native.CACHE_ROOT=native.VENDOR/'fidelity_cache'/('bias-'+run.name);native.CACHE_ROOT.mkdir(parents=True)
    for name in strata:
        for i in range(50):
            plant={k:v*float(rng.uniform(.9,1.1)) for k,v in asdict(nominal).items() if k!='pole_pairs'}
            gains={k:asdict(control)[k]*float(np.exp(rng.uniform(np.log(.6),np.log(1.6)))) for k in GAIN_NAMES}
            scenario=dict(vdc_v=float(rng.uniform(280,560)),target_speed_rpm=float(rng.uniform(600,3000)),load_torque_nm=float(rng.uniform(3,30)),ramp_s=.15,load_time_s=float(rng.uniform(.02,.12)),duration_s=1.2)
            submission={'gains':gains}
            if name=='反转':
                scenario['target_speed_rpm']*=-1;scenario['load_torque_nm']*=-1
            if name=='低母线': scenario['vdc_v']=float(rng.uniform(40,180))
            if name=='极端增益':
                for k in gains:
                    upper=SIM_SCHEMA['properties']['gains']['properties'][k]['maximum']
                    gains[k]=upper if i%10==0 else min(upper,asdict(control)[k]*float(np.exp(rng.uniform(np.log(.01),np.log(100)))))
            if name=='非零d轴参考': submission['id_reference_a']=(-1 if i%2 else 1)*float(rng.uniform(1,40))
            inputs.append(dict(index=len(inputs),stratum=name,plant=plant,scenario=scenario,submission=submission))
    # 显式fork继承独立缓存路径；每个进程串行调用四级。
    import multiprocessing
    rows=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool, (run/'bias_raw.jsonl').open('x') as stream:
        for row in pool.map(evaluate_row,inputs):
            rows.append(row);stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            if len(rows)%10==0: print('completed',len(rows),flush=True)
    save('stratified_bias',dict(seed=seed,rows=rows,strata=summarize(rows)),run=run)
if __name__=='__main__': main()
