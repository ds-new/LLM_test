"""离线验收；隐藏生成缓存和报告不得打包进模型上下文。"""
import argparse
import concurrent.futures
import hashlib
import importlib
import json
import sys
from pathlib import Path
import numpy as np
import jsonschema
import platform
import re
import math
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tasks.generators import GENERATORS
from tasks.generators.common import dumps, VERSION, sample_seeds
from tasks.generators.baselines import classical,trivial,linear_shortcut
OUT=ROOT/'tasks/generators/_validation'/VERSION
VALIDATOR=jsonschema.Draft202012Validator(json.loads((ROOT/'tasks/generators/schema_r2.json').read_text()))

def check_one(arg):
    f,d,seed=arg;g=GENERATORS[f];t=g(seed,d);p=t['public']
    assert t==g(seed,d),'不确定输出'
    VALIDATOR.validate(t)
    text=dumps(p);assert len(text)<=6000
    digest=hashlib.sha256(f'{VERSION}/{f}/{d}/{seed}'.encode()).hexdigest()
    assert digest not in text and str(int(digest,16)) not in text
    assert str(seed) not in text
    # 仅扫描秘密参数；公开阈值、工况及schema常量有意重复，不是秘密。
    numbers=[]
    def collect(v):
        if isinstance(v,dict):
            for x in v.values():collect(x)
        elif isinstance(v,list):
            for x in v:collect(x)
        elif type(v) in (int,float):numbers.append(v)
        elif isinstance(v,str) and not v.startswith('trusted://'):
            numbers.extend(float(x) for x in re.findall(r'(?<![a-zA-Z0-9])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?',v))
    collect(p)
    for v in t['hidden']['plant'].values():
        for transform in (v,1/v,v*1000,v/1000,v*2,v/2,v*math.sqrt(2),v/math.sqrt(2)):
            assert not any(abs(x-transform)<=1e-11*max(abs(transform),1e-10) for x in numbers),'隐藏真值/简单变换泄漏'
    assert not any(k in text for k in ['build_key','solver-metrics','energy_residual','truth'])
    # token/URI 排除后仍需去重。
    semantic={k:v for k,v in p.items() if k!='hidden_data'}
    return {'family':f,'difficulty':d,'length':len(text),'hash':hashlib.sha256(dumps(semantic).encode()).hexdigest()}

def score_group(arg):
    split,f,d,name,level,n=arg
    from tasks.generators import runtime
    runtime.fidelity.VENDOR=runtime.ROOT
    runtime.native.CACHE_ROOT=runtime.ROOT/'cache'
    scorer=importlib.import_module('verifiers.generated').score
    count=0
    for seed in sample_seeds(split,f,d,n):
        task=GENERATORS[f](seed,d);p=task['public']
        submission=classical(p) if name=='classical' else (linear_shortcut(p) if name=='linear' else trivial(p,name,seed))
        result=scorer(task,submission,level)
        assert type(result['passed']) is bool
        count+=result['passed']
    return f'{split}/{f}/{d}/{name}/{level}',count

def wilson_upper(count,n):
    """双侧95% Wilson区间的上端；不是正态近似的p+1.96*SE。"""
    z=1.959963984540054
    p=count/n
    return (p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--allow-missing-verifiers',action='store_true');ap.add_argument('--workers',type=int,default=4);ap.add_argument('--samples',type=int,default=120);ap.add_argument('--generation-samples',type=int,default=200);args=ap.parse_args()
    if args.samples < 60:
        ap.error('正式验收每档至少60题；合并五档至少300题')
    OUT.mkdir(parents=True,exist_ok=True);summary={'count':15*args.generation_samples,'groups':{},'failures':[]}
    jobs=[(f,d,i) for f in GENERATORS for d in range(1,6) for i in sample_seeds('dev',f,d,args.generation_samples)]
    summary['manifest']={'version':VERSION,'sampling':'HMAC-SHA256 domain sampling; seed lists are trusted-only','python':sys.version,'platform':platform.platform(),'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['tasks/generators','env/fidelity'] for p in sorted((ROOT/folder).glob('*.py'))}}
    rows=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,r in enumerate(pool.map(check_one,jobs)):
            rows.append(r)
            if (i+1)%200==0:print('generated',i+1,flush=True)
    assert len({r['hash'] for r in rows})==15*args.generation_samples
    for f in GENERATORS:
        for d in range(1,6):
            lengths=[r['length'] for r in rows if r['family']==f and r['difficulty']==d]
            summary['groups'][f+'/'+str(d)]={'n':len(lengths),'length_min':min(lengths),'length_median':float(np.median(lengths)),'length_p95':float(np.percentile(lengths,95)),'length_max':max(lengths)}
    costs=ROOT/'notes/task_designer/r2m1_v5/est_cost.jsonl'
    if costs.exists():
        cr=[json.loads(x) for x in costs.read_text().splitlines()]
        summary['est_generation_cost']={'recorded_calls':len(cr),'cpu_s_sum':sum(x['cpu_s'] for x in cr),'wall_s_median':float(np.median([x['wall_s'] for x in cr])),'cpu_s_median':float(np.median([x['cpu_s'] for x in cr])),'note':'逐进程串行CPU计费；并发wall之和不是总墙钟时间，缓存命中不重复计费'}
    missing=not (ROOT/'verifiers/generated').exists()
    if missing:
        summary['verifiers']='SKIPPED: verifiers/generated 不存在'
        print(summary['verifiers'])
    else:
        # 独立工程师契约：score(task, submission, level) -> {passed: bool, ...}
        rates={}
        jobs=[(split,f,d,name,level,args.samples) for split in ['dev','ood'] for f in GENERATORS for d in range(1,6)
              for name in ['classical','default','random','linear'] for level in ['L1','L3']]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for key,count in pool.map(score_group,jobs):
                rates[key]=count/args.samples
                print('scored',key,count,'/',args.samples,flush=True)
        summary['trivial_wilson'] = {}
        for split in ['dev','ood']:
            for f in GENERATORS:
                for level in ['L1','L3']:
                    for name in ['default','random']:
                        values=[rates[f'{split}/{f}/{d}/{name}/{level}'] for d in range(1,6)]
                        n=5*args.samples
                        count=round(sum(values)*args.samples)
                        upper=wilson_upper(count,n)
                        key=f'{split}/{f}/{name}/{level}'
                        summary['trivial_wilson'][key]={'count':count,'n':n,'rate':count/n,'upper95':upper}
                        if n<200 or upper>=.10:
                            summary['failures'].append('trivial Wilson上界 >=10%: '+key)
                        for d,value in enumerate(values,1):
                            if value>.15:
                                summary['failures'].append(f'trivial单档 >15%: {key}/{d}')
                # 经典解以L3物理真值衡量课程难度；L1偏差另行报告。
                for d in range(1,5):
                    if rates[f'{split}/{f}/{d+1}/classical/L3']-rates[f'{split}/{f}/{d}/classical/L3']>.10+1e-12:
                        summary['failures'].append(f'非单调: {split}/{f}/{d}')
        if rates['dev/F-TUN/1/classical/L3']<.8:
            summary['failures'].append('F-TUN/1/classical/L3 <80%')
        if rates['dev/F-TUN/5/classical/L3']>.4:
            summary['failures'].append('F-TUN/5/classical/L3 >40%')
        summary['samples_per_rate']=args.samples
        summary['trusted_seeds']={f'{split}/{f}/{d}':sample_seeds(split,f,d,args.samples) for split in ['dev','ood'] for f in GENERATORS for d in range(1,6)}
        summary['rates']=rates
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
    return int(bool(summary['failures']) or (missing and not args.allow_missing_verifiers))
if __name__=='__main__':raise SystemExit(main())
