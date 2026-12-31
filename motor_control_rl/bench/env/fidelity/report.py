"""测量结果持久化；两个入口可独立更新同一结果文件。"""
import json
import hashlib
import platform
import sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
ROOT=Path(__file__).resolve().parent
LEVELS=('L0','L1','L2','L3')
def distribution(values):
    a=np.asarray(values,float)
    return dict(n=len(a),median=float(np.median(a)),p90=float(np.quantile(a,.9)),max=float(np.max(a))) if len(a) else dict(n=0,median=None,p90=None,max=None)
def begin_run(section,conditions):
    import subprocess
    import shutil
    run=ROOT/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir(parents=True,exist_ok=False)
    bench=ROOT.parents[1]
    sources=list(ROOT.glob('*.py'))+list((bench/'env/pmsm_env').glob('*.py'))
    for folder in ('pmsm_m1','pmsm_svpwm_native','pmsm_foc'):
        base=bench/'vendor'/folder
        sources += [p for p in base.rglob('*') if p.is_file() and p.suffix in ('.c','.h','.json','.py') and not any('cache' in part or 'build' in part for part in p.parts)]
    compiler=shutil.which('clang')
    manifest=dict(run_id=run.name,section=section,conditions=conditions,
        source_sha256={str(p.relative_to(bench)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        environment=dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,execution='Codex 沙箱内',
            compiler=subprocess.run([compiler,'--version'],capture_output=True,text=True,check=True).stdout if compiler else None))
    (run/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return run

def save(section,data,run=None):
    import fcntl
    import os
    import tempfile
    run=run or begin_run(section,{})
    with (run/'results.json').open('x') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
    # 原始结果一旦完成不再改写。首次迁移将历史文件逐字节归档。
    with (ROOT/'.report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=ROOT/'ladder_results.json'
        latest=json.loads(path.read_text()) if path.exists() else {}
        if 'latest' not in latest:
            legacy=ROOT/'runs'/'legacy_before_R2_M0_05'
            legacy.mkdir(exist_ok=True)
            for name in ('ladder_results.json','bias_raw.jsonl','FIDELITY.md'):
                old=ROOT/name
                if old.exists() and not (legacy/name).exists():
                    (legacy/name).write_bytes(old.read_bytes())
            latest={'latest':{}}
        latest['latest'][section]=str(run.relative_to(ROOT))
        with tempfile.NamedTemporaryFile(mode='w',dir=ROOT,delete=False) as stream:
            json.dump(latest,stream,ensure_ascii=False,indent=2)
        os.replace(stream.name,path)
        result={key:json.loads((ROOT/value/'results.json').read_text()) for key,value in latest['latest'].items()}
        render(result)
    for p in run.iterdir():
        if p.is_file(): p.chmod(0o444)

def render(r):
    lines=['# R2-M0 保真度实测','', '本文件由测量脚本生成。原始逐次数据与源码哈希见 ladder_results.json 指向的不可变 runs 目录；接口说明见 README.md。运行环境：Codex 沙箱内。','']
    if 'cost' in r:
        lines+=['## 成本（秒）','','|级别|情形|wall 中位数 / p90|CPU 中位数 / p90|重编译次数|','|---|---|---|---|---|']
        for level,groups in r['cost']['summary'].items():
            for case,s in groups.items():
                lines.append(f"|{level}|{case}|{s['wall_s']['median']:.6g} / {s['wall_s']['p90']:.6g}|{s['cpu_s']['median']:.6g} / {s['cpu_s']['p90']:.6g}|{s['recompiled']}|")
        cpu_ratios={case:r['cost']['summary']['L3'][case]['cpu_s']['median']/r['cost']['summary']['L1'][case]['cpu_s']['median'] for case in r['cost']['summary']['L1']}
        lines+=['',f'L3/L1 CPU 中位数比：{cpu_ratios}。',f"L3/L1 wall 中位数比：{r['cost']['ratios']}。若小于5，总控需修正昂贵奖励论述；建议以L3调用次数控制预算，另报告CPU成本，或评估L4。",'']
    if 'bias' in r:
        lines+=['## 相对 L3 的绝对偏差','','判据为示例假设：超调<10%、调节时间<0.3s、末段误差<目标绝对值1%；调节带也取1%。null不可判定，绝不作为通过。误差仅统计两端均有限的配对，n与null一致率见JSON。','', '|级别|指标（原字段单位）|n|中位数|p90|最大|Spearman|','|---|---|---|---|---|---|---|']
        for level,s in r['bias']['summary'].items():
            for k,v in s['metrics'].items():
                lines.append(f"|{level}|{k}|{v['n']}|{v['median']}|{v['p90']}|{v['max']}|{v['spearman']}|")
            lines+=['',f"{level} 判定：{s['classification']}",'']
        lines+=['## L1 子步选择验证','','|限幅模式|子步|wall秒|末段转速rpm|末段转矩Nm|','|---|---|---|---|---|']
        for x in r['bias']['convergence']:
            lines.append(f"|{x['mode']}|{x['substeps']}|{x['wall_s']:.6g}|{x['metrics']['mean_speed_rpm']:.9g}|{x['metrics']['mean_torque_nm']:.9g}|")
        lines+=['','控制周期始终100µs，子步只改变RK4积分。此对比用于把积分误差与限幅差异分开；末段转矩受负载与摩擦平衡约束，转速更容易受电压可用量影响。不把标称步长收敛推广为全参数域保证。','']
        lines+=['## 最大偏差情形','','按L1/L2末段转速差/|目标|排名；各情形输入及全部指标见JSON。归因是物理机制解释，非逐例因果证明。','']
        for x in r['bias']['worst10']:
            lines.append(f"- 候选{x['index']}，归一化转速偏差{x['relative_speed_error']:.6g}：{x['reason']}")
        lines+=['','RL含义：限幅和死区会在电压边界系统性抬高低保真奖励；量化、滤波、多速率和延迟影响峰值及响应时间。不能把未调节的null填零，也不能把L0不可判定样本当成失败标签训练。高保真校核应覆盖低保真通过、接近电压边界及级间分歧大的候选。秩相关仅对有限配对有意义，必须同时报告缺失率。','']
    if 'stratified_bias' in r:
        lines+=['## 探索域分层偏差','',
            '假设分布与固定 seed 见运行 manifest 和 results。判据仅用于偏差测量的示例，不是奖励：超调<10%、调节时间<0.3s、末段误差<目标绝对值1%。失败保留在分母中；L0无动态判定。40 A仅为描述性统计阈值，不定义任务额定值。',
            '', '|层（每层样本数）|级别|判定一致率|低保真通过但L3未通过|status计数|峰值>40 A / 全样本|峰值未知 / 全样本|',
            '|---|---|---|---|---|---|---|']
        for name,group in r['stratified_bias']['strata'].items():
            for level,x in group['levels'].items():
                lines.append(f"|{name} ({group['n']})|{level}|{x['agreement']}|{x['low_pass_l3_fail']}|{x['status_counts']}|{x['over_40_fraction']}|{x['peak_unknown_fraction']}|")
        lines+=['','L3未通过包含 status失败或示例判据不满足；另在JSON报告低保真通过但L3 status失败数。电流失败样本不可推断峰值，单列未知比例；有限配对偏差及其样本数见JSON。零速奖励、电流包络留给R2-M1定义。','']
    (ROOT/'FIDELITY.md').write_text('\n'.join(lines)+'\n')
