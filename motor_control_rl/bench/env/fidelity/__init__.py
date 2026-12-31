"""R2 数值多保真接口。物理输出确定；审计时间及缓存状态不保证确定。"""
import math
import resource
import tempfile
import time
from pathlib import Path
from dataclasses import asdict
from pmsm_env.params import load_params, validated_plant, VENDOR
from pmsm_env.schema import SWITCH_SCHEMA, SIM_SCHEMA, obj, validate
from pmsm_env.dq_model import simulate_dq
from pmsm_env.metrics import waveform_metrics
from .native import simulate_switching, DEFAULTS

SUBMISSION_SCHEMA=obj({k:SIM_SCHEMA['properties'][k] for k in ('gains','id_reference_a')})
SCENARIO_SCHEMA=obj({**{k:v for k,v in SWITCH_SCHEMA['properties'].items() if k!='gains'},
    **{k:SIM_SCHEMA['properties'][k] for k in ('speed_reference','load_torque','iq_reference_limit_a')}})
METRICS=('mean_speed_rpm','mean_torque_nm','steady_state_error_rpm','speed_rmse_rpm',
         'overshoot_percent','rise_time_s','settling_time_s','voltage_saturation_fraction','peak_sampled_current_vector_a')
SERIES_COLUMNS=('id_a','iq_a','speed_rpm','vd_v','vq_v')

def cpu_time():
    return sum(getattr(resource.getrusage(w), k) for w in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN) for k in ('ru_utime','ru_stime'))

def normalize(scenario, submission):
    validate(scenario,SCENARIO_SCHEMA); validate(submission,SUBMISSION_SCHEMA)
    s=dict(scenario)
    for field,keys,kind in [('speed_reference',('target_speed_rpm','ramp_s'),'ramp'),('load_torque',('load_torque_nm','load_time_s'),'step')]:
        if field not in s: continue
        curve=s.pop(field)
        if any(k in s for k in keys): raise ValueError('曲线与标量别名冲突')
        if curve['kind']!=kind or curve.get('initial',0)!=0 or (field=='speed_reference' and curve.get('start_s',0)!=0):
            raise ValueError('统一接口支持零起点速度斜坡及零初值负载阶跃')
        s[keys[0]]=curve['final'];s[keys[1]]=curve.get('ramp_s',.25) if kind=='ramp' else curve.get('start_s',.6)
    c={**DEFAULTS,**s,**submission}
    validate({k:v for k,v in c.items() if k not in ('id_reference_a','iq_reference_limit_a')},SWITCH_SCHEMA)
    if abs(round(c['duration_s']/1e-4)*1e-4-c['duration_s'])>1e-10: raise ValueError('时长必须为100 µs整数倍')
    if c['duration_s']/c['max_step_s']>20_000_000: raise ValueError('积分数量超过保护上限')
    return c

def dq_arguments(c,level):
    return dict(vdc_v=c['vdc_v'],duration_s=c['duration_s'],gains=c['gains'],control_step_s=1e-4,
        substeps=1 if level=='L1' else 4,voltage_limit_mode='avg_sqrt3' if level=='L1' else 'switching_0p94',
        speed_reference=dict(kind='ramp',initial=0,final=c['target_speed_rpm'],start_s=0,ramp_s=c['ramp_s']),
        load_torque=dict(kind='step',initial=0,final=c['load_torque_nm'],start_s=c['load_time_s']),
        id_reference_a=c.get('id_reference_a',0),iq_reference_limit_a=c.get('iq_reference_limit_a',20))

def extract(result,duration):
    # 末段0.1s；短记录取后半段，严格开左闭右；不向C日志零时刻外推。
    end=min(duration,float(result['series']['time_s'][-1]))
    start=max(round(end-min(.1,end/2),12),float(result['series']['time_s'][0]))
    target=float(result['series']['speed_reference_rpm'][-1])
    return waveform_metrics(result,start,end,target_rpm=target,error_band_rpm=.01*abs(target))

def algebra(m,c):
    # 假设：终点参考/负载已达到稳态，理想积分调速；超出电压/电流可行域时不猜饱和解。
    n=c['target_speed_rpm']*min(c['duration_s']/c['ramp_s'],1)
    w=n*math.pi/30; d=c.get('id_reference_a',0)
    torque=(c['load_torque_nm'] if c['duration_s']>=c['load_time_s'] else 0)+m.friction_nm_per_rad_s*w
    kt=1.5*m.pole_pairs*(m.psi_f_wb+(m.ld_h-m.lq_h)*d)
    q=torque/kt if abs(kt)>1e-15 else None
    voltage=math.hypot(m.rs_ohm*d-m.pole_pairs*w*m.lq_h*q,m.rs_ohm*q+m.pole_pairs*w*(m.ld_h*d+m.psi_f_wb)) if q is not None else None
    feasible=q is not None and abs(q)<=c.get('iq_reference_limit_a',20) and voltage<=.94*c['vdc_v']/math.sqrt(3)
    metrics=dict.fromkeys(METRICS)
    if feasible: metrics.update(mean_speed_rpm=n,mean_torque_nm=torque,steady_state_error_rpm=0.)
    return metrics,dict(required_voltage_v=voltage,required_iq_a=q,steady_state_feasible=feasible,
        null_reason='L0 无动态轨迹；峰值/饱和比例/响应时间不可解析；不可行稳态均值也返回null',
        assumption='假设终点参考及负载已稳态，理想积分控制；有限时长均值仅为稳态近似，增益不影响L0')

def evaluate(plant,scenario,submission,level,*,strict=False,return_series: list[str] | None = None):
    """结构化结果；可选返回原始轨迹列，时间语义见 README / CONVENTIONS 11.1。

    return_series=None 保留旧结果结构；L0 或失败时请求的 series 为 None。
    strict 仅用于调试，失败时重抛原异常。
    """
    from .native import PhysicalFailure
    wall=time.perf_counter();cpu=cpu_time()
    audit=dict(compiled=False,cache_hit=False)
    status='ok';reason=None;metrics=None;metadata={};accepted=False;series=None
    try:
        if return_series is not None:
            if not isinstance(return_series,list) or any(
                not isinstance(col,str) or col not in SERIES_COLUMNS for col in return_series
            ): raise ValueError('return_series 必须是白名单列名列表：'+', '.join(SERIES_COLUMNS))
        if level not in ('L0','L1','L2','L3'): raise ValueError('未知保真级')
        m=load_params()[0] if plant is None else validated_plant(plant)
        c=normalize(scenario,submission)
        accepted=True
        if level=='L0': metrics,metadata=algebra(m,c)
        elif level in ('L1','L2'):
            try:
                r=simulate_dq(_plant=m,**dq_arguments(c,level))
            except ValueError as exc:
                if '不稳定' in str(exc) or '非有限' in str(exc): raise PhysicalFailure(str(exc)) from exc
                raise
            metrics=extract(r,c['duration_s']);metadata=r['metadata']
        else:
            root=VENDOR/'fidelity_runs';root.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                r=simulate_switching(Path(tmp)/'run',_plant=m,_audit=audit,**c)
                metrics=extract(r,c['duration_s']);metadata=r['metadata']
                metadata['build_key']=r['build']['key']
        if return_series is not None and level!='L0':
            series={col:r['series'][col].tolist() for col in ('time_s',*return_series)}
    except Exception as exc:
        if strict: raise
        status=('rejected_input' if not accepted and isinstance(exc,(ValueError,TypeError,KeyError))
                else 'physical_failure' if isinstance(exc,(PhysicalFailure,FloatingPointError,OverflowError)) else 'infra_failure')
        reason=f'{type(exc).__name__}: {exc}';metrics=None;series=None
    return dict(status=status,reason=reason,level=level,metrics=metrics,metadata=metadata,
                wall_s=time.perf_counter()-wall,cpu_s=cpu_time()-cpu,
                **audit,recompiled=audit['compiled'],l3_call=accepted and level=='L3',
                **({'series':series} if return_series is not None else {}))
