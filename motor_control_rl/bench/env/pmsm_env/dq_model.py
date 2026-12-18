"""常参数 dq + 数字 PI；NumPy 时序容器，标量 RK4 避免微小数组分配。

源算法：vendor/pmsm_foc/tools/foc.py。静止 αβ 保持、初始化和日志时刻遵循约定 v1。
"""
import math
from .execution import check_time
from dataclasses import asdict
import numpy as np
from .params import load_params
from .schema import SIM_SCHEMA, validate

COLUMNS=['time_s','speed_reference_rpm','speed_rpm','iq_a','id_a','iq_reference_a',
 'electromagnetic_torque_nm','load_torque_nm','vd_v','vq_v','voltage_requested_v',
 'voltage_applied_v','voltage_utilization','voltage_saturated','ia_a','ib_a','ic_a',
 'id_pi_integrator_v','iq_pi_integrator_v','speed_pi_integrator_a','duty_a','duty_b',
 'duty_c','mechanical_angle_rad','id_reference_a']

def _curve(spec,default):
    c={**default,**spec}
    if c['kind']=='ramp' and c['ramp_s']<=0: raise ValueError('斜坡持续时间必须为正')
    def value(t):
        # 保留原模型阶跃端点的浮点容差；负载仅在控制步起点取值并保持。
        fraction=float(t>=c['start_s']-1e-12) if c['kind']=='step' else min(1.,max(0.,(t-c['start_s'])/c['ramp_s']))
        return c['initial']+(c['final']-c['initial'])*fraction
    return value,c

def simulate_dq(*, _plant=None, **arguments):
    """返回 series（NumPy 列数组）和确定性 metadata；必须显式选择限幅模式并回显。

    步长为控制周期，RK4 子步为 control_step_s/substeps。曲线在控制步起点采样，
    允许仿真终点后的事件（尚未发生）；初态全零。电压/电流 PI 抗饱和为回算。
    """
    validate(arguments,SIM_SCHEMA)
    nominal,c=load_params(); m=_plant or nominal; g=asdict(c); g.update(arguments.get('gains',{}))
    dt=arguments.get('control_step_s',c.control_step_s); duration=arguments.get('duration_s',1.2)
    count=round(duration/dt); substeps=arguments.get('substeps',4)
    if count<1 or abs(count*dt-duration)>1e-10: raise ValueError('时长必须为控制周期的正整数倍')
    if count*substeps>1000000: raise ValueError('积分子步总数不能超过 1000000')
    vdc=arguments.get('vdc_v',c.vdc_v); mode=arguments['voltage_limit_mode']
    limit=vdc/math.sqrt(3)*(1 if mode=='avg_sqrt3' else c.switching_modulation_limit)
    iq_limit=arguments.get('iq_reference_limit_a',c.iq_reference_limit_a); id_ref=arguments.get('id_reference_a',0.)
    speed,speed_spec=_curve(arguments.get('speed_reference',{}),dict(kind='ramp',initial=0.,final=3000.,start_s=0.,ramp_s=.25))
    load,load_spec=_curve(arguments.get('load_torque',{}),dict(kind='step',initial=0.,final=31.830988618379067,start_s=.6,ramp_s=.25))
    rs,ld,lq,psi,p,j,b=m.rs_ohm,m.ld_h,m.lq_h,m.psi_f_wb,m.pole_pairs,m.inertia_kgm2,m.friction_nm_per_rad_s
    state=[0.]*8; z=[0.]*3; a=np.empty((count+1,len(COLUMNS))); h=dt/substeps
    def derivative(s,alpha,beta,tl):
        d,q,w,theta=s[:4]; angle=p*theta+math.pi/2; co=math.cos(angle); si=math.sin(angle)
        vd=co*alpha+si*beta; vq=-si*alpha+co*beta; we=p*w
        te=1.5*p*(psi*q+(ld-lq)*d*q)
        return ((vd-rs*d+we*lq*q)/ld,(vq-rs*q-we*(ld*d+psi))/lq,
                (te-tl-b*w)/j,w,1.5*(vd*d+vq*q),1.5*rs*(d*d+q*q),tl*w,b*w*w)
    for n in range(count+1):
        check_time()
        t=n*dt; d,q,w,theta=state[:4]; ref=speed(t); tl=load(t); error=ref*2*math.pi/60-w
        iq_raw=g['kp_speed_a_per_rad_s']*error+z[2]; iq_ref=max(-iq_limit,min(iq_limit,iq_raw))
        ed=id_ref-d; eq=iq_ref-q; we=p*w
        rd=g['kp_d_v_per_a']*ed+z[0]-we*nominal.lq_h*q; rq=g['kp_q_v_per_a']*eq+z[1]+we*(nominal.ld_h*d+nominal.psi_f_wb)
        norm=math.hypot(rd,rq); factor=min(1.,limit/max(norm,1e-30)); vd=rd*factor; vq=rq*factor
        angle=p*theta+math.pi/2; co=math.cos(angle); si=math.sin(angle)
        alpha=co*vd-si*vq; beta=si*vd+co*vq
        phase_v=(alpha,-alpha/2+math.sqrt(3)*beta/2,-alpha/2-math.sqrt(3)*beta/2)
        common=-(max(phase_v)+min(phase_v))/2
        ia=co*d-si*q; ibeta=si*d+co*q
        phase_i=(ia,-ia/2+math.sqrt(3)*ibeta/2,-ia/2-math.sqrt(3)*ibeta/2)
        applied=math.hypot(vd,vq)
        a[n]=[t,ref,w*60/(2*math.pi),q,d,iq_ref,1.5*p*(psi*q+(ld-lq)*d*q),tl,
              vd,vq,norm,applied,applied/(vdc/math.sqrt(3)),float(norm>limit),*phase_i,*z,
              *(.5+(v+common)/vdc for v in phase_v),theta,id_ref]
        if n==count: break
        z[0]+=dt*(g['ki_current_v_per_a_s']*ed+g['current_tracking_per_s']*(vd-rd))
        z[1]+=dt*(g['ki_current_v_per_a_s']*eq+g['current_tracking_per_s']*(vq-rq))
        z[2]+=dt*(g['ki_speed_a_per_rad']*error+g['speed_tracking_per_s']*(iq_ref-iq_raw))
        for _ in range(substeps):
            k1=derivative(state,alpha,beta,tl)
            k2=derivative([x+h*k/2 for x,k in zip(state,k1)],alpha,beta,tl)
            k3=derivative([x+h*k/2 for x,k in zip(state,k2)],alpha,beta,tl)
            k4=derivative([x+h*k for x,k in zip(state,k3)],alpha,beta,tl)
            state=[x+h*(u+2*v+2*w_+r)/6 for x,u,v,w_,r in zip(state,k1,k2,k3,k4)]
            if not all(math.isfinite(x) for x in state) or math.hypot(*state[:2])>1000:
                raise ValueError('不稳定的仿真状态')
    stored=.75*(ld*state[0]**2+lq*state[1]**2)+.5*j*state[2]**2
    energy=dict(zip(('input_energy_j','copper_loss_j','load_energy_j','friction_loss_j'),state[4:]))
    energy.update(stored_energy_j=stored,energy_residual_j=state[4]-sum(state[5:])-stored)
    return {'series':{k:a[:,i] for i,k in enumerate(COLUMNS)},'metadata':{
        'model':'dq_average','conventions':'CONVENTIONS.md v1','voltage_limit_mode':mode,
        'voltage_limit_v':limit,'vdc_v':vdc,'duration_s':duration,'control_step_s':dt,'substeps':substeps,
        **({'machine':asdict(m)} if _plant is None else {}),'gains':{k:g[k] for k in arguments.get('gains',{}) | {k:0 for k in g if k.startswith(('kp_','ki_')) or 'tracking' in k}},
        'speed_reference':speed_spec,'load_torque':load_spec,'id_reference_a':id_ref,'iq_reference_limit_a':iq_limit,
        'energy':energy,'sampling':'控制步起点；末行仅记录；静止坐标电压保持',
        'assumptions':['线性常参数','摩擦系数为假设','无死区、量化、铁耗；理想编码器','速度PI与电流PI同频'],
    }}
