"""Digital PI FOC and averaged SVPWM; SI units, amplitude-invariant dq.

The plant uses FEM fundamental parameters, not a time-stepped FEM/PWM solve.
"""
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class Machine:
    rs: float
    ld: float
    lq: float
    psi: float
    pole_pairs: int
    inertia: float
    friction: float

    def validate(self):
        for x in (self.rs,self.ld,self.lq,self.psi,self.inertia):
            if not math.isfinite(x) or x<=0: raise ValueError('Positive finite machine parameters required')
        if not math.isfinite(self.friction) or self.friction<0 or self.pole_pairs<1:
            raise ValueError('Invalid friction or pole pairs')
        return self

def abc_to_dq(abc,theta):
    a,b,c=abc
    alpha=(2*a-b-c)/3; beta=(b-c)/math.sqrt(3)
    co,si=math.cos(theta),math.sin(theta)
    return np.array([co*alpha+si*beta,-si*alpha+co*beta])

def dq_to_abc(d,q,theta):
    co,si=math.cos(theta),math.sin(theta)
    alpha=co*d-si*q; beta=si*d+co*q
    return np.array([alpha,-alpha/2+math.sqrt(3)*beta/2,-alpha/2-math.sqrt(3)*beta/2])

def torque(id_,iq,m):
    return 1.5*m.pole_pairs*(m.psi*iq+(m.ld-m.lq)*id_*iq)

def derivative(state,vd,vq,load,m):
    id_,iq,w,theta=state; we=m.pole_pairs*w
    return np.array([(vd-m.rs*id_+we*m.lq*iq)/m.ld,
                     (vq-m.rs*iq-we*(m.ld*id_+m.psi))/m.lq,
                     (torque(id_,iq,m)-load-m.friction*w)/m.inertia,w])

def limit_voltage(vd,vq,bus_v):
    norm=math.hypot(vd,vq); limit=bus_v/math.sqrt(3)
    factor=min(1.,limit/max(norm,1e-30))
    return vd*factor,vq*factor,norm>limit

def svpwm(vd,vq,theta,bus_v):
    phase=dq_to_abc(vd,vq,theta)
    common=-(max(phase)+min(phase))/2
    return .5+(phase+common)/bus_v

COLUMNS=['time_s','speed_reference_rpm','speed_rpm','iq_a','id_a','iq_reference_a',
         'electromagnetic_torque_nm','load_torque_nm','vd_v','vq_v',
         'voltage_requested_v','voltage_applied_v','voltage_utilization','voltage_saturated',
         'ia_a','ib_a','ic_a','id_pi_integrator_v','iq_pi_integrator_v','speed_pi_integrator_a',
         'duty_a','duty_b','duty_c','mechanical_angle_rad','id_reference_a']

def controller_gains(m):
    wc=2*math.pi*200; ws=2*math.pi*8; kt=1.5*m.pole_pairs*m.psi
    return dict(current_bandwidth_hz=200,speed_natural_frequency_hz=8,
                kp_d=m.ld*wc,kp_q=m.lq*wc,ki_current=m.rs*wc,
                current_tracking_rate=wc,kp_speed=2*m.inertia*ws/kt,
                ki_speed=m.inertia*ws*ws/kt,speed_tracking_rate=ws)

def simulate(m,bus_v=400,target_rpm=3000,duration_s=1.,ramp_s=.25,
             load_time_s=.6,load_nm=31.8309886,current_limit_a=20,
             control_step_s=1e-4,substeps=4):
    m.validate()
    for name,x,lo,hi in [('bus_v',bus_v,10,1500),('target_rpm',target_rpm,0,10000),
                        ('duration_s',duration_s,.05,10),('ramp_s',ramp_s,.01,10),
                        ('load_time_s',load_time_s,0,10),('load_nm',load_nm,0,200),
                        ('current_limit_a',current_limit_a,.1,200),
                        ('control_step_s',control_step_s,1e-5,.0005)]:
        if isinstance(x,bool) or not math.isfinite(x) or not lo<=x<=hi:
            raise ValueError(f'Invalid {name}')
    if isinstance(substeps,bool) or not isinstance(substeps,int) or not 1<=substeps<=20:
        raise ValueError('substeps must be an integer in 1..20')
    if ramp_s>duration_s or load_time_s>duration_s: raise ValueError('Events exceed simulation duration')
    count=round(duration_s/control_step_s)
    if abs(count*control_step_s-duration_s)>1e-10: raise ValueError('Duration must be an integer number of control periods')
    g=controller_gains(m); z=np.zeros(3); state=np.zeros(4)
    a=np.empty((count+1,len(COLUMNS))); h=control_step_s/substeps
    # Ideal encoder: baseline rotor 0 has PM flux along +beta.
    for n in range(count+1):
        t=n*control_step_s; id_,iq,w,theta=state
        reference=target_rpm*min(t/ramp_s,1.)
        error=reference*2*math.pi/60-w
        iq_raw=g['kp_speed']*error+z[2]
        iq_ref=float(np.clip(iq_raw,-current_limit_a,current_limit_a))
        id_ref=0.; ed=id_ref-id_; eq=iq_ref-iq; we=m.pole_pairs*w
        raw_d=g['kp_d']*ed+z[0]-we*m.lq*iq
        raw_q=g['kp_q']*eq+z[1]+we*(m.ld*id_+m.psi)
        vd,vq,sat=limit_voltage(raw_d,raw_q,bus_v)
        electrical_theta=m.pole_pairs*theta+math.pi/2
        phase_i=dq_to_abc(id_,iq,electrical_theta)
        duties=svpwm(vd,vq,electrical_theta,bus_v)
        load=load_nm if t>=load_time_s-1e-12 else 0.
        a[n]=[t,reference,w*60/(2*math.pi),iq,id_,iq_ref,torque(id_,iq,m),load,
              vd,vq,math.hypot(raw_d,raw_q),math.hypot(vd,vq),math.hypot(vd,vq)/(bus_v/math.sqrt(3)),
              float(sat),*phase_i,z[0],z[1],z[2],*duties,theta,id_ref]
        if n==count: break
        z[:2]+=control_step_s*np.array([g['ki_current']*ed+g['current_tracking_rate']*(vd-raw_d),
                                       g['ki_current']*eq+g['current_tracking_rate']*(vq-raw_q)])
        z[2]+=control_step_s*(g['ki_speed']*error+g['speed_tracking_rate']*(iq_ref-iq_raw))
        # Voltage is sampled and held in stationary alpha/beta, as in a VSI.
        held_voltage=dq_to_abc(vd,vq,electrical_theta)
        def f(s):
            d,q=abc_to_dq(held_voltage,m.pole_pairs*s[3]+math.pi/2)
            return derivative(s,d,q,load,m)
        for _ in range(substeps):
            k1=f(state); k2=f(state+h*k1/2); k3=f(state+h*k2/2); k4=f(state+h*k3)
            state+=h*(k1+2*k2+2*k3+k4)/6
        if not np.isfinite(state).all() or np.linalg.norm(state[:2])>1000:
            raise RuntimeError('Unstable plant state')
    return a
