"""只读加载 vendor 参数；冻结数据类。摩擦和外部惯量来自假设。"""
from dataclasses import dataclass, asdict
import json
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[2] / 'vendor'

@dataclass(frozen=True)
class MachineParams:
    rs_ohm: float
    ld_h: float
    lq_h: float
    psi_f_wb: float
    pole_pairs: int
    inertia_kgm2: float
    friction_nm_per_rad_s: float

@dataclass(frozen=True)
class ControlParams:
    vdc_v: float
    kp_d_v_per_a: float
    kp_q_v_per_a: float
    ki_current_v_per_a_s: float
    current_tracking_per_s: float
    kp_speed_a_per_rad_s: float
    ki_speed_a_per_rad: float
    speed_tracking_per_s: float
    iq_reference_limit_a: float
    control_step_s: float
    switching_modulation_limit: float
    switching_speed_loop_divider: int

def load_params():
    """返回 (电机, 控制)；检查两份副本电机一致，不调用原工程。"""
    identification=json.loads((VENDOR/'pmsm_foc/identification/summary.json').read_text())
    config=json.loads((VENDOR/'pmsm_svpwm_native/configuration.json').read_text())
    m=identification['machine']
    if m != config['machine']:
        raise ValueError('vendor 两份电机参数不一致')
    p=config['controller_parameters']
    return (MachineParams(*(m[k] for k in ('rs','ld','lq','psi','pole_pairs','inertia','friction'))),
            ControlParams(config['dc_bus_v'],*p[6:14],p[5],p[14],p[16]))

def machine_parameters():
    m,c=load_params()
    return {'machine':asdict(m),'control':asdict(c),'conventions':'CONVENTIONS.md v1',
            'assumptions':['friction_nm_per_rad_s 为假设','外部负载惯量为零（假设）'],
            'sources':['vendor/pmsm_foc/identification/summary.json','vendor/pmsm_svpwm_native/configuration.json']}


def validated_plant(overrides):
    """可信构造入口；只接受已知物理字段，错误不含输入值。"""
    import math
    from dataclasses import replace
    nominal,_=load_params()
    if not isinstance(overrides,dict) or not overrides or set(overrides)-set(asdict(nominal)):
        raise ValueError('无效可信 plant')
    for k,v in overrides.items():
        if isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or v<0 or (k!='friction_nm_per_rad_s' and v==0):
            raise ValueError('无效可信 plant')
    if overrides.get('pole_pairs',4)!=4: raise ValueError('当前模型仅支持冻结极对数')
    return replace(nominal,**overrides)
