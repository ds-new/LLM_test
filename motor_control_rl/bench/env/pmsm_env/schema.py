"""工具 JSON Schema 与无额外依赖的严格输入检查。范围是接口保护边界，非硬件额定值。"""
import math

def number(lo,hi,description=''):
    return {'type':'number','minimum':lo,'maximum':hi,'description':description}

def obj(properties,required=()):
    return {'type':'object','properties':properties,'required':list(required),'additionalProperties':False}

def curve(unit,limit,default_kind):
    return obj({'kind':{'type':'string','enum':['step','ramp']},'initial':number(-limit,limit,unit),
                'final':number(-limit,limit,unit),'start_s':number(0,10),
                'ramp_s':number(0,10,'ramp 模式必须大于零')},['kind','final'])

GAIN_NAMES={'kp_d_v_per_a':1e4,'kp_q_v_per_a':1e4,'ki_current_v_per_a_s':1e7,
            'current_tracking_per_s':1e5,'kp_speed_a_per_rad_s':1e4,
            'ki_speed_a_per_rad':1e6,'speed_tracking_per_s':1e5}
SIM_SCHEMA=obj({'vdc_v':number(10,1500),'duration_s':number(1e-5,10),
    'control_step_s':number(1e-5,.0005),'substeps':{'type':'integer','minimum':1,'maximum':20},
    'voltage_limit_mode':{'type':'string','enum':['avg_sqrt3','switching_0p94']},
    'id_reference_a':number(-200,200),'iq_reference_limit_a':number(.1,200,'仅限制 iq*，非 dq 矢量或实际电流'),
    'speed_reference':curve('rpm',10000,'ramp'),'load_torque':curve('N·m，有符号；正值从机械方程中减去',200,'step'),
    'gains':obj({k:number(0,v) for k,v in GAIN_NAMES.items()})},['voltage_limit_mode'])

def finite_json(value):
    if value is None or isinstance(value,(str,bool)):
        return
    if isinstance(value,(int,float)):
        if not math.isfinite(value): raise ValueError('JSON 数值必须有限')
    elif isinstance(value,list):
        for x in value: finite_json(x)
    elif isinstance(value,dict):
        for k,x in value.items():
            if not isinstance(k,str): raise ValueError('JSON 键必须为字符串')
            finite_json(x)
    else: raise ValueError('必须为 JSON 类型')

def validate(value,schema,path='arguments'):
    finite_json(value)
    kind=schema.get('type')
    valid={'boolean':isinstance(value,bool),'object':isinstance(value,dict),'string':isinstance(value,str),
           'number':isinstance(value,(int,float)) and not isinstance(value,bool),
           'array':isinstance(value,list),'integer':isinstance(value,int) and not isinstance(value,bool)}
    if kind and not valid.get(kind,False): raise ValueError(f'{path}: 需要 {kind}')
    if 'enum' in schema and value not in schema['enum']: raise ValueError(f'{path}: 不支持的值')
    if kind in ('number','integer'):
        if not schema.get('minimum',-math.inf)<=value<=schema.get('maximum',math.inf): raise ValueError(f'{path}: 超范围')
    if kind=='string' and not schema.get('minLength',0)<=len(value)<=schema.get('maxLength',float('inf')): raise ValueError(f'{path}: 文本长度超范围')
    if kind=='array':
        if not schema.get('minItems',0)<=len(value)<=schema.get('maxItems',float('inf')): raise ValueError(f'{path}: 数组长度超范围')
        for item in value: validate(item,schema.get('items',{}),path+'[]')
    if kind=='object':
        props=schema.get('properties',{})
        if not set(schema.get('required',[]))<=value.keys(): raise ValueError(f'{path}: 缺少必填字段')
        if schema.get('additionalProperties') is False and value.keys()-props.keys(): raise ValueError(f'{path}: 未知字段')
        for k,v in value.items():
            if k in props: validate(v,props[k],path+'.'+k)

SWITCH_SCHEMA=obj({'vdc_v':number(10,600,'ADC 母线量程 V'),
    'target_speed_rpm':number(-10000,10000,'机械 rpm'), 'ramp_s':number(.0001,10),
    'load_torque_nm':number(-200,200,'有符号；正值从机械方程减去'),
    'load_time_s':number(0,10), 'duration_s':number(.0002,10),
    'deadtime_s':number(0,1e-6,'保留至少 0.5 us ADC 静置窗口'),
    'max_step_s':number(1e-7,5e-6),
    'gains':obj({k:number(0,v) for k,v in GAIN_NAMES.items()})})

SOURCE_SCHEMA=obj({name:{"type":"string","minLength":1,"maxLength":200000} for name in ("pmsm_control.h","pmsm_isr_adapter.h")},["pmsm_control.h","pmsm_isr_adapter.h"])
