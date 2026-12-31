"""工具注册：函数 + JSON Schema。预留工具采用相同 env/arguments 签名。"""
from dataclasses import dataclass
from .schema import SIM_SCHEMA, SWITCH_SCHEMA, obj, number, SOURCE_SCHEMA
from .params import machine_parameters
from .dq_model import simulate_dq
from .metrics import waveform_metrics
from .controller import get_source, compile_controller, ENV_ROOT, WORKSPACES, source_hash, checked_headers

@dataclass(frozen=True)
class Tool:
    function: object
    schema: dict

class ToolError(ValueError):
    def __init__(self,code,message):
        super().__init__(message); self.code=code

def _params(env,args):
    return {'nameplate':{'pole_pairs':4,'target_power_w':10000,'target_speed_rpm':3000,'status':'设计目标，非实机额定验证'}} if env.task.get('hide_machine_params') else machine_parameters()

def _simulate(env,args):
    token=env.episode_id
    result=simulate_dq(_plant=env._plant,**args)
    rid=env.register(token,result,'dq')
    return {'result_id':rid,'summary':{'samples':len(result['series']['time_s']),
        'final_speed_rpm':float(result['series']['speed_rpm'][-1])},'metadata':result['metadata']}

def _metrics(env,args):
    args=dict(args); rid=args.pop('result_id')
    if rid not in env.results: raise ToolError('unknown_result','仿真结果 id 不存在于当前 episode')
    result=env.results[rid]
    if args.pop('list_columns',False):
        if args: raise ValueError('列清单不接受窗口或其他参数')
        from .waveform import list_columns
        return {'result_id':rid,'columns':list_columns(result)}
    from .observation import blocked
    requested=args.get('columns',[])+args.get('metrics',[])
    if any(blocked(k,env._observation_profile) for k in requested):
        raise ToolError('observation_unavailable','请求的观测不可用')
    if not {'start_s','end_s'}<=args.keys(): raise ValueError('必须指定时间窗口')
    selected=args.pop('metrics',None)
    if 'columns' in args:
        if selected is not None: raise ValueError('不能同时请求列和指标')
        from .waveform import read_waveform
        return {'result_id':rid,'waveform':read_waveform(env.results[rid],**args)}
    if any(k in args for k in ('stride','offset','limit')): raise ValueError('分页须指定 columns')
    values=waveform_metrics(result,**args)
    if selected is not None:
        if any(k not in values for k in selected): raise ToolError('observation_unavailable','请求的观测不可用')
        values={k:values[k] for k in selected}
    return {'result_id':rid,'metrics':values}

def _submit(env,args):
    digest=None
    if 'controller_source' in args:
        from .schema import validate
        validate(args['controller_source'],SOURCE_SCHEMA)
        digest=source_hash(args['controller_source'])
        if digest!=env._compiled_hash: raise ValueError('提交源码必须与最终编译源码一致')
    env.done=True
    return {'submission':args,**({'candidate_hash':digest} if digest else {})}

def _switching(env,args):
    token=env.episode_id
    rid='switching'
    import uuid
    headers=None; digest=None
    if env._candidate_active or (WORKSPACES/env.episode_id).exists():
        source=get_source(env,{})
        headers=checked_headers(env,source['workspace_path']); digest=source['candidate_hash']
    result=env.run_switching(ENV_ROOT/'results'/env.episode_id/(rid+'-'+uuid.uuid4().hex),headers=headers,**args)
    rid=env.register(token,result,'switching')
    return {'result_id':rid,'controller_mode':'candidate' if headers else 'default','candidate_hash':digest,**{k:result[k] for k in ('summary','metadata','artifacts','build')}}

def _conventions(env,args):
    import json
    from pathlib import Path
    return {'conventions':json.loads(Path(__file__).with_name('conventions_v1.json').read_text())}

def _tool(name,description,parameters,fn):
    return Tool(fn,{'name':name,'description':description,'parameters':parameters})

REGISTRY={t.schema['name']:t for t in [
    _tool('get_conventions','读取冻结约定 v1 的公共子集与来源章节，不含参数真值',obj({}),_conventions),
    _tool('get_machine_params','读取基准电机、控制参数与来源；单位见字段名',obj({}),_params),
    _tool('simulate_dq','运行确定性 dq 平均模型；必须显式选择 voltage_limit_mode，在元数据回显；返回摘要与 id',SIM_SCHEMA,_simulate),
    _tool('read_waveform_metrics','按 result_id 查询：list_columns=true 列出可用列、单位、时间语义（无需窗口）；否则须 start_s/end_s，可选 columns 分页读波形或 metrics 指定指标。窗口 start_s<t≤end_s，默认算术均值',obj({
        'result_id':{'type':'string'},'list_columns':{'type':'boolean'},
        'metrics':{'type':'array','minItems':1,'maxItems':25,'items':{'type':'string'}},'start_s':number(0,10),'end_s':number(0,10),
        'columns':{'type':'array','minItems':1,'maxItems':25,'items':{'type':'string'}},
        'stride':{'type':'integer','minimum':1,'maximum':1000000},
        'offset':{'type':'integer','minimum':0,'maximum':1000000},
        'limit':{'type':'integer','minimum':1,'maximum':2000},
        'target_rpm':number(-10000,10000),'error_band_rpm':number(0,10000),
        'mean_method':{'type':'string','enum':['arithmetic','time_weighted']}},['result_id']),_metrics),
    _tool('submit','原样提交 JSON 对象并结束 episode；不在环境内判分',{'type':'object'},_submit),
    _tool('simulate_switching','运行 C 开关级仿真，返回摘要和日志路径',SWITCH_SCHEMA,_switching),
    _tool('get_controller_source','创建或读取当前 episode 控制代码工作区',obj({}),get_source),
    _tool('compile_and_test_controller','编译工作区控制头，运行公开测试与闭环回归',obj({'controller_source':SOURCE_SCHEMA,'workspace_path':{'type':'string'},'suite':{'type':'string','enum':['public']}}),compile_controller),
]}
