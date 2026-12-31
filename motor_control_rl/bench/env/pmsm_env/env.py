"""有预算的 episode；错误以 JSON 观测返回，波形仅存内存。"""
from copy import deepcopy
import time
import uuid
import threading
from functools import wraps
from .execution import deadline

def serialized(fn):
    @wraps(fn)
    def wrapped(self,*a,**kw):
        with self._lock: return fn(self,*a,**kw)
    return wrapped
from .schema import validate, obj, number, finite_json
from .tools import REGISTRY, ToolError
from .observation import profile, filter_result

DEFAULT_BUDGET={'max_compile_wall_s':120.,'max_compiles':10,'max_tool_calls':50,'max_simulations':10,'max_simulation_wall_s':60.}
BUDGET_SCHEMA=obj({'max_compile_wall_s':number(0,3600),'max_compiles':{'type':'integer','minimum':0,'maximum':1000},'max_tool_calls':{'type':'integer','minimum':0,'maximum':10000},
    'max_simulations':{'type':'integer','minimum':0,'maximum':1000},'max_simulation_wall_s':number(0,3600)})

class PMSMEnv:
    def __init__(self,trust_mode='trusted', *, _plant=None, _task=None):
        from .params import validated_plant
        self._plant=validated_plant(_plant) if _plant is not None else None
        self._bound_task=deepcopy(_task)
        self._bound_started=False
        self._observation_profile=profile((_task or {}).get("observation_profile",{}))
        if trust_mode not in ('trusted','untrusted'): raise ValueError('无效 trust_mode')
        self.trust_mode=trust_mode
        self._lock=threading.RLock()
        self.reset(_task)

    @serialized
    def reset(self,task=None):
        """重置任务、内存波形和预算。task 可含 description、budget，其余任务字段原样保留。"""
        if self._bound_started:
            return {'ok':False,'error':{'code':'reset_forbidden','message':'可信驱动任务仅允许一个 episode'}}
        if self._bound_task is not None: task=deepcopy(self._bound_task)
        self.episode_id=uuid.uuid4().hex; self.compiles=0; self.compile_wall_s=0.; self.results={}; self.done=False; self.tool_calls=0; self.simulations=0; self.simulation_wall_s=0.
        self._candidate_active=False; self._compiled_hash=None; self._workspace_initialized=False
        self.task={}; self.budget=dict(DEFAULT_BUDGET)
        try:
            if task is None: task={}
            validate(task,{'type':'object'})
            if 'F-PARAM' in task.get('required_env_features',[]) and self._plant is None: raise ValueError('缺少可信 plant')
            if any(k in task for k in ('machine_variant','variants','plant','_plant')): raise ValueError('禁止普通任务注入 plant')
            validate(task.get('budget',{}),BUDGET_SCHEMA)
            if 'observation_profile' in task and self._bound_task is None: raise ValueError('观测策略只能由可信驱动传入')
            profile=task.get('tool_profile',list(REGISTRY))
            if not isinstance(profile,list) or any(n not in REGISTRY for n in profile): raise ValueError('无效 tool_profile')
            if not isinstance(task.get('hide_machine_params',False),bool): raise ValueError('hide_machine_params 必须为布尔值')
            initial=task.get('initial_controller_source')
            if initial is not None and (not isinstance(initial,dict) or set(initial)!={'pmsm_control.h','pmsm_isr_adapter.h'} or not all(isinstance(v,str) for v in initial.values())): raise ValueError('initial_controller_source 必须提供两个控制头的文本')
            self._candidate_active=initial is not None
            self.task=deepcopy(task); self.budget.update(task.get('budget',{}))
        except (ValueError,TypeError,OverflowError) as exc:
            self.done=True
            return {'ok':False,'error':{'code':'invalid_task','message':self.sanitize(str(exc))}}
        self._bound_started=self._bound_task is not None
        return {'ok':True,'episode_id':self.episode_id,'task':{k:deepcopy(v) for k,v in self.task.items() if k!='initial_controller_source'},'tools':[deepcopy(t.schema) for n,t in REGISTRY.items() if n in self.task.get('tool_profile',REGISTRY)],
                'budget':self._budget()}

    def _budget(self):
        return {**self.budget,'tool_calls':self.tool_calls,'simulations':self.simulations,
                'simulation_wall_s':self.simulation_wall_s,'compiles':self.compiles,'compile_wall_s':self.compile_wall_s}

    @serialized
    def step(self,tool_call):
        """每次未结束 episode 的尝试消耗调用次数，包括非法输入。

        锁内预留次数并绑定 episode；剩余 wall 预算传入统一执行器。
        失败也计费，超时不登记结果；reset 等待当前 step 结束。
        """
        start=None
        token=self.episode_id
        try:
            if self.done: raise ToolError('episode_done','episode 已结束')
            if self.tool_calls>=self.budget['max_tool_calls']: raise ToolError('budget_exceeded','工具调用次数预算耗尽')
            self.tool_calls+=1
            validate(tool_call,obj({'name':{'type':'string'},'arguments':{'type':'object'}},['name','arguments']))
            name=tool_call['name']; args=tool_call['arguments']
            if name not in REGISTRY: raise ToolError('unknown_tool','未知工具')
            if name not in self.task.get('tool_profile',REGISTRY): raise ToolError('tool_disabled','当前任务不允许此工具')
            tool=REGISTRY[name]; validate(args,tool.schema['parameters'])
            is_sim=name=='simulate_dq'
            if name=='compile_and_test_controller':
                if self.compiles>=self.budget['max_compiles'] or self.compile_wall_s>=self.budget['max_compile_wall_s']: raise ToolError('budget_exceeded','编译次数预算耗尽')
                self.compiles+=1
            if is_sim:
                if self.simulations>=self.budget['max_simulations'] or self.simulation_wall_s>=self.budget['max_simulation_wall_s']:
                    raise ToolError('budget_exceeded','仿真预算耗尽')
                self.simulations+=1; start=time.perf_counter()
            compile_start=time.perf_counter() if name=='compile_and_test_controller' else None
            try:
                remaining=(self.budget['max_compile_wall_s']-self.compile_wall_s if compile_start is not None else self.budget['max_simulation_wall_s']-self.simulation_wall_s if is_sim else float('inf'))
                with deadline(remaining): answer=tool.function(self,deepcopy(args))
                if token!=self.episode_id: raise ToolError('stale_episode','过期 episode 结果已丢弃')
            finally:
                if compile_start is not None: self.compile_wall_s+=time.perf_counter()-compile_start
            if start is not None:
                self.simulation_wall_s+=time.perf_counter()-start; start=None
                if self.simulation_wall_s>self.budget['max_simulation_wall_s']:
                    self.results.pop(answer['result_id'],None)
                    raise ToolError('budget_exceeded','累计仿真 wall time 超预算，结果已丢弃')
            answer=self.observe(filter_result(answer,self._observation_profile))
            finite_json(answer)
            obs={'ok':True,**answer}
        except (ValueError,TypeError,KeyError,OverflowError,ArithmeticError,OSError) as exc:
            obs={'ok':False,'error':{'code':getattr(exc,'code','invalid_arguments'),'message':'实验失败，请检查输入' if self._plant is not None or not all(self._observation_profile.values()) else self.sanitize(str(exc))}}
        finally:
            if start is not None: self.simulation_wall_s+=time.perf_counter()-start
        return obs,self.done,{'budget':self._budget()}

    @serialized
    def run_switching(self,output_dir,headers=None,**args):
        from .switching import simulate_switching
        if headers is not None and self.trust_mode!='trusted': raise ToolError('untrusted_code','需要隔离执行器，拒绝执行候选代码')
        if self.simulations>=self.budget['max_simulations'] or self.simulation_wall_s>=self.budget['max_simulation_wall_s']:
            raise ToolError('budget_exceeded','仿真预算耗尽')
        self.simulations+=1
        started=time.perf_counter()
        try:
            with deadline(self.budget['max_simulation_wall_s']-self.simulation_wall_s):
                result=simulate_switching(output_dir,headers,_plant=self._plant,**args)
        finally:
            self.simulation_wall_s+=time.perf_counter()-started
        if self.simulation_wall_s>self.budget['max_simulation_wall_s']:
            raise ToolError('budget_exceeded','累计仿真 wall time 超预算，结果未注册')
        return result

    def register(self,token,result,prefix):
        if token!=self.episode_id: raise ToolError('stale_episode','过期 episode 结果已丢弃')
        rid=prefix+'-'+uuid.uuid4().hex
        self.results[rid]=filter_result(result,self._observation_profile)
        return rid

    def sanitize(self,text):
        import re
        return re.sub(r'(?<![\w./])/(?:[^\s:<>"\']+/)+[^\s:<>"\']*', '/workspace/source', text)

    def observe(self,value):
        if isinstance(value,dict):
            return {k:(deepcopy(v) if k in ('controller_source','conventions') else self.observe(v)) for k,v in value.items() if not (self.task.get('hide_machine_params') and k in ('machine','control','gains','sources'))}
        if isinstance(value,list): return [self.observe(v) for v in value]
        if isinstance(value,str): return self.sanitize(value)
        return value
