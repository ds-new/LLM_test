"""可信宿主入口；不得将本模块或隐藏目录开放给被测 agent。"""
from copy import deepcopy
import json
from pathlib import Path
import re
from .env import PMSMEnv, BUDGET_SCHEMA
from .params import load_params, validated_plant
from .schema import SOURCE_SCHEMA, validate
from .tools import REGISTRY

FEATURES=frozenset({'F-PARAM','F-WAVE','F-CODE','F-CANDIDATE'})
TASKS=Path(__file__).resolve().parents[2]/'tasks'
PUBLIC_FIELDS=('id','category','difficulty','title','prompt','submission_format','success_criteria')


def make_env_for_task(task_id,tasks_dir=TASKS,*,trust_mode='trusted'):
    """返回尚待 reset 的单 episode 环境及纯题面；变体选择固定且不对 agent 开放。"""
    try:
        if not isinstance(task_id,str) or not re.fullmatch(r'T-(TUN|DES|DBG|EST)-0[1-5]',task_id): raise ValueError()
        base=Path(tasks_dir).resolve()
        task=json.loads((base/(task_id+'.json')).read_text())
        if task['id']!=task_id or set(task['required_env_features'])-FEATURES: raise ValueError()
        def hidden(ref):
            if not isinstance(ref,str) or not ref.startswith('tasks/hidden/'+task_id+'/'): raise ValueError()
            path=(base/ref.removeprefix('tasks/')).resolve()
            if not path.is_relative_to(base/'hidden'/task_id): raise ValueError()
            return json.loads(path.read_text())
        # 检查全部依赖存在；只取明确字段，不把判分内容交给环境。
        assets={ref:hidden(ref) for ref in task['hidden_data']}
        config=task['env_config']
        public={k:deepcopy(task[k]) for k in PUBLIC_FIELDS}
        reset_task={**public,**{k:deepcopy(config[k]) for k in ('tool_profile','hide_machine_params','budget')}}
        reset_task['observation_profile']=deepcopy(config.get('observation_profile',{}))
        validate(reset_task['budget'],BUDGET_SCHEMA)
        if any(n not in REGISTRY for n in reset_task['tool_profile']): raise ValueError()
        initial=config.get('initial_controller_source')
        if initial is not None:
            source=assets[initial]; validate(source,SOURCE_SCHEMA)
            reset_task['initial_controller_source']=source
        if 'F-CODE' in task['required_env_features'] and initial is None: raise ValueError()
        plant=None
        if 'F-PARAM' in task['required_env_features']:
            grading=assets['tasks/hidden/'+task_id+'/grading.json']
            if 'machine_variant' in grading: plant=grading['machine_variant']
            elif grading.get('variants'):
                # 假设：交互 episode 固定使用列表最后一个组合；完整鲁棒集合由独立判分器执行。
                variant=grading['variants'][-1]; nominal,_=load_params()
                plant={'rs_ohm':nominal.rs_ohm*variant['rs_scale'],
                       'inertia_kgm2':nominal.inertia_kgm2*variant['inertia_scale']}
            else: raise ValueError()
            validated_plant(plant)
        env=PMSMEnv(trust_mode=trust_mode,_plant=plant,_task=reset_task)
        if env.done: raise ValueError()
        env.done=True; env._bound_started=False
        return env,public
    except (OSError,KeyError,TypeError,ValueError):
        raise ValueError('任务启动失败：规格、功能依赖或可信资产不可用') from None
