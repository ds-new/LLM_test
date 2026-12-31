#!/usr/bin/env python3
"""可信维护端规格检查；失败非零。不得在解答者权限中运行。"""
import collections,json,math,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;BENCH=ROOT.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(BENCH/'env'))
import jsonschema
from pmsm_env.tools import REGISTRY
from pmsm_env.env import BUDGET_SCHEMA

def read(path):
 def invalid(s):raise ValueError('非有限JSON:'+s)
 return json.loads(path.read_text(),parse_constant=invalid)
def hidden_path(ref):
 p=BENCH/ref
 if not p.resolve().is_relative_to((ROOT/'hidden').resolve()):raise ValueError('隐藏路径逃逸')
 if not p.is_file():raise ValueError('引用不存在: '+ref)
 return p

def check_task(task,schema):
 jsonschema.Draft202012Validator(schema).validate(task)
 prefix={'tuning':'TUN','design':'DES','debug':'DBG','estimation':'EST'}[task['category']]
 assert task['id'].startswith('T-'+prefix+'-'),'类别与ID不符'
 config=task['env_config'];profile=config['tool_profile']
 assert set(profile)<=set(REGISTRY),'引用不存在的工具'
 assert 'submit' in profile,'必须能够提交'
 assert 'get_conventions' in profile,'必须提供冻结约定'
 if task['id']=='T-TUN-01':assert set(profile)=={'get_machine_params','get_conventions','submit'}
 jsonschema.Draft202012Validator(BUDGET_SCHEMA).validate(config['budget'])
 jsonschema.Draft202012Validator.check_schema(task['submission_format'])
 assert task['submission_format'].get('additionalProperties') is False
 for ref in task['hidden_data']:hidden_path(ref)
 for ref in task['physics_notes']['evidence']:
  assert ref in task['hidden_data'],'证据须登记hidden_data'
 source=config['initial_controller_source']
 if source:
  assert source in task['hidden_data']
  text=read(hidden_path(source))
  assert set(text)=={'pmsm_control.h','pmsm_isr_adapter.h'} and all(isinstance(v,str) and v for v in text.values())
 assert bool(source)==(task['category']=='debug')
 if task['category']=='estimation':
  assert config['hide_machine_params']
  assert config.get('observation_profile')=={'true_energy':False,'true_torque':False},'估计题必须关闭真实能量与转矩'
  assert '必须显式选择' in task['prompt']
  assert not {'get_controller_source','compile_and_test_controller','simulate_switching'}&set(profile)
  assert {'F-PARAM','F-WAVE'}<=set(task['required_env_features'])
 prompt=task['prompt']
 assert 'tasks/hidden' not in prompt and 'repair.json' not in prompt,'题面包含隐藏路径'
 grading=read(hidden_path(f'tasks/hidden/{task["id"]}/grading.json'))
 # 显式登记答案数字/故障表达式；不误把公开工况、容差等当作泄漏。
 literals=grading.get('protected_literals',[])
 assert literals,'隐藏关键字登记不能为空'
 for literal in literals:assert literal not in prompt,'题面泄漏登记的隐藏字面量'
 numeric_tokens=[float(x) for x in re.findall(r'(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?',prompt)]
 for value in grading.get('machine_variant',{}).values():
  assert not any(math.isclose(value,n,rel_tol=1e-9,abs_tol=1e-12) for n in numeric_tokens),'题面以其他格式泄漏真值'
 if task['required_env_features'] and task['physics_notes']['verification_status']=='verified':
  evidence=grading.get('e2e_verification',{})
  assert evidence.get('pass') is True,'功能依赖题须有实际端到端通过证据'
  assert evidence.get('budget',{}).get('tool_calls',0)>0,'缺少工具调用预算证据'
  for used,limit in [('tool_calls','max_tool_calls'),('simulations','max_simulations'),('compiles','max_compiles'),('simulation_wall_s','max_simulation_wall_s'),('compile_wall_s','max_compile_wall_s')]:
   assert evidence['budget'][used]<=config['budget'][limit],'端到端证据超出当前任务预算'
 return True

def main():
 schema=read(ROOT/'schema.json');jsonschema.Draft202012Validator.check_schema(schema)
 files=sorted(ROOT.glob('T-*.json'));tasks=[read(p) for p in files]
 assert len(tasks)==20,'应恰好20个任务'
 assert len({t['id'] for t in tasks})==20,'ID重复'
 assert collections.Counter(t['category'] for t in tasks)==dict.fromkeys(['tuning','design','debug','estimation'],5),'每类应5个'
 for p,t in zip(files,tasks):
  assert p.stem==t['id'];check_task(t,schema)
 for cat in ['tuning','design','debug','estimation']:
  assert {'easy','medium','hard'} <= {t['difficulty'] for t in tasks if t['category']==cat}
 # 验证检查器确实拒绝隐蔽配置错误/泄漏，不只证明正例通过。
 import copy
 for mutation in ('missing','tool','leak','schema','e2e','observation','conventions'):
  bad=copy.deepcopy(tasks[0])
  if mutation=='missing':bad['hidden_data'].append('tasks/hidden/not-present.json')
  elif mutation=='tool':bad['env_config']['tool_profile'].append('nonexistent_tool')
  elif mutation=='leak':bad['prompt']+=' tasks/hidden/secret'
  elif mutation=='schema':bad['difficulty']='impossible'
  elif mutation=='e2e':bad['env_config']['budget']['max_tool_calls']=1
  elif mutation=='conventions':bad['env_config']['tool_profile'].remove('get_conventions')
  else:
   bad=copy.deepcopy(next(t for t in tasks if t['category']=='estimation'));bad['env_config']['observation_profile']['true_energy']=True
  try:check_task(bad,schema)
  except (AssertionError,ValueError,jsonschema.ValidationError):pass
  else:raise AssertionError('校验器未拒绝负例: '+mutation)
 counts=collections.Counter(t['physics_notes']['verification_status'] for t in tasks)
 print('PASS: 20 tasks; 每类5个; schema/引用/工具/隔离字面量/7个负例全部通过')
 print('验证状态:',dict(counts))
 for cat in ['tuning','design','debug','estimation']:print(cat,dict(collections.Counter(t['difficulty'] for t in tasks if t['category']==cat)))
if __name__=='__main__':
 try:main()
 except Exception as e:print('FAIL:',str(e),file=sys.stderr);sys.exit(1)
