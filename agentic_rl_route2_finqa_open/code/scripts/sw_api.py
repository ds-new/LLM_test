import scienceworld, os, inspect
from scienceworld import ScienceWorldEnv
src = inspect.getsourcefile(ScienceWorldEnv); print('SRC', src)
import re
for l in open(src):
    if re.match(r'\s*(def |class )', l): print(l.rstrip()[:150])
env = ScienceWorldEnv('', envStepLimit=100)
env.load('boil', 0, '', generateGoldPath=True)
obs, info = env.reset()
print('== TASKDESC', env.get_task_description())
print('== OBS0', obs)
print('== LOOK', info['look'][:500])
print('== INV', info['inv'])
print('== POSSIBLE_ACTIONS', env.get_possible_actions())
print('== N_OBJECTS', len(env.get_possible_objects()), env.get_possible_objects()[:25])
print('== N_VALID', len(info['valid']), info['valid'][:12])
gold = env.get_gold_action_sequence(); print('== GOLD', len(gold), gold)
for i, a in enumerate(gold[:14]):
    obs, r, done, info = env.step(a)
    print('-- step', i + 1, '|', a, '| reward', r, 'score', info['score'], 'done', done, '| obs:', obs[:220].replace(chr(10), ' / '))
obs, r, done, info = env.step('eat the moon'); print('== BAD', repr(obs[:200]), r, info['score'])
print('== SIMPL', env.get_simplifications_used() if hasattr(env, 'get_simplifications_used') else None)
try: print('== SIMPL_OPTS', ScienceWorldEnv.__init__.__doc__)
except Exception as e: print(e)
