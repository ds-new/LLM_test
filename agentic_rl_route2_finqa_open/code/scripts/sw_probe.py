import time, json, statistics as st
from scienceworld import ScienceWorldEnv
def g(o, *names):
    for n in names:
        if hasattr(o, n): return getattr(o, n)
    raise AttributeError(names)
env = ScienceWorldEnv('', envStepLimit=200)
tasks = list(g(env, 'get_task_names', 'getTaskNames')())
print('n_tasks', len(tasks))
tot = {'train': 0, 'dev': 0, 'test': 0}; rows = []
for t in tasks:
    g(env, 'load')(t, 0, '', generateGoldPath=True)
    tr = list(g(env, 'get_variations_train', 'getVariationsTrain')()); dv = list(g(env, 'get_variations_dev', 'getVariationsDev')()); te = list(g(env, 'get_variations_test', 'getVariationsTest')())
    tot['train'] += len(tr); tot['dev'] += len(dv); tot['test'] += len(te)
    L = []; ok = 0; obs_chars = []; nvalid = []; dt = []
    for v in tr[:3]:
        g(env, 'load')(t, v, '', generateGoldPath=True)
        obs, info = env.reset()
        gold = list(g(env, 'get_gold_action_sequence', 'getGoldActionSequence')())
        L.append(len(gold)); score = 0
        for a in gold:
            t0 = time.time(); obs, r, done, info = env.step(a); dt.append(time.time() - t0)
            obs_chars.append(len(obs)); score = info.get('score', score)
            if done: break
        ok += int(score == 100)
        try: nvalid.append(len(info.get('valid', [])))
        except Exception: pass
    rows.append((t, len(tr), len(dv), len(te), L, ok, round(st.mean(obs_chars)) if obs_chars else 0, max(obs_chars) if obs_chars else 0, round(1000 * st.mean(dt), 1) if dt else 0))
    print('%-45s train %4d dev %4d test %4d gold_len %s gold_ok %d/%d obs_chars mean %d max %d ms/step %.1f' % rows[-1][:4] + (rows[-1][4], rows[-1][5], len(L)) + rows[-1][6:]) if False else print(rows[-1])
print('TOTAL', tot)
allL = [x for r in rows for x in r[4]]
print('gold_len min/median/max', min(allL), st.median(allL), max(allL))
g(env, 'load')(tasks[0], 0, '', generateGoldPath=True); obs, info = env.reset()
print('TASKDESC', g(env, 'get_task_description', 'getTaskDescription')()[:300])
print('OBS0', obs[:600].replace(chr(10), ' | '))
print('INFO_KEYS', sorted(info.keys()))
print('PROBE_DONE')
