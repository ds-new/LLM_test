"""可信驱动冒烟；仅保存成功标志与耗时。"""
import json
from pathlib import Path
import time
from pmsm_env.driver import make_env_for_task,TASKS


def main():
    results={}
    for path in sorted(TASKS.glob('T-*.json')):
        start=time.perf_counter(); ok=False
        try:
            env,public=make_env_for_task(path.stem)
            initial=env.reset(public)
            name='get_controller_source' if 'get_controller_source' in env.task['tool_profile'] else 'get_machine_params'
            obs,_,_=env.step({'name':name,'arguments':{}})
            ok=initial['ok'] and obs['ok']
        except (ValueError,OSError): pass
        results[path.stem]={'success':bool(ok),'elapsed_s':time.perf_counter()-start}
    (Path(__file__).parent/'m2-02-smoke.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'tasks':len(results),'passed':sum(r['success'] for r in results.values())}))
    if not all(r['success'] for r in results.values()): raise SystemExit(1)

if __name__=='__main__': main()
