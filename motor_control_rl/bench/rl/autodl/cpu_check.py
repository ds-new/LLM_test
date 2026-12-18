"""仅三族各一题；测试密钥由调用环境提供，不创建密钥文件。"""
import json
from rl.harness import numpy_compat as _compat  # R6：唯一的 numpy<2 兼容实现，最早处导入
import numpy as np
from rl.harness.runtime import configure
from rl.harness.eval import source_manifest
from rl.harness.mock import respond
from rl.autodl.reward.reward_fn import score_attempts, worker  # noqa: F401
from rl.make_eval_sets import fingerprint

# 兼容旧调用名（CHANGELOG_PHASE1_verl 的 cpu_check.numpy_compat）；实现只在 rl/harness/numpy_compat.py。
numpy_compat = _compat.install


def main():
    if _compat.INSTALLED_ALIAS or numpy_compat():
        print(json.dumps(dict(numpy=np.__version__, note='np.trapezoid 缺失，已由 rl/harness/numpy_compat.py 补 np.trapz 别名')))
    configure()
    source_manifest()
    from tasks.generators import GENERATORS
    from tasks.generators.common import VERSION
    for family, generate in GENERATORS.items():
        task = generate(17,1)
        text = respond(task['public'],'classical',17)
        ref = dict(family=family,difficulty=1,seed=17,namespace=VERSION,key_fingerprint=fingerprint())
        for level in ('L0','L1','L2','L3'):
            rows = worker((ref,text,{'finish_reason':'stop'},level,False))
            last = rows[-1]
            assert last['reward']==int(last['passed'] and last['status']=='ok')
            assert last['status'] != 'infra_failure', last
            print(json.dumps(dict(family=family,level=level,passed=last['passed'],reward=last['reward'],status=last['status'])))
        for bad, finish in [('[{}]','stop'),('{}','length'),('{','stop')]:
            rows=worker((ref,bad,{'finish_reason':finish},'L3',False))
            assert rows[-1]['reward']==0
    print('freeze + 3 families x 4 levels + invalid outputs: PASS')

if __name__=='__main__':
    main()
