"""v6 CPU 自检（S7）：解包后的可信根里，三族各一道训练段题（测试或正式密钥由环境提供；R2_CACHE_DIR 用独立目录）。
检查：v5 冻结 37、阶梯 v2（L1h）可编译运行、v6 出题与缓存、提示 v6（三变体，public 原样）、奖励 v6 的
低保真级（L1h，θ0=0）/ L3 单角度（轮换角）/ 验证稳健 / F-EST 主判据、格式非法与超长回答记 0 分、账本 v2 行可校验、预注册一致。
F-TUN 出题约 42 次 L3，其余各约 1–10 次；判分约 10 次 L3。"""
import json

from rl.harness import numpy_compat as _compat  # noqa: F401
from rl.harness.eval import source_manifest
from rl.v6 import tasks, reward as V, prompt as P, fidelity, prereg, ledger as L


def main():
    tasks.configure()
    source_manifest()                                    # 冻结 37 逐文件核对
    prereg.verify()
    from rl.v6 import l3check
    l3check.ensure('cpu_check')                          # V88：clang 与最短 L3
    lo = fidelity.lo_level()
    from tasks.generators_v6.baselines import classical
    train, _ = tasks.training_refs(1, 0)
    for family in tasks.FAMILIES:
        ref = [r for r in train if r['family'] == family and r['difficulty'] == 1][0]
        task, calls = tasks.generate(ref)
        for condition in P.VARIANT_OF:
            assert P.public_from_prompt(P.render_prompt(task['public'], condition))[0] == task['public']
        text = '推理\n```json\n' + json.dumps(classical(task['public'])) + '\n```'
        extra = dict(step=1, uid=tasks.uid(ref), sample_index=0, finish_reason='stop')
        jobs = ([(lo, 'single'), ('L3', 'single')] if family != 'F-EST' else [('main', 'main')])
        for level, mode in jobs:
            r = V.worker((ref, text, extra, level, mode))[-1]
            assert not r['infra_failure'], r
            L.validate_row(V.ledger_row(r, dict(extra, group_id='g', family=family), level, 'C-hi', False, 1, lo, 'cpu-check', 42),
                           signed=False)
            print(json.dumps(dict(family=family, level=level, generation_l3=calls, passed=r['passed'], reward=round(r['reward'], 4),
                                  theta0=r['theta0_rad'], l3_calls=r['l3_calls'], status=r['status'])))
        if family != 'F-EST':
            r = V.worker((ref, text, dict(extra, step=0, validation=True), 'L3', 'robust'))[-1]
            assert r['l3_kind'] == 'robust' and not r['infra_failure'], r
            print(json.dumps(dict(family=family, level='L3 robust', passed=r['passed'], l3_calls=r['l3_calls'])))
        for bad, finish in (('no block', 'stop'), ('```json\n{}\n```', 'length'), ('```json\n{"a":"' + 'x' * 5000 + '"}\n```', 'stop')):
            r = V.worker((ref, bad, dict(extra, finish_reason=finish), 'main' if family == 'F-EST' else lo,
                          'main' if family == 'F-EST' else 'single'))[-1]
            assert r['reward'] == 0.0, r
    print(f'v6 CPU 自检 PASS：冻结 37 + 预注册 + 三族 × (lo={lo}, L3 单角度, L3 稳健 / 主判据) + 非法输出')


if __name__ == '__main__':
    main()
