"""强制对照基线的预注册搜索（S5；V22/V30/V37）。**只在 AutoDL、正式密钥的 dev 上运行**（V43）；云端只用替身判分测流程。

规则（写进 PREREG_v6）：
- 只用 dev 题面与 dev 上的判分反馈；**候选池不含任何见证**（hidden.reference 不读；本模块只把 public 交给基线函数）。
- 筛选用 L3 单角度（θ0=0）通过数（并列看截断到 ±3 的平均 u），终选用 dev 上 K=3 稳健口径。
- 族与预算（与出题人 tun3_search 相同的形状，去掉"见证当常数"）：
  * 固定变换 xf (a_kp, a_ki, a_st, a_wc)：8 个手选 + 32 个对数均匀随机（种子 20261127），前 2 名坐标下降 2 轮（步长 ×1.25/×0.8）；
  * 常数：2 个手选（经典结构 × (1.2,0.2,st=1,wc=2)、(1.2,0.5,1,1)，bench 标称）+ dev 中位/四分位 J 上的经典结构变体 3 个 +
    最优 xf 在中位 J 标称上的常数版 1 个 + 32 个对数均匀随机，前 3 名坐标下降 2 轮（×1.4/×0.7）；
  * 由已评估的常数池派生：const_by_d（各档单角度最好的常数）、jtable（dev 标称 J 的三个四分位点分 4 箱，各箱最好的常数）、
    xf_by_d（各档最好的 xf）。
  * best_low_info = {best_const, jtable, const_by_d} 中 dev 稳健通过数最多者（并列取前者）。
- 输出 controls_formal.json（rl.v6.controls.load_table 的格式；provenance.witness_used = false、评估次数、种子、dev 清单摘要）。
预算（V61，硬上限）：L3_CAP = 20,000 次 L3（含终选稳健）。估计约 (40+8+40+16+38+24)≈170 个候选 × dev F-TUN 100 题 ≈ 1.7 万次
L3 单角度 + 终选稳健 5 × 100 × K(3) = 1,500 次（未实测）。实现：开始时为终选稳健预留 5 × 题数 × K 次；每个候选评估前按
"题数 × 已观测的每题最大 L3 次数（初始单角度 1、稳健 K）"估计用量，若会超过 L3_CAP − 预留，则按固定顺序截断搜索
（provenance.truncated 记录截断点；之后不再评估新候选），用已评估的候选池继续派生与终选。任何时候实际累计 > L3_CAP 即抛
BudgetExceeded（不输出表格）。截断不改变规则与顺序，只少评估排在后面的候选。
"""
import argparse
import hashlib
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rl.v6 import controls as B

XF_LO, XF_HI = [0.1, 0.02, 0.2, 0.25], [8, 8, 3, 4]
CONST_LO = [0.1, 0.1, 1, 50, 0.02, 0.5, 5]
SEED = 20261127
L3_CAP = 20000            # V61：强制对照基线搜索的 L3 硬上限（与 PREREG_v6.mandatory_baselines.search_families.l3_cap 绑定测试）
FINAL_NAMES = ('best_const', 'jtable', 'const_by_d', 'best_xf', 'xf_by_d')


class SearchTruncated(Exception):
    """搜索阶段的预算用完（按固定顺序截断，不是错误）。"""


class BudgetExceeded(RuntimeError):
    """实际 L3 累计超过硬上限：拒绝输出。"""


def _score_one(arg):
    ref, sub_json, robust = arg
    from rl.v6 import tasks, l3check
    import verifiers.generated_v6 as V
    tasks.configure()
    l3check.ensure('baseline_search.worker')   # V88：每个判分进程一次
    task = tasks.reconstruct(ref, splits=('dev',))
    if robust:
        r = V.robust_score(task, sub_json)
        return bool(r['robust_passed']), r['u_mean'], r['l3_calls']
    r = V.score(task, sub_json, 'L3', 0.0)
    return bool(r['passed']), r['u_min'], r['l3_calls']


class Evaluator:
    def __init__(self, items, scorer=None, workers=1, cap=L3_CAP):
        """items: [(ref, public)]（dev 的 F-TUN 题）。scorer(arg) 可注入替身（测试）。cap：L3 硬上限（V61）。"""
        self.items, self.memo, self.calls = items, {}, 0
        self.scorer = scorer or _score_one
        self.workers = workers
        self.cap = int(cap)
        self.k = max(len(p['robust_acceptance']['initial_mechanical_angles_rad']) for _, p in items)
        self.per_item = {False: 1, True: self.k}          # 每题 L3 次数的已观测最大值（估计用）
        self.reserve = len(FINAL_NAMES) * len(items) * self.k
        self.search_limit = self.cap - self.reserve
        if self.search_limit <= 0:
            raise ValueError(f'L3 上限 {self.cap} 不足以覆盖终选稳健预留 {self.reserve}')
        self.truncated = None

    def account(self, res, robust):
        for _, _, c in res:
            self.calls += c
            self.per_item[robust] = max(self.per_item[robust], c)
        if self.calls > self.cap:
            raise BudgetExceeded(f'强制对照基线搜索实际 L3 {self.calls} > 上限 {self.cap}（V61），拒绝输出')

    def run(self, kind, x, robust=False, subset=None):
        key = (kind, tuple(round(v, 9) for v in x), robust, subset)
        if key in self.memo:
            return self.memo[key]
        if self.truncated:
            raise SearchTruncated(self.truncated)
        items = [it for it in self.items if subset is None or subset(it[1])]
        need = len(items) * self.per_item[robust]
        if self.calls + need > self.search_limit:
            self.truncated = f'{kind} {list(x)}：已用 {self.calls} + 估计 {need} > 搜索额度 {self.search_limit}（上限 {self.cap} − 终选预留 {self.reserve}）'
            raise SearchTruncated(self.truncated)
        subs = [json.dumps(B.xf(p, x) if kind == 'xf' else B.const(p, x)) for _, p in items]
        args = [(ref, s, robust) for (ref, _), s in zip(items, subs)]
        mapper = map if self.workers <= 1 else ProcessPoolExecutor(max_workers=self.workers).map
        res = list(mapper(self.scorer, args))
        self.account(res, robust)
        rec = dict(kind=kind, x=list(x), robust=robust, n=len(res), passed=sum(p for p, _, _ in res),
                   per=[(p, u, it[1]['difficulty'], it[1]['nominal']['inertia_kgm2']) for (p, u, _), it in zip(res, items)])
        rec['obj'] = rec['passed'] + 0.01 * sum(max(-3, min(3, u)) if u is not None else -3 for p, u, _, _ in rec['per']) / max(1, rec['n'])
        self.memo[key] = rec
        return rec


def coord(E, kind, start, steps, lo, hi, passes=2):
    best = E.run(kind, start); cur = list(start)
    for _ in range(passes):
        improved = False
        for i in range(len(cur)):
            for f in steps:
                x = list(cur); x[i] = min(max(x[i] * f, lo[i]), hi[i])
                r = E.run(kind, x)
                if r['obj'] > best['obj'] + 1e-9:
                    best, cur, improved = r, x, True
        if not improved:
            break
    return best


def _sub_score(rec, pred):
    sel = [(p, u) for p, u, d, J in rec['per'] if pred(d, J)]
    return sum(p for p, _ in sel) + 0.01 * sum(max(-3, min(3, u)) if u is not None else -3 for _, u in sel) / max(1, len(sel))


def search(items, scorer=None, workers=1, seed=SEED, cap=L3_CAP):
    from tasks.generators_v6.common import NOMINAL
    rnd = random.Random(seed)
    E = Evaluator(items, scorer, workers, cap)
    bounds = items[0][1]['gain_bounds']
    hi = [bounds[k][1] for k in B.GAINS]
    # 随机候选先全部抽好（截断不改变随机数序列）
    xs = [(1, 1, 1, 1), (1.2, .5, 1, 1), (1.2, .2, 1, 2), (1.2, .4, 1, 1), (1.4, .6, 1, 1), (1, .5, 1, 1), (1.5, .2, 1, 2), (1, .2, 1, 2)]
    xs += [tuple(math.exp(rnd.uniform(math.log(l), math.log(h))) for l, h in zip(XF_LO, XF_HI)) for _ in range(32)]
    const_random = [[math.exp(rnd.uniform(math.log(l), math.log(h))) for l, h in zip(CONST_LO, hi)] for _ in range(32)]
    singles = lambda kind: [r for r in E.memo.values() if r['kind'] == kind and not r['robust']]
    try:
        # xf
        for x in xs:
            E.run('xf', x)
        for r in sorted(singles('xf'), key=lambda r: -r['obj'])[:2]:
            coord(E, 'xf', r['x'], (1.25, 0.8), XF_LO, XF_HI)
        best_xf = max(singles('xf'), key=lambda r: r['obj'])
        # 常数（不含见证）
        Js = sorted(p['nominal']['inertia_kgm2'] for _, p in items)
        pub = dict(gain_bounds=bounds)
        vec = lambda g: [g[k] for k in B.GAINS]
        seeds = [vec(B.mult(dict(pub, nominal=dict(NOMINAL)), 1.2, .2, 2.0)), vec(B.mult(dict(pub, nominal=dict(NOMINAL)), 1.2, .5, 1.0))]
        for q in (0.25, 0.5, 0.75):
            seeds.append(vec(B.mult(dict(pub, nominal=dict(NOMINAL, inertia_kgm2=Js[int(len(Js) * q)])), 1.2, .5, 1.0)))
        seeds.append(vec(B.xf(dict(pub, nominal=dict(NOMINAL, inertia_kgm2=Js[len(Js) // 2])), best_xf['x'])['gains']))
        seeds += const_random
        for sd in seeds:
            E.run('const', sd)
        for r in sorted(singles('const'), key=lambda r: -r['obj'])[:3]:
            coord(E, 'const', r['x'], (1.4, 0.7), CONST_LO, hi)
    except SearchTruncated:
        pass
    if not singles('xf') or not singles('const'):
        raise BudgetExceeded('L3 上限内未能评估到 xf 与常数两族的候选：' + str(E.truncated))
    Js = sorted(p['nominal']['inertia_kgm2'] for _, p in items)
    best_xf = max(singles('xf'), key=lambda r: r['obj'])
    best_const = max(singles('const'), key=lambda r: r['obj'])
    const_by_d = {str(d): max(singles('const'), key=lambda r: _sub_score(r, lambda dd, J: dd == d))['x'] for d in range(1, 6)}
    xf_by_d = {str(d): max(singles('xf'), key=lambda r: _sub_score(r, lambda dd, J: dd == d))['x'] for d in range(1, 6)}
    edges = [Js[int(len(Js) * q)] for q in (0.25, 0.5, 0.75)]
    binof = lambda J: sum(J > e for e in edges)
    jconsts = [max(singles('const'), key=lambda r: _sub_score(r, lambda dd, J: binof(J) == b))['x'] for b in range(4)]
    table = dict(best_const=best_const['x'], const_by_d=const_by_d, jtable=dict(edges=edges, consts=jconsts),
                 best_xf=best_xf['x'], xf_by_d=xf_by_d, best_low_info=None)
    # 终选：dev 稳健口径（低信息三者），记录通过数；用量已在开始时预留
    search_calls = E.calls
    robust = {}
    for name in FINAL_NAMES:
        n = p = 0; res = []
        for ref, pub_i in items:
            sub = json.dumps(B.searched(name, dict(table, best_low_info='best_const'), pub_i))
            r = E.scorer((ref, sub, True)); res.append(r); n += 1; p += r[0]
        E.account(res, True)
        robust[name] = dict(passed=p, n=n)
    table['best_low_info'] = max(('best_const', 'jtable', 'const_by_d'), key=lambda k: (robust[k]['passed'], -('best_const', 'jtable', 'const_by_d').index(k)))
    table['provenance'] = dict(witness_used=False, seed=seed, single_angle_candidates=len(E.memo), l3_calls=E.calls,
                               l3_cap=E.cap, l3_search=search_calls, l3_final_robust=E.calls - search_calls, final_reserve=E.reserve,
                               truncated=E.truncated, dev_robust=robust,
                               rule='rl/v6/baseline_search.py 文档串；PREREG_v6.mandatory_baselines')
    return table


def main():
    from rl.v6 import tasks
    p = argparse.ArgumentParser()
    p.add_argument('--eval-set', type=Path, default=Path('rl/eval_sets_v6/dev.json'))
    p.add_argument('--out', type=Path, default=B.TABLE_PATH)
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    tasks.configure()
    from rl.v6 import l3check
    l3check.ensure('baseline_search')           # V88：搜索前确认 L3 可用
    m = tasks.validate_manifest(json.loads(a.eval_set.read_text()))
    if m['split'] != 'dev':
        raise SystemExit('只允许在 dev 上搜索（V30）')
    refs = [tasks.make_ref(r['family'], r['difficulty'], r['seed']) for r in m['samples'] if r['family'] == 'F-TUN']
    items = [(r, tasks.reconstruct(r, splits=('dev',))['public']) for r in refs]
    table = search(items, workers=a.workers)
    table['provenance'].update(eval_set_sha256=hashlib.sha256(a.eval_set.read_bytes()).hexdigest(), key_kind=m['key_kind'],
                               key_fingerprint=m['key_fingerprint'])
    if a.out.exists():
        raise SystemExit(f'{a.out} 已存在，禁止覆盖')
    a.out.write_text(json.dumps(table, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(table['provenance'], ensure_ascii=False))


if __name__ == '__main__':
    main()
