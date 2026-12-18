"""v6.2：由实验目录下的评测原始记录计算各项输出（AutoDL 端 rl.v6.stages 写盘与验收端 rl.v6.collect.verify 重算共用同一份实现）。
不依赖 pipeline、不访问模型或题面，只读已签名的评测目录。

目录约定（标签见 rl.v6.stages；分布口径目录名 = 原口径标签 + '-t1'，rl.v6.settings.dist_label）：
  先导：pre-hi/dev、pilot-post/dev（原口径）与 pre-hi-t1/dev、pilot-post-t1/dev（分布口径）；
        重判目录 pre-hi-t1-rj<N>/dev、pilot-post-t1-rj<N>/dev（N = 1…3；invalid 的补救，rl.v6.rejudge 生成）；
  主实验：pre-<v>/{test,ood}、pre-<v>-t1/test；post-<条件>-<种子>/{dev,test,ood}、post-<条件>-<种子>-t1/test；
  N1：post-<条件>-<种子>-s<步数>-t1/test（C-hi、C-lo 的第 50、100 步检查点）。

先导判据 pilot_gate（第二轮）：先做合规性核对（rl.v6.collect：模型评测与身份、规范清单、limit 为空、签名链、派生量、重判目录），
再重算 pre 侧条件并与落盘的 pilot_pre_check.json 比对，最后逐个重判级别算 G1。服务器端（gate.decide62、stages.pilot_accepted）
与验收端（collect.verify）调用的是同一个函数。
"""
import json
from pathlib import Path

from rl.v6 import gate, stats, stats62
from rl.v6 import settings as T

CONDITIONS = ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')
N1_CONDITIONS = ('C-hi', 'C-lo')
N1_INTERMEDIATE = tuple(s for s in stats62.N1_STEPS if s != T.MAIN_STEPS)      # (50, 100)；第 150 步即最终 adapter
PILOT_SPLIT = 'dev'
PILOT_SPLITS = (PILOT_SPLIT,)
PILOT_T0 = ('pre-hi', 'pilot-post')                                            # 原口径：pre、post
PILOT_DIST = (T.dist_label('pre-hi'), T.dist_label('pilot-post'))              # 分布口径：pre、post（G1 的输入）


def read_eval(root, label, split):
    return [json.loads(x) for x in (Path(root) / label / split / 'samples.jsonl').read_text().splitlines() if x.strip()]


def rejudge_label(name, level):
    """第 level 级重判目录名：0 = 原目录；N ≥ 1 = <原目录>-rj<N>（rjN 重判的是它的前一级）。"""
    return name if level == 0 else f'{name}-rj{level}'


def rejudge_levels(root, name, split=PILOT_SPLIT):
    """某一侧分布口径评测目录及其重判目录：返回连续存在的各级目录名 [name, name-rj1, …]（第 0 项是原目录）。
    只接受 <name>-rj1 … -rj<G1_REJUDGE_MAX>；别的 <name>-rj* 名字、不连续（有 rj2 没有 rj1）、目录不完整都报错。"""
    root = Path(root)
    allowed = {rejudge_label(name, n): n for n in range(1, gate.G1_REJUDGE_MAX + 1)}
    found = sorted(p.name for p in root.glob(f'{name}-rj*'))
    unknown = [x for x in found if x not in allowed]
    if unknown:
        raise ValueError(f'不认识的重判目录 {unknown}：只接受 {name}-rj1 … {name}-rj{gate.G1_REJUDGE_MAX}（重判最多 {gate.G1_REJUDGE_MAX} 级）')
    levels = [name]
    for label, n in sorted(allowed.items(), key=lambda kv: kv[1]):
        if label not in found:
            continue
        if n != len(levels):
            raise ValueError(f'重判目录不连续：有 {label}，却没有它的前一级 {rejudge_label(name, n - 1)}')
        if not (root / label / split / 'manifest.json').is_file() or not (root / label / split / 'samples.jsonl').is_file():
            raise ValueError(f'重判目录 {label}/{split} 不完整')
        levels.append(label)
    return levels


def pilot_pre_check(root):
    """pre 侧条件（M2）：由 pre 的两份 dev 评测重算（含对这两份评测的验收）。见 rl.v6.collect.pilot_pre_check。"""
    from rl.v6 import collect
    return collect.pilot_pre_check(root)


def _rows(root, label):
    return gate.read_rows(Path(root) / label / PILOT_SPLIT)


def pilot_gate(root):
    """v6.2 先导判据（服务器端与验收端共用）。
    1. pre 两份评测的验收 + pre 侧条件重算，并与落盘的 pilot_pre_check.json 比对；不达标 → underpowered（先导未训练，不读 post）。
    2. post 两份评测的验收、四份评测的身份绑定与基座摘要、两侧重判目录逐级核对（collect.pilot_materials）。
    3. 逐级算 G1：第 k 级用两侧各自的第 min(k, 该侧最高级) 级目录；重判是 invalid 的补救，所以只有前一级的状态是 invalid 时
       才允许存在下一级。结果取最高一级；较低各级的完整结果放在 rejudge_history（都能由回传包重算）。
    返回值写进 pilot_gate.json（调用方另加 prereg_sha256）。"""
    from rl.v6 import collect
    root = Path(root)
    pre = collect.pilot_pre_check(root)
    collect.check_pre_check_file(root, pre)
    if not pre['ok']:
        return gate.not_trained(pre)
    mat = collect.pilot_materials(root)
    levels = mat['levels']
    top = max(len(levels['pre']), len(levels['post'])) - 1
    t0_pre, t0_post = _rows(root, PILOT_T0[0]), _rows(root, PILOT_T0[1])
    results = []
    for k in range(top + 1):
        names = {side: levels[side][min(k, len(levels[side]) - 1)] for side in ('pre', 'post')}
        if k and results[-1]['status'] != 'invalid':
            raise ValueError(f'重判只是 invalid 的补救：第 {k - 1} 级的先导判据是 {results[-1]["status"]}，不应存在第 {k} 级重判目录'
                             f'（{names["pre"]}、{names["post"]}）')
        result = gate.decide_rows(t0_pre, t0_post, _rows(root, names['pre']), _rows(root, names['post']), mat['expected_uids'])
        result.update(stage='post', rejudge_level=k, pre_check=pre,
                      sources={side: dict(dir=f'{names[side]}/{PILOT_SPLIT}', rejudge=mat['rejudge'].get(names[side])) for side in ('pre', 'post')})
        results.append(result)
    final = results[-1]
    final['rejudge_history'] = results[:-1]
    return final


def rq1_results(root, seed, conditions=CONDITIONS):
    """返回 (rq1_primary, loss_split, mf_topk_vs_rand, secondary)；都不含 prereg_sha256（由调用方加）。"""
    t0 = lambda c, split='test': read_eval(root, f'post-{c}-{seed}', split)
    dist = lambda c: read_eval(root, T.dist_label(f'post-{c}-{seed}'), 'test')
    pre_hi = read_eval(root, T.dist_label('pre-hi'), 'test')
    primary = stats62.rq1_combined(dist('C-hi'), dist('C-lo'), t0('C-hi'), t0('C-lo'))        # R16：主分析 + 原口径 (a) + 敏感性分析 + 判读
    primary['d0'] = stats62.d0(pre_hi, read_eval(root, T.dist_label('pre-lo'), 'test'),
                               read_eval(root, 'pre-hi', 'test'), read_eval(root, 'pre-lo', 'test'))       # R7/R16(c)
    split = {sp: stats.loss_split(t0('C-hi', sp), t0('C-lo', sp)) for sp in ('test', 'ood')}
    mf = stats.mf_topk_vs_rand(t0('C-mf-topk'), t0('C-mf-rand'))                               # V73：topk 对 rand 双侧检验（原口径）
    dists = {c: dist(c) for c in conditions}; t0s = {c: t0(c) for c in conditions}
    secondary = dict(arm_differences=stats62.arm_differences(dists, t0s),                     # R20
                     n3=stats62.n3_noninferiority(dists, t0s, T.N3_MARGIN, pre_hi))           # R13 N3（判定用分布口径；需 π_SFT 的 hi 提示评测）
    return primary, split, mf, secondary


def raw_base_report(root):
    """第三轮 R3-3：原始 Qwen3-4B-Instruct-2507（SFT 之前）在三种提示下的 test 评测（原口径：温度 0、每题 1 答）的成功率。
    背景报告：说明 SFT 热启动本身贡献了多少；不参与任何检验、不进 Holm、不作结论。主口径成功 = 行里的 main_success
    （F-TUN / F-DES 为 L3 稳健通过，F-EST 为主判据），格式非法记不成功；infra 的行照计在分母里并另列个数。"""
    from rl.v6 import tasks
    variants = {}
    for v in T.RAW_VARIANTS:
        rows = read_eval(root, T.raw_label(v), T.RAW_SPLITS[0])
        if any('answers' in r for r in rows):
            raise ValueError(f'{T.raw_label(v)}：原始基座只做原口径（每题 1 答）评测')
        fam = {}
        for f in tasks.FAMILIES:
            sub = [r for r in rows if r['family'] == f]
            n = len(sub)
            ok, bad, infra = sum(bool(r['main_success']) for r in sub), sum(bool(r['format_error']) for r in sub), sum(bool(r['infra']) for r in sub)
            fam[f] = dict(n=n, main_success=ok, main_success_rate=ok / n if n else None, format_error=bad,
                          format_error_rate=bad / n if n else None, infra=infra)
        n = len(rows); ok = sum(bool(r['main_success']) for r in rows)
        variants[v] = dict(label=T.raw_label(v), n=n, main_success=ok, main_success_rate=ok / n if n else None, families=fam)
    return dict(note='R3-3：原始 Qwen3-4B-Instruct-2507（SFT 之前）在 hi / lo / mf 三种提示下的 test 成功率（原口径，每题 1 答、温度 0）；'
                     '背景报告，不参与任何检验',
                split=T.RAW_SPLITS[0], base_sha256=T.RAW_BASE_SHA256, variants=variants)


def n1_label(condition, seed, step):
    return f'post-{condition}-{seed}-s{step}'


def n1_results(root, seed):
    """R13 N1：第 50、100 步检查点与最终 adapter（第 150 步）的 D(t)。"""
    by_step = {}
    for step in stats62.N1_STEPS:
        label = lambda c: T.dist_label(f'post-{c}-{seed}' if step == T.MAIN_STEPS else n1_label(c, seed, step))
        by_step[step] = (read_eval(root, label('C-hi'), 'test'), read_eval(root, label('C-lo'), 'test'))
    return stats62.n1_trajectory(by_step)
