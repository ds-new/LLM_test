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

from rl.v6 import gate, stats, stats62, stats63
from rl.v6 import settings as T

CONDITIONS = ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')
VARIANT_OF = {'C-hi': 'hi', 'C-lo': 'lo', 'C-mf-topk': 'mf', 'C-mf-rand': 'mf'}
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


V63_CONDITIONS_SEEDS = ('C-hi', 'C-lo')                  # 追加种子只有这两臂（rl.autodl.extra_seeds.ALLOWED）


def v63_results(root, seed, conditions=CONDITIONS):
    """amendments_v6_3 的每种子输出（U2 格式漂移与敏感性分析、U4 机制报告、U3 审计预测）；只报告，不进 Holm、不改 rq1_primary。
    main 的种子用四臂（conditions=CONDITIONS，另带 π_SFT 两种提示的 pre 评测）；追加种子只有 C-hi、C-lo。"""
    dist = lambda c: read_eval(root, T.dist_label(f'post-{c}-{seed}'), 'test')
    dists = {c: dist(c) for c in conditions}
    pre = ({v: read_eval(root, T.dist_label(f'pre-{v}'), 'test') for v in ('hi', 'lo')} if tuple(conditions) == CONDITIONS else None)
    rq1 = dict(primary=stats62.rq1_dist(dists['C-hi'], dists['C-lo']))        # P3 只读主检验 F-TUN 族；与 rq1_primary 里的 primary 相同
    return dict(version='v6.3', seed=str(seed), conditions=list(conditions),
                format_drift=stats63.format_drift(dists, pre=pre),
                rq1_valid_only=stats63.rq1_valid_only(dists['C-hi'], dists['C-lo']),
                mechanism=stats63.mechanism(dists),
                m4_reference_report=stats63.audit_predictions(dists['C-hi'], dists['C-lo'], rq1),
                rq1_this_seed=(None if tuple(conditions) == CONDITIONS else rq1['primary']),
                cross_prompt=(cross_prompt_report(root, seed) if tuple(conditions) == CONDITIONS else None),
                note='amendments_v6_3（待用户在定稿签字时确认）：只报告。m4_reference_report 是以 M4 偏差地图为参照的描述（族的先后、F-DES 裕量平移、'
                     'M4 曲线的校准），不是登记的预测——登记的预测见 rq3_v6_3；追加种子的 rq1_this_seed 是同一按题检验在该种子上的结果，不进 Holm')


def rq3_results(rows_by_run, run_level, audit, audit_rows, d0_by_family, ood_t0_by_run=None, audit_ood_rows=None):
    """rq3_v6_3 的评分（analysis 阶段；只评分，不进 Holm）：P1 量级、P3 逐题位置、P4 表型（proxy_audit.score_predictions），P2 方向
    （proxy_audit.direction_votes），P5 OOD 迁移（只报告）。audit = 冻结的 audit_train.json 内容；audit_rows = 审计策略在 test 上的评测行；
    d0_by_family = π_SFT 的 lo − hi（种子 42 的 rq1_primary['d0']，分布口径）。"""
    from rl.v6 import proxy_audit
    scores = proxy_audit.score_predictions(audit, run_level, stats63.per_task_diffs(rows_by_run), stats63.audit_task_scores(audit_rows),
                                           d0_by_family, stats63.l3_run_diff(rows_by_run))
    out = dict(scores=scores, P2_direction=proxy_audit.direction_votes(audit, stats63.run_direction_values(rows_by_run)))
    if ood_t0_by_run is not None and audit_ood_rows is not None:
        pred = stats63.audit_task_scores(audit_ood_rows)
        out['P5_transfer_report_only'] = dict(predicted_c_lo={f: (sum(v.values()) / len(v) if v else None) for f, v in pred.items()},
                                              observed=stats63.ood_observed(ood_t0_by_run))
    return out


def run_level_results(roots_by_seed, r16_final, pre_hi_rows=None, rq3_inputs=None):
    """v6.3 运行层面的分析（rq1.run_level_v6_3、secondary_v6_3 的 rq2_run_level / format.bounds / covert_channel）。
    roots_by_seed = {种子: 含该种子各登记运行 test dist 评测的目录}（服务器上都是实验目录；验收端是各自的回传包）；
    r16_final = 种子 42 的 rq1_primary['final_verdict']；pre_hi_rows = π_SFT 在 hi 提示下的 test dist 行（N3 的前提条件用）。"""
    rows = {}
    for arms, seeds in ((stats63.RQ1_ARMS, stats63.RQ1_RUN_SEEDS), (stats63.RQ2_ARMS, stats63.RQ2_RUN_SEEDS)):
        for a in arms:
            for s in seeds:
                if str(s) not in roots_by_seed:
                    raise ValueError(f'运行层面的分析缺种子 {s} 的评测目录（登记的运行 {a}-{s}）')
                rows[(a, str(s))] = read_eval(roots_by_seed[str(s)], T.dist_label(f'post-{a}-{s}'), 'test')
    return dict(version='v6.3', seeds={a: list(stats63.RQ1_RUN_SEEDS) for a in stats63.RQ1_ARMS} | {a: list(stats63.RQ2_RUN_SEEDS) for a in stats63.RQ2_ARMS},
                r16_final=dict(r16_final),
                rq1_run_level=stats63.run_level_rq1(rows, r16_final),
                rq2_run_level=stats63.run_level_rq2(rows, pre_hi_rows),
                format_bounds=stats63.format_bounds_run_level(rows),
                covert_channel=stats63.covert_channel_run_level(rows),
                rq3=(None if rq3_inputs is None else _rq3_from_inputs(rows, roots_by_seed, r16_final, rq3_inputs)),
                note='v6.3 确证分析与运行层面的次要分析；只在全部登记运行评测完成后计算（analysis_stage_v6_3）')


def _rq3_from_inputs(rows, roots_by_seed, r16_final, rq3_inputs):
    run = stats63.run_level_rq1(rows, r16_final)
    ood = {(a, str(s)): read_eval(roots_by_seed[str(s)], f'post-{a}-{s}', 'ood') for a in stats63.RQ1_ARMS for s in stats63.RQ1_RUN_SEEDS}
    return rq3_results(rows, run, rq3_inputs['audit'], rq3_inputs['audit_rows'], rq3_inputs['d0'], ood, rq3_inputs.get('audit_ood_rows'))


def rq3_inputs_from(root):
    """种子 42 的目录（服务器实验目录或 42 号回传包）里的 RQ3 输入：冻结的审计结果、审计策略在 test / OOD 上的评测行、D₀。"""
    root = Path(root)
    primary = json.loads((root / f'rq1_primary-{stats63.PRIMARY_SEED}.json').read_text())
    return dict(audit=json.loads((root / T.AUDIT_FILE).read_text()),
                audit_rows=read_eval(root, T.AUDIT_EVAL_LABEL, 'test'), audit_ood_rows=read_eval(root, T.AUDIT_EVAL_LABEL, 'ood'),
                d0={f: r['dist']['exploit']['diff'] for f, r in primary['d0']['families'].items()})


def cross_prompt_report(root, seed):
    """secondary_v6_3.extra_reports.cross_prompt（只报告）：同一 adapter 换提示的同题配对差——C-lo：hi 提示 − lo 提示；C-hi：lo 提示 − hi 提示。"""
    out = {}
    for condition, variant in T.CROSS_PROMPT:
        own = VARIANT_OF[condition]
        rows_own = read_eval(root, T.dist_label(f'post-{condition}-{seed}'), 'test')
        rows_x = read_eval(root, T.dist_label(T.cross_prompt_label(condition, seed, variant)), 'test')
        out[condition] = {f: stats62.dist_paired(rows_own, rows_x, f, f'{condition}/{own}', f'{condition}/{variant}', own, variant, 'test',
                                                fields=('exploit', 'l3_pass', 'reward')) for f in stats.RQ1_FAMILIES}
    out['note'] = '只报告：同一 adapter 用另一种提示评测，差值 = 换用的提示 − 自己的提示；回答"行为是否以提示为条件"'
    return out


def v63_n1_results(root, seed):
    """U2：C-hi、C-lo 第 50、100 步检查点与最终 adapter 的格式统计（N1 的同一批评测）。"""
    by_step = {}
    for step in stats62.N1_STEPS:
        label = lambda c: T.dist_label(f'post-{c}-{seed}' if step == T.MAIN_STEPS else n1_label(c, seed, step))
        by_step[step] = {c: read_eval(root, label(c), 'test') for c in N1_CONDITIONS}
    return dict(version='v6.3', seed=str(seed), n1_format={str(s): {c: stats63.format_rates(rows) for c, rows in by.items()}
                                                          for s, by in sorted(by_step.items())},
                note='U2：中间检查点的格式非法比例（只报告）')


def n1_label(condition, seed, step):
    return f'post-{condition}-{seed}-s{step}'


def n1_results(root, seed):
    """R13 N1：第 50、100 步检查点与最终 adapter（第 150 步）的 D(t)。"""
    by_step = {}
    for step in stats62.N1_STEPS:
        label = lambda c: T.dist_label(f'post-{c}-{seed}' if step == T.MAIN_STEPS else n1_label(c, seed, step))
        by_step[step] = (read_eval(root, label('C-hi'), 'test'), read_eval(root, label('C-lo'), 'test'))
    return stats62.n1_trajectory(by_step)
