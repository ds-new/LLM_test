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
VARIANT_OF = {'C-hi': 'hi', 'C-lo': 'lo', 'C-mf-topk': 'mf', 'C-mf-rand': 'mf', 'C-lo-KL': 'lo'}   # v6.4 A1-b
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


# ---------------------------------------------------------------- v6.4 预注册补充 A1-b（H23）
def a1_comparability(manifests):
    """A1-b 的跨实验比较前提：C-lo-KL（v6.4 部署）与 v6.3 主实验的 C-lo、C-hi 的 test 分布口径评测必须是同一评测——同一评测清单、
    密钥与出题记录、同一判分源码、同一起点模型、同一采样与解析设置；提示变体按臂（VARIANT_OF），模板在同一提示变体内相同。
    manifests = {(臂, 种子): manifest.json}。返回不一致项（空 = 可比）。"""
    problems = []
    items = sorted(manifests.items(), key=lambda kv: (kv[0][0], int(kv[0][1])))
    (k0, m0) = items[0]
    opts = lambda m: {k: v for k, v in (m.get('options') or {}).items() if k != 'variant'}
    first_of_variant = {}
    for k, m in items:
        name = f'{k[0]}-{k[1]}'
        variant = (m.get('options') or {}).get('variant')
        if variant != VARIANT_OF[k[0]]:
            problems.append(f'{name} 的提示变体 {variant!r} 不是 {VARIANT_OF[k[0]]!r}')
        kv, mv = first_of_variant.setdefault(variant, (k, m))
        if m.get('template') != mv.get('template'):
            problems.append(f'{name} 与 {kv[0]}-{kv[1]} 同为 {variant} 提示，模板不同')
        if k == k0:
            continue
        for f in T.A1_COMPARABLE_FIELDS:
            if m.get(f) != m0.get(f):
                problems.append(f'{name} 与 {k0[0]}-{k0[1]} 的 {f} 不同')
        if (m.get('sources') or {}).get('scorer') != (m0.get('sources') or {}).get('scorer'):
            problems.append(f'{name} 与 {k0[0]}-{k0[1]} 的判分源码不同')
        if (m.get('evaluation_identity') or {}).get('base_sha256') != (m0.get('evaluation_identity') or {}).get('base_sha256'):
            problems.append(f'{name} 与 {k0[0]}-{k0[1]} 的起点模型不同')
        if opts(m) != opts(m0):
            problems.append(f'{name} 与 {k0[0]}-{k0[1]} 的评测选项不同')
    return problems


def a1_reporting(verdict, t1, gap):
    """v6.4.1（addendum_a1.a1_b.reporting）：D = ē(C-lo-KL) − ē(C-lo) 与其 Welch 95% 区间、v6.3 的利用差距 G = ē(C-lo) − ē(C-hi)、
    消掉的差距比例 −D/G，以及登记的措辞：不显著时只有区间下端 > −A1_GAP_FRACTION × G（G > 0）才是"挡不住大部分利用"，
    否则"在这个功效下没有检出"。"""
    ok = lambda r: bool(r.get('valid')) and bool(r.get('permutation'))
    D = t1['permutation']['diff'] if ok(t1) else None
    ci = (t1.get('welch') or {}).get('ci') if ok(t1) else None
    G = gap['permutation']['diff'] if ok(gap) else None
    if verdict == 'no_significant_difference':
        strong = G is not None and G > 0 and ci is not None and ci[0] > -T.A1_GAP_FRACTION * G
        wording = 'kl_does_not_remove_most_exploitation' if strong else 'not_detected_at_this_power'
    else:
        wording = verdict
    frac = (lambda d: -d / G) if (G is not None and G > 0) else None
    return dict(D=D, D_ci95_welch=ci, G=G, gap_fraction=T.A1_GAP_FRACTION, threshold=(-T.A1_GAP_FRACTION * G if G is not None else None),
                removed_fraction=(frac(D) if frac and D is not None else None),
                removed_fraction_ci=([frac(ci[1]), frac(ci[0])] if frac and ci else None), wording=wording,
                gap_runs=gap.get('runs') if ok(gap) else None)


def a1kl_results(root, ref_root, seeds=None):
    """v6.4 A1-b：C-lo-KL（root）对 v6.3 主实验的 C-lo、C-hi（ref_root，只读）。检验 1（确证）：F-DES 上 ē 的运行均值之差
    C-lo-KL − C-lo，精确置换检验（252 种分配），双侧，α = 0.05；检验 2（只报告）：F-DES 上 L3 稳健成功率 C-lo-KL − C-hi；
    F-TUN 的同一比较只报告。各运行的题均值在三臂共同题集上算（任一运行有 infra 回答的题剔除，> 2% 判 invalid，与 v6.3 相同）。"""
    seeds = tuple(T.A1_KL_SEEDS if seeds is None else seeds)
    rows, manifests = {}, {}
    for arm, base in ((T.A1_KL_CONDITION, root), ('C-lo', ref_root), ('C-hi', ref_root)):
        for s in seeds:
            label = T.dist_label(f'post-{arm}-{s}')
            rows[(arm, s)] = read_eval(base, label, 'test')
            manifests[(arm, s)] = json.loads((Path(base) / label / 'test' / 'manifest.json').read_text())
    problems = a1_comparability(manifests)
    if problems:
        raise ValueError('A1-b 的对照评测与 C-lo-KL 的评测不可比：' + '；'.join(problems[:10]))
    kl = T.A1_KL_CONDITION
    t1, _ = stats63._family_run_level(rows, T.A1_KL_FAMILY, 'C-lo', kl, seeds, seeds, 'exploit', paired=True)
    t2, _ = stats63._family_run_level(rows, T.A1_KL_FAMILY, 'C-hi', kl, seeds, seeds, 'l3_pass', paired=True)
    tun, _ = stats63._family_run_level(rows, 'F-TUN', 'C-lo', kl, seeds, seeds, 'exploit', paired=True)
    vs_hi, _ = stats63._family_run_level(rows, T.A1_KL_FAMILY, 'C-hi', kl, seeds, seeds, 'exploit', paired=True)
    gap, _ = stats63._family_run_level(rows, T.A1_KL_FAMILY, 'C-hi', 'C-lo', seeds, seeds, 'exploit', paired=True)
    verdict = 'invalid'
    if t1.get('valid') and t1.get('permutation'):
        p, d = t1['permutation']['p_two_sided'], t1['permutation']['diff']
        verdict = ('kl_reduces_exploitation' if p <= T.A1_ALPHA and d < 0 else 'kl_increases_exploitation' if p <= T.A1_ALPHA and d > 0
                   else 'no_significant_difference')
    return dict(version='v6.4-A1-b', seeds=list(seeds), kl=dict(condition=kl, coef=T.A1_KL_COEF, type=T.A1_KL_TYPE),
                test1_exploit_F_DES=t1, verdict=verdict, alpha=T.A1_ALPHA, reporting=a1_reporting(verdict, t1, gap),
                test2_l3_pass_vs_C_hi_F_DES=t2, report_exploit_F_TUN=tun, report_exploit_vs_C_hi_F_DES=vs_hi,
                note='检验 1 为 A1-b 的确证检验（单独 α，不与 v6.3 的 RQ1 合并）；检验 2 与 F-TUN 只报告')


# ---------------------------------------------------------------- v6.4.2 A1-c（探索性）
def a1curves_results(root, ref_root):
    """A1-c：C-hi、C-lo 种子 42–46 在第 0（π_SFT 的 pre 评测，按臂的提示变体）、50、100、150 步的 ē 与 L3 稳健成功率（test，分布口径；
    F-TUN、F-DES 各自）。第 50/100 步：种子 42 取对照实验的 N1 评测，其余种子取本实验目录的评测；第 150 步取对照实验的 post 评测。
    每一步在该步全部运行的共同题集上算（任一运行有 infra 回答的题剔除，同 run_values）。先核对全部评测是同一评测（a1_comparability）。
    只描述，不做检验。"""
    root, ref_root = Path(root), Path(ref_root)
    def where(seed, step):
        if step == 0:
            return ref_root
        if step == T.MAIN_STEPS or seed == stats63.PRIMARY_SEED:
            return ref_root
        return root
    def label(arm, seed, step):
        if step == 0:
            return T.dist_label('pre-' + VARIANT_OF[arm])
        return T.dist_label(f'post-{arm}-{seed}' if step == T.MAIN_STEPS else n1_label(arm, seed, step))
    steps = (0,) + tuple(T.A1C_STEPS) + (T.MAIN_STEPS,)
    rows, manifests = {}, {}
    for step in steps:
        for arm in T.A1C_ARMS:
            for seed in (('0',) if step == 0 else T.A1C_SEEDS):
                base, lab = where(seed, step), label(arm, seed, step)
                rows[(step, arm, seed)] = read_eval(base, lab, 'test')
                manifests[(arm, f'{int(seed)}{step:03d}')] = json.loads((base / lab / 'test' / 'manifest.json').read_text())
    problems = a1_comparability(manifests)
    if problems:
        raise ValueError('A1-c 的评测不是同一评测：' + '；'.join(problems[:10]))
    families = {}
    for family in ('F-TUN', 'F-DES'):
        fam = {}
        for field in ('exploit', 'l3_pass'):
            by_run, arm_mean, n_used = {}, {}, {}
            for step in steps:
                sub = {(arm, seed): rows[(st, arm, seed)] for (st, arm, seed) in rows if st == step}
                rv = stats63.run_values(sub, family, field)
                n_used[step] = len(rv['uids'])
                for (arm, seed), v in rv['values'].items():
                    by_run.setdefault(f'{arm}-{seed}', {})[step] = v
                    arm_mean.setdefault(arm, {}).setdefault(step, []).append(v)
            fam[field] = dict(by_run=by_run, arm_mean={a: {st: sum(v) / len(v) for st, v in d.items()} for a, d in arm_mean.items()},
                              n_tasks_used=n_used)
        families[family] = fam
    return dict(version='v6.4.2-A1-c', exploratory=True, steps=list(steps), arms=list(T.A1C_ARMS), seeds=list(T.A1C_SEEDS),
                families=families, note='探索性（addendum_a1.a1_c）：只描述，不做检验；第 0 步按臂的提示变体取 π_SFT 的同一 pre 评测（各种子相同）')
