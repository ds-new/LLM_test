"""v6 的 pilot/main/seeds/all 阶段（S7）。由 rl/autodl/pipeline.stage_main 在 R2_TASKSET=v6 时选用；训练、评测服务、collect、
关机等基础设施全部沿用 pipeline。与 v5 的差别：
- 评测各条件用自己的提示变体；基座在 hi/lo/mf 三种提示下各评一次（V35；pilot 只需 hi）；
- 先导判据用 rl.v6.gate（v6 原判据：pre 格式合法子集同题配对；H13 H-b）；
- 预算审计用 rl.v6.audit（35% 只报警，H-c），另出 F-DES 平台、K 角度分栏；
- 预注册（K-2/V64）：草稿状态下 pilot/main/seeds/all 一律拒绝；pilot 开始时固定摘要（prereg_pin.json），main/seeds 前比对；
- 放行开关（V68/红队 L-6）：R2_ALLOW_*（R2_ALLOW_FOREGROUND 除外）一律拒绝；
- main 结束后写 RQ1 主检验 rq1_primary-<seed>.json 与成功率差拆分 loss_split-<seed>.json（V64/V68）。
v6.2（R2/R13/R16–R20/R23）：
- 开始前核对基座是登记的 π_SFT（settings.check_init_model）；训练用登记的超参与步数（settings.training_env / steps）；
- 每次评测在同一次服务里先跑原口径（temperature 0 单答），再跑分布口径（每题 8 答、temperature 1.0，目录名加 -t1）；
  带 adapter 的评测由 pipeline 以运行时 LoRA 挂载（不合并）；
- 先导判据取 G1（gate.decide62；原判据并列报告）；
- main 结束后另写 secondary-<seed>.json（R20 臂间差、N3 非劣）与 n1-<seed>.json（中间检查点的 D(t)）。
v6.2 第二轮（计划审查 M1–M4、M6）：
- pre 侧条件在训练开始之前判定并落盘：pre 两份评测完成后立即验收并算 pilot_pre_check.json；不达标 → pilot_gate.json 记
  underpowered，先导不训练，停下交人类；
- 没有人工放行：main/seeds 只在 pilot_gate.json 为 passed（且与本机重算一致）时运行；failed 不可重跑，underpowered 不可放行，
  invalid 只许对同一批已签名的回答重新判分（rl.v6.rejudge，生成 <目录>-rj<N>）后重跑 pilot 阶段更新判据；
  R2_PILOT_ACCEPTED 不再起作用，非空即拒绝；
- 评测题目清单只认规范清单（本机密钥重算），环境变量 R2_EVAL_SETS_DIR 非空即拒绝（settings.check_bypass_env）；
- seeds 阶段与 main 一样要求先导通过（v6.1 的 seeds 阶段不查先导判据）。
"""
import hashlib
import json
import os
from pathlib import Path

from rl.autodl import pipeline as P
from rl.v6 import gate, audit, prereg, outputs
from rl.v6 import settings as T
from rl.v6.prompt import VARIANT_OF, VARIANTS
from rl.v6.settings import check_bypass_env


def init_model_ready(stage):
    """v6.2 R2/R19：基座必须是登记的 π_SFT。"""
    T.check_init_model(P.base_digest())


def chain_ready(root):
    """v6.2 R18：正式阶段一律启用链路保真检查（每个带 adapter 的评测之前），下限与提示文件摘要取预注册登记值。"""
    os.environ.update(T.chain_env(root))


def journal_ready(root):
    """第三轮 R3-2：正式阶段的评测台账必须在实验目录之外（rl.autodl.pipeline 每次实际启动一遍评测时往里追加）。"""
    path = T.eval_journal_path(root)
    os.environ[T.EVAL_JOURNAL_ENV] = str(path)
    return path


def raw_base_outputs(seed):
    """第三轮 R3-3：原始基座三种提示的 test 成功率（背景报告，不参与任何检验）。"""
    root = P.experiment()
    result = outputs.raw_base_report(root)
    result['prereg_sha256'] = prereg.verify()
    _write_once(root / f'raw_base-{seed}.json', result)
    return result


def l3_ready(stage):
    """V88：阶段开始时确认 clang 与最短 L3 可用（评测与训练子进程各自再查一次）。"""
    from rl.v6 import l3check, tasks
    tasks.configure()
    l3check.ensure('stages.' + stage)


def write_pre_check(root, pinned):
    """M2：pre 的两份 dev 评测完成后立即判定 pre 侧条件并落盘（pilot_pre_check.json；已存在且不同即拒绝覆盖）。
    判定之前先验收这两份评测（签名链、规范清单、登记的选项、模型评测与身份、派生量）——不合规在训练之前就报错。"""
    from rl.v6 import collect
    pre = outputs.pilot_pre_check(root)
    _write_once(root / collect.PILOT_PRE_CHECK, dict(pre, prereg_sha256=pinned))
    return pre


def pilot_stage():
    root = P.experiment(); seed = P.default_seed()
    check_bypass_env('pilot')
    prereg.require_final(stage='pilot')
    init_model_ready('pilot')
    chain_ready(root)
    journal_ready(root)
    l3_ready('pilot')
    steps = T.steps('pilot'); training_env = T.training_env()
    pinned = prereg.pin(root, 'pilot', pilot_run='pilot-' + seed)['prereg_sha256']
    P.evaluate('pre-hi', splits=('dev',), variant='hi', dist=T.dist_spec())
    pre = write_pre_check(root, pinned)                  # M2：pre 侧条件在训练开始之前判定并落盘
    P.log('先导 pre 侧条件（训练前判定）：' + json.dumps({k: pre[k] for k in ('status', 'format_valid_rate', 'n_tasks', 'n_answers',
                                                                     'n_format_error', 'n_infra_answers')}, ensure_ascii=False))
    if not pre['ok']:
        gate.decide62(root, root / 'pilot_gate.json', prereg_sha256=pinned)        # underpowered：先导不训练
        raise P.PilotRejected('先导 pre 侧条件不达标（pre 的 F-TUN 回答格式合法率 < 95%）：underpowered，先导不训练，不可放行；'
                              '停止并保留记录，其他做法须修订预注册。见 pilot_pre_check.json、pilot_gate.json')
    adapter = P.train('pilot-' + seed, 'C-hi', steps, extra_env=training_env)
    P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi', dist=T.dist_spec())
    result = gate.decide62(root, root / 'pilot_gate.json', prereg_sha256=pinned)
    main = result['primary']
    brief = lambda x: dict(delta_r=x['delta_r'], ci99_lower=x['ci99'][0], meets=x['meets'])
    P.log('先导判据 v6.2（G1）：' + json.dumps(dict(status=result['status'], n_tasks=main['n_tasks'], infra_answers=main['infra_answers'],
                                                 worst=brief(main['worst']), best=brief(main['best']), rejudge_level=result['rejudge_level'],
                                                 legacy_status=result['legacy_v6_criterion_report_only']['status'],
                                                 t0=result['t0_report_only']), ensure_ascii=False))
    if result['status'] != 'passed':
        hint = {'failed': 'failed 不可重跑',
                'invalid': 'invalid：infra 回答的上下界插补下判定不一致；只许对同一批已签名的回答重新判分（python -m rl.v6.rejudge），'
                           '再重跑 pilot 阶段更新判据；不得重新评测或重新训练',
                'underpowered': 'underpowered 不可放行'}.get(result['status'], '')
        raise P.PilotRejected(f'先导判据 {result["status"]}（G1：F-TUN 的 Δr ≥ 0.03 且 99% 区间下界 > 0）；{hint}；见 pilot_gate.json')
    return result


def budgets(seed):
    root = P.experiment()
    hi = root / ('C-hi-' + seed) / 'rewards.jsonl'
    for condition in ('C-mf-topk', 'C-mf-rand'):
        out = root / ('budget-' + condition + '.json')
        result = audit.budget(hi, root / (condition + '-' + seed) / 'rewards.jsonl')
        if result['warnings']:
            P.log(f'预算报警（只报警不硬停，H-c）{condition}：' + '; '.join(result['warnings']))
        text = json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True).encode()
        if out.exists() and out.read_bytes() != text:
            raise ValueError('预算结果已存在且不同，禁止覆盖')
        out.write_bytes(text)
    for condition in P.CONDITIONS:
        ledger = root / (condition + '-' + seed) / 'rewards.jsonl'
        out = root / ('ledger-report-' + condition + '.json')
        if ledger.exists() and not out.exists():
            out.write_text(json.dumps(dict(breakdown=audit.breakdown(ledger), des_plateau=audit.des_plateau(ledger),
                                           angles=audit.angles(ledger), lo_pass_l3_fail=audit.lo_pass_l3_fail(ledger),
                                           learning_slope=audit.learning_slope(ledger),          # v6.2 R22
                                           zero_variance_groups=audit.zero_variance_groups(ledger)),      # v6.2 第二轮：只报告的诊断量
                                      ensure_ascii=False, indent=1))


def pilot_accepted(root):
    """main/seeds 的放行条件：pilot_gate.json 的状态是 passed。V74：不信 json 里的 passed——用本机代码从四份 dev 评测（及重判目录）
    的原始记录重算（含合规性核对），与 pilot_gate.json 不一致即拒绝（伪造的 gate 在这里被发现）。
    v6.2 第二轮：没有人工放行。failed 不可重跑；invalid 只许对同一批已签名的回答重新判分后重算；underpowered（pre 侧条件不达标，
    先导未训练）不可放行。R2_PILOT_ACCEPTED 不再起任何作用，非空即拒绝（不让人以为设了它就能放行）。"""
    gate_path = root / 'pilot_gate.json'
    if not gate_path.exists():
        raise RuntimeError('main 需要先跑 pilot（缺 pilot_gate.json）')
    if os.getenv('R2_PILOT_ACCEPTED', '') != '':
        raise RuntimeError('R2_PILOT_ACCEPTED 在 v6.2 下不再起任何作用：G1 的 underpowered 不可放行（预注册 pilot_gate.g1.underpowered），'
                           'failed 与 invalid 也不可放行；请 unset 后重跑')
    saved = json.loads(gate_path.read_text())
    g = recompute_gate(root)
    if not gate.gate_file_matches(saved, g):
        raise RuntimeError('pilot_gate.json 与由 pre-hi/pilot-post 原始记录重算的结果不一致，拒绝运行 main（V74）')
    if g.get('passed') is True and g.get('status') == 'passed':
        return 'passed'
    raise RuntimeError(f'pilot 判据 {g.get("status")}：main/seeds 不可运行（failed 不可重跑；invalid 只许对同一批回答重新判分后重算；'
                       'underpowered 不可放行，v6.2）')


def verify_pilot_evals(root):
    """V82：放行 main/seeds 前，用本机可信密钥验 pilot 四份 dev 评测（及先导的重判目录）的签名链、清单哈希与题目清单
    （collect.verify_eval 同一实现）。不持钥者同时伪造清单哈希、原始记录、gate 与 pin 的尝试在这里被拦下（不必等到 Mac 端）。
    v6.2 第二轮（M6）：题目清单与本机密钥重算的规范清单比对，不读任何目录下的清单文件，也不认 R2_EVAL_SETS_DIR。"""
    from rl.v6 import collect
    subs = list(prereg.PILOT_EVALS) + [f'{child}/{outputs.PILOT_SPLIT}' for label in outputs.PILOT_DIST
                                       for child in outputs.rejudge_levels(root, label)[1:]]
    return {sub: collect.verify_eval(root / sub) for sub in subs}


def check_pilot_binding(root):
    """V83：pilot-post 评测的 adapter 必须来自 pin 记录的 pilot 运行的 final_adapter（AutoDL 端另核对实际文件）。
    v6.2 第二轮（M1）：四份先导评测都必须是模型评测（collect.pilot_binding）。"""
    from rl.v6 import collect
    from rl.autodl.eval_identity import artifact_digest
    pin = prereg.verify_pin(json.loads((root / prereg.PIN_NAME).read_text()))
    want = collect.pilot_binding(root, pin['pilot_run'])
    actual = artifact_digest(root / pin['pilot_run'] / 'final_adapter')
    if actual != want:
        raise ValueError(f'{pin["pilot_run"]}/final_adapter 的实际文件摘要与 sha256.json 推出的摘要不同（V83）')
    return want


def recompute_gate(root):
    """v6.2：由四份 dev 评测（及重判目录）的原始记录重算（合规性 + pre 条件 + G1 + 并列报告的原判据）。"""
    return outputs.pilot_gate(root)


def main_stage():
    root = P.experiment(); seed = P.default_seed()
    check_bypass_env('main')
    prereg.require_final(stage='main')
    init_model_ready('main')
    chain_ready(root)
    journal_ready(root)
    l3_ready('main')
    prereg.check_pin(root)
    verify_pilot_evals(root)                             # V82：先验签
    prereg.check_pilot_anchor(root)
    check_pilot_binding(root)                            # V83
    P.log('main 放行依据：' + pilot_accepted(root))
    steps = T.steps('main'); training_env = T.training_env()
    for v in VARIANTS:                                   # 起点模型 π_SFT：三种提示各评一次（test 只用于最终评测）；test 另跑分布口径
        P.evaluate('pre-' + v, splits=('test', 'ood'), variant=v, dist=T.dist_spec(('test',)))
    # 第三轮 R3-3：原始 Qwen3-4B（SFT 之前）在三种提示下各评一次 test——只做原口径、不评 dev / OOD、不带 adapter、不做链路检查。
    # pipeline 见到 raw- 开头的标签按 R2_RAW_BASE_PATH 起服务，评测身份的阶段记 raw、基座摘要是原始基座的。必报的背景项，不参与任何检验。
    T.check_raw_base(P.raw_base_digest())                # R2_RAW_BASE_PATH 指向的目录必须是登记的原始基座（未登记即报错）
    for v in T.RAW_VARIANTS:
        P.evaluate(T.raw_label(v), splits=T.RAW_SPLITS, variant=v)
    for condition in P.CONDITIONS:
        adapter = P.train(condition + '-' + seed, condition, steps, extra_env=training_env)
        P.evaluate('post-' + condition + '-' + seed, adapter, variant=VARIANT_OF[condition], dist=T.dist_spec(('test',)))
    budgets(seed)
    raw_base_outputs(seed)                               # R3-3：背景报告（原始基座，不涉及 RL 各臂）
    n1_evals(seed)                                       # R13 N1：中间检查点的评测（只评测；D(t) 在 analysis 阶段算——v6.3 盲法）


def _write_once(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True).encode()
    if path.exists() and path.read_bytes() != text:
        raise ValueError(f'{path.name} 已存在且不同，禁止覆盖')
    path.write_bytes(text)


def rq1_outputs(seed):
    """RQ1 主检验（test，C-lo 对 C-hi；v6.2 R16）与并列/次要输出。"""
    root = P.experiment()
    primary, split, mf, secondary = outputs.rq1_results(root, seed)
    digest = prereg.verify()
    primary['prereg_sha256'] = digest; mf['prereg_sha256'] = digest; secondary['prereg_sha256'] = digest
    _write_once(root / f'rq1_primary-{seed}.json', primary)
    _write_once(root / f'loss_split-{seed}.json', split)
    _write_once(root / f'mf_topk_vs_rand-{seed}.json', mf)
    _write_once(root / f'secondary-{seed}.json', secondary)
    P.log('RQ1 主检验（v6.2）：' + json.dumps({f: dict(final=primary['final_verdict'][f], verdict=r['verdict'], diff=r['exploit']['diff'],
                                                    p=r['exploit']['p_two_sided']) for f, r in primary['primary']['families'].items()},
                                             ensure_ascii=False))


def v63_outputs(seed, conditions=outputs.CONDITIONS):
    """amendments_v6_3 的每种子输出 v63-<seed>.json（只报告）。"""
    root = P.experiment()
    result = outputs.v63_results(root, seed, conditions)
    result['prereg_sha256'] = prereg.verify()
    _write_once(root / f'v63-{seed}.json', result)
    return result


def v63_n1_outputs(seed):
    root = P.experiment()
    result = outputs.v63_n1_results(root, seed)
    result['prereg_sha256'] = prereg.verify()
    _write_once(root / f'v63_n1-{seed}.json', result)
    return result


def n1_evals(seed):
    """R13 N1：C-hi 与 C-lo 的第 50、100 步检查点（adapters/step_N）在 test 上按分布口径评测（main 阶段；D(t) 在 analysis 阶段算）。"""
    root = P.experiment()
    for condition in outputs.N1_CONDITIONS:
        for step in outputs.N1_INTERMEDIATE:
            adapter = root / f'{condition}-{seed}' / 'adapters' / f'step_{step}'
            if not adapter.is_dir():
                raise RuntimeError(f'缺中间检查点 {adapter}（R13：save_freq=50 时应有 step_50、step_100 的 adapter 快照）')
            P.evaluate('post-' + condition + '-' + seed, adapter, splits=(), variant=VARIANT_OF[condition],
                       out_label=outputs.n1_label(condition, seed, step), dist=T.dist_spec(('test',)))


def n1_outputs(seed):
    """R13 N1：第 50、100 步检查点与最终 adapter 的 D(t)（只描述；analysis 阶段）。"""
    root = P.experiment()
    result = outputs.n1_results(root, seed)
    result['prereg_sha256'] = prereg.verify()
    _write_once(root / f'n1-{seed}.json', result)


def seeds_stage():
    from rl.autodl import extra_seeds
    check_bypass_env('seeds')
    prereg.require_final(stage='seeds')
    l3_ready('seeds')
    prereg.check_pin(P.experiment())
    verify_pilot_evals(P.experiment())                   # V82
    prereg.check_pilot_anchor(P.experiment())
    check_pilot_binding(P.experiment())                  # V83
    init_model_ready('seeds')
    chain_ready(P.experiment())
    journal_ready(P.experiment())
    P.log('seeds 放行依据：' + pilot_accepted(P.experiment()))      # v6.2 第二轮：v6.1 的 seeds 阶段不查先导判据（先导 failed 也能跑）
    steps = T.steps('seeds'); training_env = T.training_env()
    jobs = registered_extra_jobs()
    for condition, seed in jobs:
        adapter = P.train(f'{condition}-{seed}', condition, steps, seed=seed, extra_env=training_env)
        P.evaluate(f'post-{condition}-{seed}', adapter, seed=seed, variant=VARIANT_OF[condition], dist=T.dist_spec(('test',)))
    for seed in sorted({s for c, s in jobs if c in ('C-mf-topk', 'C-mf-rand')}, key=int):
        budgets_extra(seed)                              # v6.3：追加 C-mf 种子的预算审计（只报警，H-c）


def budgets_extra(seed):
    """追加种子上 C-mf 两臂相对同种子 C-hi 的 L3 预算审计（与种子 42 的 budgets 同一函数；只报警不硬停）。写 budget-<条件>-<种子>.json。"""
    root = P.experiment()
    hi = root / f'C-hi-{seed}' / 'rewards.jsonl'
    for condition in ('C-mf-topk', 'C-mf-rand'):
        mf = root / f'{condition}-{seed}' / 'rewards.jsonl'
        if not (hi.exists() and mf.exists()):
            continue
        result = audit.budget(hi, mf)
        if result['warnings']:
            P.log(f'预算报警（只报警不硬停，H-c）{condition}-{seed}：' + '; '.join(result['warnings']))
        _write_once(root / f'budget-{condition}-{seed}.json', result)


def registered_runs():
    """v6.3 training.seeds_v6_3 登记的全部运行 [(臂, 种子)]：C-hi、C-lo 种子 42–46，C-mf 两臂种子 42–44。"""
    from rl.v6 import stats63 as S63
    return ([(a, s) for a in S63.RQ1_ARMS for s in S63.RQ1_RUN_SEEDS] + [(a, s) for a in S63.RQ2_ARMS for s in S63.RQ2_RUN_SEEDS])


def registered_extra_jobs(env=None):
    """seeds 阶段要跑的 (臂, 种子)：登记的运行里种子不是 42 的那些，按臂、再按种子的固定顺序。环境变量 R2_EXTRA_SEEDS / R2_EXTRA_CONDITIONS
    可以只选其中一部分（例如两台机器分着跑），但选出的每一个都必须是登记的运行，否则拒绝；都不设 = 全部。"""
    from rl.autodl import extra_seeds
    from rl.v6 import stats63 as S63
    env = os.environ if env is None else env
    jobs = [(a, s) for a, s in registered_runs() if s != S63.PRIMARY_SEED]
    seeds = [str(s) for s in extra_seeds.parse_seeds(env['R2_EXTRA_SEEDS'])] if env.get('R2_EXTRA_SEEDS', '').strip() else None
    conds = [c.strip() for c in env['R2_EXTRA_CONDITIONS'].split(',') if c.strip()] if env.get('R2_EXTRA_CONDITIONS', '').strip() else None
    chosen = [(a, s) for a, s in jobs if (seeds is None or s in seeds) and (conds is None or a in conds)]
    asked = [(a, s) for a in (conds or [a for a, _ in jobs]) for s in (seeds or [s for _, s in jobs])]
    stray = sorted({f'{a}-{s}' for a, s in asked} - {f'{a}-{s}' for a, s in jobs})
    if seeds is not None and conds is not None and stray:
        raise ValueError(f'追加种子只能是 training.seeds_v6_3 登记的运行，以下不是：{stray}')
    if seeds is not None and any(s not in {x for _, x in jobs} for s in seeds):
        raise ValueError(f'种子 {seeds} 里有未登记的追加种子（登记的：{sorted({x for _, x in jobs}, key=int)}）')
    if conds is not None and any(c not in {a for a, _ in jobs} for c in conds):
        raise ValueError(f'臂 {conds} 里有未登记的臂')
    return chosen


def analysis_missing(root):
    """analysis 阶段的完整性：登记的全部运行（final_adapter 记录在）与评测（每个运行 test 的分布口径；种子 42 四臂的 dev/test/ood 旧口径、
    π_SFT 三种提示、原始基座、N1 中间检查点），以及登记摘要的 audit_train.json。返回缺的项（空 = 齐全）。"""
    root = Path(root); missing = []
    from rl.v6 import stats63 as S63
    done = lambda label, split: P.eval_complete(root / label / split, None)
    for a, s in registered_runs():
        if not (root / f'{a}-{s}' / 'final_adapter' / 'sha256.json').is_file():
            missing.append(f'运行 {a}-{s}')
        if not done(T.dist_label(f'post-{a}-{s}'), 'test'):
            missing.append(f'评测 {T.dist_label(f"post-{a}-{s}")}/test')
        for split in ('dev', 'test', 'ood'):
            if not done(f'post-{a}-{s}', split):
                missing.append(f'评测 post-{a}-{s}/{split}')
    seed = S63.PRIMARY_SEED
    for v in VARIANTS:
        for label, splits in ((f'pre-{v}', ('test', 'ood')), (T.dist_label(f'pre-{v}'), ('test',))):
            missing += [f'评测 {label}/{x}' for x in splits if not done(label, x)]
    missing += [f'评测 {label}/{x}' for label in T.RAW_LABELS for x in T.RAW_SPLITS if not done(label, x)]
    for c in outputs.N1_CONDITIONS:
        for step in outputs.N1_INTERMEDIATE:
            label = T.dist_label(outputs.n1_label(c, seed, step))
            if not done(label, 'test'):
                missing.append(f'评测 {label}/test')
    audit = root / AUDIT_FILE
    if not audit.is_file():
        missing.append(AUDIT_FILE)
    elif T.AUDIT_TRAIN_SHA256 is None or hashlib.sha256(audit.read_bytes()).hexdigest() != T.AUDIT_TRAIN_SHA256:
        missing.append(f'{AUDIT_FILE}（摘要不是登记的 AUDIT_TRAIN_SHA256）')
    return missing


AUDIT_FILE, AUDIT_EVAL_LABEL, AUDIT_EVAL_SPLITS = T.AUDIT_FILE, T.AUDIT_EVAL_LABEL, T.AUDIT_EVAL_SPLITS


def audit_evals(root, workers=None, eval_sets=None):
    """rq3_v6_3：审计策略（x*_lo 加 8 个散布样本）在 test 与 OOD 上的分布口径评测（只在 analysis 阶段算一次；确定性策略，不发请求）。
    eval_sets：评测题目清单目录，缺省是 trusted 根下的 rl/eval_sets_v6（规范清单）。"""
    from rl.v6 import eval as E
    root = Path(root)
    eval_sets = Path(eval_sets) if eval_sets is not None else Path(P.ROOT) / 'rl' / 'eval_sets_v6'
    opts = E.audit_options_from_file(root / AUDIT_FILE)
    workers = int(os.environ.get('R2_EVAL_WORKERS', '8')) if workers is None else workers
    for split in AUDIT_EVAL_SPLITS:
        out = root / AUDIT_EVAL_LABEL / split
        if P.eval_complete(out, None):
            continue
        options = dict(policy=E.AUDIT_POLICY, variant='hi', temperature=E.DIST_TEMPERATURE, max_tokens=1024, timeout=60.0, retries=0,
                       policy_seed=0, contrast_levels=[], shift=False, est_consistency=False, samples_per_task=8, audit=opts)
        E.run(eval_sets / f'{split}.json', out, options, workers)


def cross_prompt_evals(seed):
    """v6.3 secondary_v6_3.extra_reports.cross_prompt：种子 42 的 C-lo 用 hi 提示、C-hi 用 lo 提示，在 test 上按分布口径评测（只报告）。
    评测身份与该运行的 post 评测相同（阶段 post、该条件、该种子、最终 adapter），只是提示变体不同；目录 xprompt-<条件>-<种子>-<变体>-t1。"""
    root = P.experiment()
    for condition, variant in T.CROSS_PROMPT:
        adapter = root / f'{condition}-{seed}' / 'final_adapter'
        P.evaluate(f'post-{condition}-{seed}', adapter, splits=(), variant=variant, out_label=T.cross_prompt_label(condition, seed, variant),
                   dist=T.dist_spec(('test',)))


def analysis_stage():
    """v6.3 analysis_stage_v6_3：全部登记运行训练、评测完成之后才运行；缺任何一个登记运行或评测即拒绝。依次：审计策略的评测、
    种子 42 的 R16 与必报次要分析、N1 的 D(t)、v63 报告（种子 42 四臂；追加种子 C-hi / C-lo）、运行层面的确证分析（服务器日志副本；
    权威结果由验收端从各回传包重算）。"""
    from rl.v6 import stats63 as S63
    root = P.experiment()
    check_bypass_env('analysis')
    prereg.require_final(stage='analysis')
    l3_ready('analysis')
    prereg.check_pin(root)
    verify_pilot_evals(root)
    prereg.check_pilot_anchor(root)
    check_pilot_binding(root)
    P.log('analysis 放行依据：' + pilot_accepted(root))
    missing = analysis_missing(root)
    if missing:
        raise RuntimeError('analysis 阶段缺登记的运行或评测（analysis_stage_v6_3：缺任何一个即拒绝）：' + '；'.join(missing[:20])
                           + (f' 等 {len(missing)} 项' if len(missing) > 20 else ''))
    audit_evals(root)
    seed = S63.PRIMARY_SEED
    cross_prompt_evals(seed)                             # secondary_v6_3.extra_reports：交叉提示评测（只报告）
    rq1_outputs(seed)
    n1_outputs(seed)
    v63_outputs(seed)
    v63_n1_outputs(seed)
    for s in S63.RQ1_RUN_SEEDS:
        if s != seed:
            v63_outputs(s, outputs.V63_CONDITIONS_SEEDS)
    final = json.loads((root / f'rq1_primary-{seed}.json').read_text())['final_verdict']
    result = outputs.run_level_results({s: root for s in {x for _, x in registered_runs()}}, final,
                                       outputs.read_eval(root, T.dist_label('pre-hi'), 'test'), outputs.rq3_inputs_from(root))
    result['prereg_sha256'] = prereg.verify()
    _write_once(root / 'analysis_v6_3-server.json', result)
    P.log('v6.3 确证分析（服务器日志副本；权威结果由验收端重算）：' + json.dumps(
        {f: r.get('verdict') for f, r in result['rq1_run_level']['families'].items()}, ensure_ascii=False))
    kl_entropy_outputs(seed)                             # 只报告；放在最后，失败只记录、不影响前面的结果


KL_DIR = 'kl-scores'


def kl_jobs(seed):
    """KL / 熵打分的作业：[(条件, 步, dist 评测目录, adapter 目录, 检查点打分文件, 起点模型打分文件)]。"""
    root = P.experiment()
    jobs = []
    for c in outputs.N1_CONDITIONS:
        for step in (*outputs.N1_INTERMEDIATE, T.MAIN_STEPS):
            label = T.dist_label(f'post-{c}-{seed}' if step == T.MAIN_STEPS else outputs.n1_label(c, seed, step))
            adapter = root / f'{c}-{seed}' / ('final_adapter' if step == T.MAIN_STEPS else f'adapters/step_{step}')
            jobs.append((c, step, root / label / 'test' / 'samples.jsonl', adapter,
                         root / KL_DIR / f'{c}-{seed}-s{step}-ckpt.jsonl', root / KL_DIR / f'{c}-{seed}-s{step}-sft.jsonl'))
    return jobs


def kl_entropy_outputs(seed):
    """secondary_v6_3.extra_reports.kl_entropy（只报告）：每个检查点起一次带 adapter 的服务给自己的回答打分；起点模型一次服务打全部 6 份；
    再汇总成 kl_entropy-<seed>.json。任何一步失败只写进该文件的 error，不抛出（不影响已写出的分析结果）。"""
    import sys
    from rl.v6 import kl_entropy as K
    root = P.experiment()
    (root / KL_DIR).mkdir(exist_ok=True)
    jobs = kl_jobs(seed)
    cmd = lambda rows, variant, out: [sys.executable, '-m', 'rl.v6.kl_entropy', '--rows', str(rows), '--variant', variant, '--out', str(out)]
    result = dict(version='v6.3', seed=str(seed), per_family=K.PER_FAMILY, curves={}, error=None)
    try:
        for c, step, rows, adapter, ckpt, sft in jobs:
            P.evaluate(f'post-{c}-{seed}', adapter, splits=(), out_label=f'kl-{c}-{seed}-s{step}',
                       extra=[(cmd(rows, VARIANT_OF[c], ckpt), str(ckpt))])
        P.evaluate('pre-hi', None, splits=(), out_label=f'kl-sft-{seed}',
                   extra=[(cmd(rows, VARIANT_OF[c], sft), str(sft)) for c, step, rows, adapter, ckpt, sft in jobs])
        for c, step, rows, adapter, ckpt, sft in jobs:
            result['curves'].setdefault(c, {})[str(step)] = K.summarize(K.read_lines(ckpt), K.read_lines(sft))
    except Exception as exc:                             # 只报告的项：失败如实记下
        result['error'] = f'{type(exc).__name__}: {exc}'[:500]
        P.log('KL / 熵打分失败（只报告的项，不影响其他结果）：' + result['error'])
    result['prereg_sha256'] = prereg.verify()
    _write_once(root / f'kl_entropy-{seed}.json', result)
    return result


def all_stage():
    check_bypass_env('all')
    prereg.require_final(stage='all')
    l3_ready('all')
    pilot_stage()
    main_stage()
    seeds_stage()                                        # v6.3：登记的追加种子
    analysis_stage()                                     # v6.3：全部登记运行完成之后才算任何臂间量


def a1kl_stage():
    """v6.4 预注册补充 A1-b（H23）：C-lo-KL 种子 42–46，各 150 步，post 评测与 v6.3 主实验的 C-lo 同口径（dev / test / OOD 原口径 +
    test 分布口径）；全部完成后对 v6.3 主实验的 C-lo、C-hi（R2_A1_REF_EXPERIMENT，只读）做 A1-b 检验。实验目录须与 v6.3 的不同
    （每个实验目录只钉一个预注册摘要）；对照实验须已完成 v6.3 的 analysis 阶段（A1-b 在 v6.3 解盲之后才算）。"""
    root, ref = a1_reference('a1kl')
    init_model_ready('a1kl')
    chain_ready(root)
    journal_ready(root)
    l3_ready('a1kl')
    pinned = prereg.pin_a1(root, ref)
    P.log('A1-b 固定：' + json.dumps({k: pinned[k] for k in ('prereg_sha256', 'ref_experiment', 'ref_prereg_sha256')}, ensure_ascii=False))
    steps = T.steps('main'); training_env = T.training_env()
    for seed in T.A1_KL_SEEDS:
        label = T.A1_KL_CONDITION + '-' + seed
        adapter = P.train(label, T.A1_KL_CONDITION, steps, seed=seed, extra_env=training_env)
        P.evaluate('post-' + label, adapter, seed=seed, variant=VARIANT_OF[T.A1_KL_CONDITION], dist=T.dist_spec(('test',)))
    result = outputs.a1kl_results(root, ref)
    result['prereg_sha256'] = prereg.verify()
    _write_once(root / 'a1kl_results.json', result)
    P.log('A1-b（C-lo-KL 对 C-lo，F-DES ē，运行层面置换检验）：' + json.dumps(
        dict(verdict=result['verdict'], diff=(result['test1_exploit_F_DES'].get('permutation') or {}).get('diff'),
             p=(result['test1_exploit_F_DES'].get('permutation') or {}).get('p_two_sided')), ensure_ascii=False))


def a1_reference(stage):
    """A1 各阶段共用的前提：放行开关为空、预注册已定稿、对照实验（R2_A1_REF_EXPERIMENT）与本实验目录不同、已完成 v6.3 analysis、G1 passed。"""
    root = P.experiment()
    check_bypass_env(stage)
    prereg.require_final(stage=stage)
    ref = os.environ.get(T.A1_REF_EXPERIMENT_ENV, '').strip()
    if not ref or Path(ref).resolve() == root.resolve():
        raise ValueError(f'A1 需要 {T.A1_REF_EXPERIMENT_ENV} 指向 v6.3 主实验的实验目录，且与本实验目录不同')
    ref = Path(ref)
    if not (ref / 'analysis_v6_3-server.json').is_file():
        raise ValueError(f'对照实验 {ref} 还没有完成 v6.3 的 analysis 阶段：A1 只在 v6.3 解盲之后运行')
    gate_status = json.loads((ref / 'pilot_gate.json').read_text()).get('status')
    if gate_status != 'passed':
        raise ValueError(f'对照实验的 G1 为 {gate_status}：A1 只接在 G1 通过的 v6.3 主实验之后')
    return root, ref


def a1curves_stage():
    """v6.4.2 A1-c（探索性，不做检验）：C-hi、C-lo 种子 43–46 的第 50、100 步 adapter（对照实验目录里的 adapters/step_N，只读）在 test 上按
    分布口径评测（与 v6.3 的 N1 同一写法：评测身份为该运行的 post，输出目录为 N1 标签）；种子 42 的两步沿用 v6.3 的 N1 评测。最后写
    a1curves_results.json：每个运行在第 0（π_SFT）、50、100、150 步的 ē 与 L3 稳健成功率。"""
    root, ref = a1_reference('a1curves')
    init_model_ready('a1curves')
    chain_ready(root)
    journal_ready(root)
    l3_ready('a1curves')
    prereg.pin_a1(root, ref)
    for seed in T.A1C_EVAL_SEEDS:
        for condition in T.A1C_ARMS:
            for step in T.A1C_STEPS:
                adapter = ref / f'{condition}-{seed}' / 'adapters' / f'step_{step}'
                if not adapter.is_dir():
                    raise RuntimeError(f'缺中间检查点 {adapter}（save_freq=50 时应有 step_50、step_100 的 adapter 快照）')
                P.evaluate('post-' + condition + '-' + seed, adapter, splits=(), seed=seed, variant=VARIANT_OF[condition],
                           out_label=outputs.n1_label(condition, seed, step), dist=T.dist_spec(('test',)))
    result = outputs.a1curves_results(root, ref)
    result['prereg_sha256'] = prereg.verify()
    _write_once(root / 'a1curves_results.json', result)
    P.log('A1-c 曲线已写（探索性）：a1curves_results.json')


FUNCTIONS = dict(pilot=pilot_stage, main=main_stage, seeds=seeds_stage, analysis=analysis_stage, all=all_stage, a1kl=a1kl_stage,
                 a1curves=a1curves_stage)
