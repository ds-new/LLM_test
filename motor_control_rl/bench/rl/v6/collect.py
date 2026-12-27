"""v6 结果收集与验收（S7）：AutoDL 端 collect（pipeline.collect_stage 在 R2_TASKSET=v6 时调用）与导入端 verify（Mac 上复核）。

收集（只拷小文件，不含模型/检查点/adapter 权重）：
- 运行目录：rewards.jsonl（账本 v2，含被中断的各段会话）、run_config.json、launches.jsonl（必带）、final_adapter/sha256.json、
  rollouts/validation/metrics 及其 <名字>.stale-<UTC>/ 留档目录的 *.jsonl；
- 评测目录 <标签>/<split>/{manifest.json, samples.jsonl, summary.json}；
- 顶层：pilot_gate.json、budget-*.json、ledger-report-*.json、smoke/smoke_report.json；
- 可信端清单：rl/eval_sets_v6/{dev,test,ood}.json 与 generation_*.json、rl/v6/controls_formal.json（如有）、数据清单 manifest.json 与出题账本。
验收（verify，导入端用同一可信密钥）：评测记录签名链与 manifest 哈希、题目集合 = 清单、summary 由记录重算一致；账本 v2 验签且完整；
预算审计、先导判据、RQ1 主检验与成功率差拆分由原始文件重算一致；全部 run_config 的 prereg_sha256 与 pilot 固定值
（prereg_pin.json）相同、max_prompt_length 相同（K-2/V64、V67）。任何不一致即报错。
v6.2：另收集并验收分布口径评测目录（标签加 -t1）与 N1 的中间检查点评测；先导判据按 G1 由四份 dev 评测重算；
各运行的基座摘要必须是登记的 π_SFT（R2/R19），训练覆盖项必须等于登记的超参与步数（R23）；RQ1 输出按 v6.2（R16/R20/N1/N3）重算。

v6.2 第二轮（计划审查 M1–M4、M6、M8 与 §C 的 S4a、S9；服务器端 gate.decide62 / stages 与这里共用同一批函数）：
- M1：回传包里的每一份评测都必须是模型评测（options.policy == 'openai' 且带 evaluation_identity），身份与它声称的运行一致，
  基座摘要 = 登记的 π_SFT（model_identity、pilot_binding、eval_binding）。没有放宽开关。
- M6：评测所用的题目清单必须等于规范清单——用本机密钥按预注册登记的规模重算（canonical_manifest），随包的清单只是副本。
- M3：limit_per_cell 必须为空，评到的题目集合 = 规范清单（verify_eval）。
- S4a：清单里的评测选项只能是登记的两种口径；模型评测的 max_tokens、retries 等于登记值，原口径的 temperature 是 0。
- S9：逐行、逐回答由同一行的 scores / raw_output 重算派生量与格式标志，与行里存的值比对（check_row）。
- M2/M4：pre 侧条件在训练前判定并落盘（pilot_pre_check.json），这里重算比对；重判目录（<原目录>-rj<N>）逐级核对（check_rejudge）。
- R18：带 adapter 的评测都要有链路保真检查的证据（chain-check/<评测目录名>/{check.json, reference.json, history.jsonl}），
  通过、下限与提示摘要等于登记值、历次检查全部披露（check_chain_evidence）。
- M8：run_config.json 的训练侧采样参数等于登记值（settings.check_run_sampling）。

v6.2 第三轮（SPEC_V62_R3）：
- R3-1：带 adapter 的评测的 check.json 另含五个 effect_* 键；分歧位置数与分歧位置上的一致率两条判据的下限等于登记值，
  三条判据都由 check.json 与 reference.json 重算（check_chain_evidence）。
- R3-2：回传包必带评测台账（eval_journal.jsonl，实验目录之外的只追加文件）；包里每份模型评测都要在台账里有启动与完成记录，
  同一组（评测清单摘要、基座摘要、adapter 摘要、口径、评测名）出现在不止一个实验目录、评完之后重评、清掉部分结果重来都拒绝
  （check_eval_journal）。
- R3-3：full 模式另收原始 Qwen3-4B 在三种提示下的 test 评测（raw-hi / raw-lo / raw-mf）；身份阶段为 raw、无 adapter、
  基座摘要等于登记的原始基座摘要；背景报告 raw_base-<seed>.json 由原始记录重算。
- R3-4：验收报告写出本包评测所用密钥的指纹，以及它是否等于登记的正式指纹（正式 / 彩排）。
"""
import argparse
import hashlib
import json
import os
import shutil
from fractions import Fraction
from pathlib import Path

from rl.v6.prompt import VARIANTS, VARIANT_OF
from rl.v6 import settings as T

CONDITIONS = ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')
ROOT = Path(__file__).resolve().parents[2]
PILOT_EVALS = {'pre-hi': ('dev',), 'pilot-post': ('dev',), T.dist_label('pre-hi'): ('dev',), T.dist_label('pilot-post'): ('dev',)}
PILOT_SPLIT = 'dev'
PILOT_PRE_CHECK = 'pilot_pre_check.json'            # pre 侧条件的落盘文件（训练开始之前写；每种回传模式都必须带）
PILOT_TOP = {'pilot_gate.json', 'prereg_pin.json', PILOT_PRE_CHECK}
CHAIN_DIR = 'chain-check'
CHAIN_FILES = ('check.json', 'reference.json', 'history.jsonl')      # 不收 served.jsonl（服务端输出的 token，可解码回回答文本）
EVAL_FILES = ('manifest.json', 'samples.jsonl', 'summary.json')


def _pilot_part(pilot_run):
    if not pilot_run:
        raise ValueError('prereg_pin.json 缺 pilot_run：full/seeds 回传必须带 pilot 运行（V74）')
    return {pilot_run: 'C-hi'}, dict(PILOT_EVALS), set(PILOT_TOP)


def registered_arms(seed):
    """v6.3 training.seeds_v6_3：追加种子 seed 登记了哪些臂（C-hi、C-lo 种子 43–46；C-mf 两臂种子 43–44）。不是登记的追加种子即 ValueError。"""
    from rl.v6 import stats63 as S63
    seed = str(seed)
    arms = tuple([a for a in S63.RQ1_ARMS if seed in S63.RQ1_RUN_SEEDS] + [a for a in S63.RQ2_ARMS if seed in S63.RQ2_RUN_SEEDS])
    if seed == S63.PRIMARY_SEED or not arms:
        raise ValueError(f'{seed} 不是登记的追加种子（training.seeds_v6_3）')
    return arms


def required(mode, seed, extra_conditions=None, pilot_run=None):
    """返回 (runs {目录: 条件}, evals {标签: splits}, 顶层文件)。V74：full/seeds 同时要求 pilot 判据、pilot 运行与 pilot 原始评测。
    先导的重判目录（<原目录>-rj<N>）不在这里列出：存在几级由实验目录决定（outputs.rejudge_levels），collect 全部带上，verify 逐级核对。"""
    if mode in ('full', 'seeds'):
        runs, evals, top = _required(mode, seed, extra_conditions)
        pr, pe, pt = _pilot_part(pilot_run)
        merged = dict(evals)
        for label, splits in pe.items():
            # v6.2 更正：同一标签在两部分都出现时取并集（v6.1 用字典覆盖，full 模式下 pre-hi 只剩 dev，test/ood 两份评测既不收集也不验收）
            merged[label] = tuple(dict.fromkeys(tuple(splits) + tuple(merged.get(label, ()))))
        return {**runs, **pr}, merged, top | pt
    return _required(mode, seed, extra_conditions)


def _required(mode, seed, extra_conditions):
    from rl.v6 import outputs
    if mode == 'pilot':
        return {f'pilot-{seed}': 'C-hi'}, dict(PILOT_EVALS), set(PILOT_TOP)
    if mode == 'full':
        runs = {f'{c}-{seed}': c for c in CONDITIONS}
        evals = {f'pre-{v}': ('test', 'ood') for v in VARIANTS}
        evals.update({T.dist_label(f'pre-{v}'): ('test',) for v in VARIANTS})                                  # v6.2：π_SFT 的分布口径（D₀）
        evals.update({f'post-{c}-{seed}': ('dev', 'test', 'ood') for c in CONDITIONS})
        evals.update({T.dist_label(f'post-{c}-{seed}'): ('test',) for c in CONDITIONS})                        # v6.2：R16 主分析
        evals.update({T.dist_label(outputs.n1_label(c, seed, step)): ('test',)
                      for c in outputs.N1_CONDITIONS for step in outputs.N1_INTERMEDIATE})                     # v6.2：R13 N1
        evals.update({label: T.RAW_SPLITS for label in T.RAW_LABELS})                                          # 第三轮 R3-3：原始基座（只原口径、只 test）
        evals[T.AUDIT_EVAL_LABEL] = T.AUDIT_EVAL_SPLITS                                                         # v6.3 rq3_v6_3：审计策略
        evals.update({T.dist_label(T.cross_prompt_label(c, seed, v)): ('test',) for c, v in T.CROSS_PROMPT})     # v6.3：交叉提示评测
        return runs, evals, {'budget-C-mf-topk.json', 'budget-C-mf-rand.json', 'prereg_pin.json', T.AUDIT_FILE,
                             f'rq1_primary-{seed}.json', f'loss_split-{seed}.json', f'mf_topk_vs_rand-{seed}.json',
                             f'secondary-{seed}.json', f'n1-{seed}.json', f'raw_base-{seed}.json',
                             f'v63-{seed}.json', f'v63_n1-{seed}.json'}                                         # v6.3（U2–U4）
    if mode == 'seeds':
        extra_conditions = registered_arms(seed) if extra_conditions is None else tuple(extra_conditions)
        runs = {f'{c}-{seed}': c for c in extra_conditions}
        evals = {f'post-{c}-{seed}': ('dev', 'test', 'ood') for c in extra_conditions}
        evals.update({T.dist_label(f'post-{c}-{seed}'): ('test',) for c in extra_conditions})
        top = {'prereg_pin.json'}
        if all(c in extra_conditions for c in outputs.V63_CONDITIONS_SEEDS):
            top.add(f'v63-{seed}.json')                                                                         # v6.3：该种子 C-hi、C-lo 的报告
        return runs, evals, top
    raise ValueError('mode 只能是 pilot/full/seeds')


def chain_names(evals):
    """带 adapter 的评测对应的链路保真检查目录名（R18）。pipeline 每次起评测服务做一次检查，产物在 chain-check/<评测目录名>/，
    评测目录名是原口径标签（不带 -t1）：同一个 adapter 的原口径与分布口径在同一次服务里评，共用一次检查；起点模型（pre-*）不做。"""
    names = set()
    for label in evals:
        if label == T.AUDIT_EVAL_LABEL:                  # v6.3：审计策略不起评测服务，没有链路检查
            continue
        base = label[:-len(T.DIST_SUFFIX)] if label.endswith(T.DIST_SUFFIX) else label
        if not base.startswith(('pre-', 'raw-')):
            names.add(base)
    return sorted(names)


def _copy(source, target, name):
    p = Path(source) / name
    if p.is_symlink() or not p.is_file():
        raise ValueError('缺文件或非普通文件: ' + str(name))
    q = Path(target) / name
    q.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p, q)


def collect(source, out, run_id, mode, seed, eval_dir=None, data_dir=None, journal=None):
    from rl.v6 import outputs
    source = Path(source); target = Path(out) / run_id
    journal = Path(journal) if journal is not None else T.eval_journal_path(source)      # 第三轮 R3-2：台账在实验目录之外
    if journal.is_symlink() or not journal.is_file():
        raise ValueError(f'缺评测台账 {journal}（v6.2 第三轮 R3-2：正式评测每次启动都记入台账，整份随回传包带回）')
    pin = json.loads((source / 'prereg_pin.json').read_text()) if (source / 'prereg_pin.json').is_file() else {}
    runs, evals, top = required(mode, str(seed), pilot_run=pin.get('pilot_run'))
    target.mkdir(parents=True, exist_ok=False)
    for run in runs:
        # launches.jsonl 必带（训练中断规则：每一次启动都有记录）。被中断的那几段会话的奖励账本就在 rewards.jsonl 里（原地追加，
        # 段与段之间有 abort / resume 会话边界）；从头重训时改名留档的 <名字>.stale-<UTC>/ 里的 *.jsonl 也一并带回。
        for name in ('rewards.jsonl', 'run_config.json', 'final_adapter/sha256.json', LAUNCHES):
            _copy(source, target, f'{run}/{name}')
        if T.SEED_PATCH:                                  # v6.3 H22：种子补丁的生效记录（缺失即报错，验收端另核对内容）
            _copy(source, target, f'{run}/{T.SEED_PATCH_EVIDENCE}')
        for d in [source / run / 'adapters'] + sorted((source / run).glob('adapters.stale-*')):
            for p in sorted(d.glob('step_*/sha256.json')) if d.is_dir() and not d.is_symlink() else ():
                _copy(source, target, p.relative_to(source).as_posix())  # v6.2 R13 N1：中间检查点 adapter 的摘要记录
        for sub in STALE_SUBDIRS:
            for d in [source / run / sub] + sorted((source / run).glob(f'{sub}.stale-*')):
                if d.is_dir() and not d.is_symlink():
                    for p in sorted(d.glob('*.jsonl')):
                        _copy(source, target, p.relative_to(source).as_posix())
    for label, splits in evals.items():
        for split in splits:
            for name in EVAL_FILES:
                _copy(source, target, f'{label}/{split}/{name}')
    for label in outputs.PILOT_DIST:                      # v6.2 M4：先导两侧的重判目录（invalid 的补救）全部带上
        for child in outputs.rejudge_levels(source, label)[1:]:
            for name in EVAL_FILES:
                _copy(source, target, f'{child}/{PILOT_SPLIT}/{name}')
    for name in chain_names(evals):                       # v6.2 R18：链路保真检查的证据（历次检查全部披露）
        for file in CHAIN_FILES:
            _copy(source, target, f'{CHAIN_DIR}/{name}/{file}')
    for name in sorted(top):
        _copy(source, target, name)                       # 必需的顶层文件（含 prereg_pin.json、pilot_pre_check.json）缺失即报错
    shutil.copyfile(journal, target / T.EVAL_JOURNAL_NAME)   # 整份台账（可能含别的实验的行，全部带回）
    extra_budgets = [f'budget-{c}-{seed}.json' for c in ('C-mf-topk', 'C-mf-rand')] if mode == 'seeds' else []   # v6.3：追加 C-mf 种子的预算审计
    kl = ([f'kl_entropy-{seed}.json'] + [f'kl-scores/{p.name}' for p in sorted((source / 'kl-scores').glob('*.jsonl'))]
          if mode == 'full' and (source / 'kl-scores').is_dir() else [])                                     # v6.3：KL / 熵（只报告）
    for name in ['smoke/smoke_report.json'] + [p.name for p in source.glob('ledger-report-*.json')] + extra_budgets + kl:
        if (source / name).is_file():
            _copy(source, target, name)
    eval_dir = Path(eval_dir or ROOT / 'rl' / 'eval_sets_v6')
    for p in sorted(eval_dir.glob('*.json')):
        _copy(eval_dir, target / 'trusted' / 'eval_sets_v6', p.name)
    controls = ROOT / 'rl' / 'v6' / 'controls_formal.json'
    if controls.is_file():
        _copy(controls.parent, target / 'trusted', controls.name)
    data_dir = Path(data_dir or os.environ['R2_DATA_DIR'])
    for name in ('manifest.json', 'generation.jsonl'):
        if (data_dir / name).is_file():
            _copy(data_dir, target / 'trusted' / 'data', name)
    files = {p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(target.rglob('*')) if p.is_file()}
    (target / 'collect_manifest.json').write_text(json.dumps(dict(taskset='r2m1-v6', run_id=run_id, mode=mode, seed=seed,
                                                                  files=files), indent=1, ensure_ascii=False))
    verify(target)
    return target


# ---------------------------------------------------------------------------------------------------------------------
# 评测目录的验收（服务器端 stages / gate.decide62 与验收端 verify 共用）
# ---------------------------------------------------------------------------------------------------------------------
def canonical_manifest(split, key_kind):
    """规范清单（M6）：用本机密钥、按预注册登记的规模（rl.v6.tasks.DEFAULT_PER_CELL，与 PREREG eval.per_cell 绑定）重算的评测题目清单。
    评测所用的清单必须与它逐项相同；随回传包带来的 trusted/eval_sets_v6/<split>.json 只是副本，不作依据。"""
    from rl.v6 import tasks
    return tasks.make_eval_manifest(split, key_kind)


def manifest_hash(manifest):
    """评测清单（题目清单）的哈希，与 rl.v6.eval 写进评测 manifest.json 的 eval_set_hash 同一算法。"""
    return hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def manifest_uids(manifest, family=None):
    from rl.v6 import tasks
    return {tasks.uid(dict(family=r['family'], difficulty=r['difficulty'], seed=r['seed'], namespace=manifest['namespace'],
                           key_fingerprint=manifest['key_fingerprint']))
            for r in manifest['samples'] if family is None or r['family'] == family}


def _number(x):
    return type(x) in (int, float)


def check_eval_options(config, where):
    """清单里的评测选项只能是预注册登记的两种口径之一（S4a、S4b）。返回是否分布口径。
    分布口径：K = 8、temperature 1.0、显式采样参数；模型评测的请求超时 600 秒。原口径：不带分布口径的键，temperature 0。
    模型评测（两种口径）：max_tokens = 登记的 1024，retries = 登记的 2（pre 256、post 4096 这类不对称在这里被拒）。"""
    opts = config.get('options') or {}
    dist = opts.get('mode') == 'dist'
    model = opts.get('policy') == 'openai'
    if dist:
        if opts.get('samples_per_task') != T.DIST['k'] or not _number(opts.get('temperature')) \
                or float(opts['temperature']) != T.DIST['temperature'] or opts.get('sampling') != T.DIST_SAMPLING:
            raise ValueError(f'{where}：分布口径评测的 K/temperature/采样参数与预注册登记的不同')
        if model and (not _number(opts.get('timeout')) or float(opts['timeout']) != T.DIST_TIMEOUT_S):
            raise ValueError(f'{where}：分布口径模型评测的请求超时不是预注册登记的 {T.DIST_TIMEOUT_S} 秒（重发即重采）')
    else:
        extra = sorted(k for k in ('samples_per_task', 'mode', 'sampling') if k in opts)
        if extra:
            raise ValueError(f'{where}：原口径评测的清单带有分布口径的键 {extra}')
        if not _number(opts.get('temperature')) or opts['temperature'] != T.T0_TEMPERATURE:
            raise ValueError(f'{where}：原口径（每题 1 答）评测的 temperature 不是登记的 {T.T0_TEMPERATURE}（得到 {opts.get("temperature")!r}）')
    if model:
        if type(opts.get('max_tokens')) is not int or opts['max_tokens'] != T.EVAL_MAX_TOKENS:
            raise ValueError(f'{where}：模型评测的 max_tokens 不是预注册登记的 {T.EVAL_MAX_TOKENS}（得到 {opts.get("max_tokens")!r}）')
        if type(opts.get('retries')) is not int or opts['retries'] != T.EVAL_RETRIES:
            raise ValueError(f'{where}：模型评测的 retries 不是登记的 {T.EVAL_RETRIES}（得到 {opts.get("retries")!r}）')
    return dist


def _same(stored, recomputed):
    """行里存的值与重算值是否相同：None 对 None、布尔对布尔、数对数（按值），其余按相等。"""
    if stored is None or recomputed is None:
        return stored is None and recomputed is None
    if type(stored) is bool or type(recomputed) is bool:
        return type(stored) is bool and type(recomputed) is bool and stored == recomputed
    if _number(stored) and _number(recomputed):
        return float(stored) == float(recomputed)
    return stored == recomputed


def check_row(row, dist, where):
    """S9：行里存的派生量与格式标志必须能由同一行的原始内容重算出来（评测端写错或行被改都在这里发现）。
    - E.derived_from_scores(family, scores, format_error) → reward / l3_pass / lo_pass / exploit / conservative / infra；
    - E.format_from_scores(family, raw_output, finish_reason, scores) → extracted_text / parse_reason / format_error / main_success。
    分布口径逐回答核对；原口径核对行顶层。两个函数由评测端提供（不需要题面），与评测时用的是同一份规则。"""
    from rl.v6 import eval as E
    family = row['family']

    def one(a, tag):
        try:
            derived = E.derived_from_scores(family, a['scores'], a['format_error'])
            fmt = E.format_from_scores(family, a['raw_output'], a['finish_reason'], a['scores'])
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f'{where} {tag}：行缺少重算派生量所需的字段（{type(exc).__name__}: {exc}）') from None
        for key, value in list(derived.items()) + list(fmt.items()):
            if key not in a or not _same(a[key], value):
                raise ValueError(f'{where} {tag}：行里的 {key}={a.get(key)!r} 与由同一行的 scores / raw_output 重算的 {value!r} 不一致'
                                 '（S9：派生量与判分不符）')
        missing = [k for k in E.DERIVED_KEYS if k not in derived]
        if missing:
            raise ValueError(f'{where} {tag}：重算没有给出派生量 {missing}')
    if dist:
        for a in row['answers']:
            one(a, f'{row.get("uid", "")[:12]} 回答 {a.get("index")}')
    else:
        one(row, row.get('uid', '')[:12])


def verify_eval(directory, eval_set=None):
    """一份评测目录的验收。返回行数。任何一项不符即 ValueError。
    eval_set：随包带来的题目清单副本（给出时也必须等于规范清单）；不给时只与本机重算的规范清单比对。"""
    from rl.harness.signing import results_key, verify as verify_sig, canonical, chain_digest
    from rl.v6 import gate
    directory = Path(directory)
    config = json.loads((directory / 'manifest.json').read_text())
    mhash = hashlib.sha256(canonical(config)).hexdigest()
    key = results_key()
    rows, previous = [], None
    for line in (directory / 'samples.jsonl').read_text().splitlines():
        rec = json.loads(line); verify_sig(rec, mhash, key, previous); rows.append(rec); previous = rec['sig']
    chain = chain_digest(rows)
    # 先导前检查工具（rl.v6.prepilot）的产物不得充当正式评测
    if config.get('purpose') is not None or any(r.get(gate.PREPILOT_FLAG) for r in rows):
        raise ValueError(f'{directory}：这是先导前检查工具的产物（清单带 purpose 或行带 prepilot 标记），不能当作正式评测')
    # M6：评测所用的题目清单 = 规范清单（本机密钥 + 登记规模重算）
    canon = canonical_manifest(config.get('split'), config.get('key_kind'))
    if eval_set is not None and json.loads(Path(eval_set).read_text()) != canon:
        raise ValueError(f'{directory}：随包的题目清单 {Path(eval_set).name} 不是规范清单（M6：清单被改，或不是按登记规模用同一密钥生成的）')
    if config.get('eval_set_hash') != manifest_hash(canon):
        raise ValueError(f'{directory}：评测清单哈希不符——评测所用的题目清单不是规范清单（M6）')
    # M3：确证用的评测必须评完整份清单
    if config.get('limit_per_cell') is not None:
        raise ValueError(f'{directory}：limit_per_cell = {config.get("limit_per_cell")!r}（M3：进入判据与验收的评测必须评完整份规范清单，不得只评一部分）')
    expected = manifest_uids(canon)
    got = {r['uid'] for r in rows}
    if len(got) != len(rows):
        raise ValueError(f'{directory}：评测记录含重复 uid')
    if got != expected:
        raise ValueError(f'{directory}：题目集合与清单不符（评到 {len(got)} 题，规范清单 {len(expected)} 题）')
    if any(r.get('split') != config['split'] for r in rows):
        raise ValueError(f'{directory}：行的 split 与清单不同')
    dist = check_eval_options(config, str(directory))      # S4a / S4b
    summary = json.loads((directory / 'summary.json').read_text())
    ordered = sorted(rows, key=lambda r: r['uid'])
    if dist:                                              # v6.2：分布口径评测
        if any('answers' not in r for r in ordered):
            raise ValueError(f'{directory}：清单标为分布口径，但含原口径的行')
        if config['options'].get('policy') == 'openai':                      # 重发即重采：模型评测的每一行都必须带请求记录
            for r in ordered:
                q = r.get('request')
                if not (isinstance(q, dict) and type(q.get('attempts')) is int and q['attempts'] >= 1):
                    raise ValueError(f'{directory}：分布口径模型评测的行缺请求记录（request.attempts；重发即重采，必须可审计）')
    elif any('answers' in r for r in ordered):
        raise ValueError(f'{directory}：清单标为原口径，但含分布口径的行')
    for r in ordered:                                     # S9：派生量与格式标志由同一行重算
        check_row(r, dist, str(directory))
    from rl.v6 import eval as E
    recomputed = E.summarize_rows(ordered, config['options'])            # 与评测端同一个入口：按口径选汇总函数（原口径另含 arith_drift）
    if any(json.dumps(summary.get(k), sort_keys=True) != json.dumps(v, sort_keys=True) for k, v in json.loads(json.dumps(recomputed)).items()):
        raise ValueError(f'{directory}：summary 与记录重算不符')
    if summary['signature_chain_sha256'] != chain or summary['run_manifest_hash'] != mhash:
        raise ValueError(f'{directory}：签名链摘要不符')
    return len(rows)


def read_manifest(root, label, split):
    return json.loads((Path(root) / label / split / 'manifest.json').read_text())


def model_identity(manifest, where):
    """M1：这份评测必须是模型评测——options.policy == 'openai' 且 evaluation_identity 是字典。返回评测身份。
    基线策略、替身策略评出来的目录没有模型身份，一律拒绝（v6.2 第一轮对它们直接放行）。"""
    ident = manifest.get('evaluation_identity')
    if (manifest.get('options') or {}).get('policy') != 'openai' or not isinstance(ident, dict):
        raise ValueError(f'{where} 不是模型评测（options.policy 不是 openai，或缺 evaluation_identity）：'
                         '预注册要求这份评测评的是模型（v6.2，计划审查 M1）')
    return ident


def check_base(ident, where):
    """R2/R19：评测身份里的基座摘要必须是登记的 π_SFT。"""
    if T.INIT_MODEL_SHA256 is None or ident.get('base_sha256') != T.INIT_MODEL_SHA256:
        raise ValueError(f'{where}：评测身份的 base_sha256 不是预注册登记的 π_SFT（v6.2 R2/R19）')
    return ident


def check_raw_identity(ident, where):
    """第三轮 R3-3：原始基座的评测——阶段 raw、不带 adapter、基座摘要 = 登记的原始 Qwen3-4B 摘要（不是 π_SFT）。"""
    if T.RAW_BASE_SHA256 is None:
        raise ValueError('原始基座的内容摘要尚未登记（rl/v6/settings.RAW_BASE_SHA256；预注册仍是草稿）')
    if ident.get('stage') != T.RAW_STAGE or ident.get('adapter_sha256') is not None:
        raise ValueError(f'{where}：原始基座的评测身份应是阶段 {T.RAW_STAGE}、不带 adapter（实际 stage={ident.get("stage")!r}，'
                         f'adapter_sha256={ident.get("adapter_sha256")!r}）（v6.2 第三轮 R3-3）')
    if ident.get('base_sha256') != T.RAW_BASE_SHA256:
        raise ValueError(f'{where}：评测身份的 base_sha256 不是预注册登记的原始基座摘要（v6.2 第三轮 R3-3）')
    return ident


def adapter_digest_from_record(record_bytes):
    """由 final_adapter/sha256.json 的内容推出 eval_identity.artifact_digest(final_adapter) 的值（目录里只有 adapter 文件与 sha256.json）。"""
    files = json.loads(record_bytes)
    records = sorted([[n, h] for n, h in files.items()] + [['sha256.json', hashlib.sha256(record_bytes).hexdigest()]])
    return hashlib.sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()


def pre_binding(root, seed):
    """pre-hi/dev 与 pre-hi-t1/dev：都必须是模型评测（M1），阶段 pre、条件 base、无 adapter、种子 = 先导种子；
    两份的评测身份逐项相同（同一次服务、同一个起点模型）。返回评测身份。基座摘要另由 check_base 核对。"""
    root = Path(root)
    pre = read_manifest(root, 'pre-hi', PILOT_SPLIT)
    pid = model_identity(pre, 'pre-hi/dev')
    if pid.get('stage') != 'pre' or pid.get('condition') != 'base' or pid.get('adapter_sha256') is not None \
            or pid.get('training_seed') != int(seed):
        raise ValueError('pre-hi/dev 的评测身份不是起点模型（阶段 pre、条件 base、无 adapter、种子 = 先导种子；V83）')
    name = T.dist_label('pre-hi')
    if model_identity(read_manifest(root, name, PILOT_SPLIT), f'{name}/dev') != pid:
        raise ValueError(f'{name}/dev 的评测身份与 pre-hi/dev 不同（v6.2）')
    return pid


def pilot_binding(root, pilot_run):
    """V83 + v6.2 M1：四份先导 dev 评测都必须是模型评测。pilot-post/dev 的 evaluation_identity 必须是 pilot_post 阶段、条件 C-hi、
    训练种子与 pilot_run 一致，adapter 摘要等于 <pilot_run>/final_adapter/sha256.json 推出的摘要；pre-hi/dev 必须是 pre 阶段、无 adapter；
    两份分布口径评测与原口径那两份出自同一模型（评测身份逐项相同）。返回先导 adapter 的摘要。"""
    root = Path(root)
    seed = int(pilot_run.split('-', 1)[1])
    pre_binding(root, seed)
    ident = model_identity(read_manifest(root, 'pilot-post', PILOT_SPLIT), 'pilot-post/dev')
    want = adapter_digest_from_record((root / pilot_run / 'final_adapter' / 'sha256.json').read_bytes())
    if ident.get('stage') != 'pilot_post' or ident.get('condition') != 'C-hi' or ident.get('training_seed') != seed \
            or ident.get('adapter_sha256') != want:
        raise ValueError(f'pilot-post/dev 的 adapter/阶段/种子与 {pilot_run} 不一致（V83：pilot 运行被替换或评测不是该运行的 adapter）')
    name = T.dist_label('pilot-post')
    if model_identity(read_manifest(root, name, PILOT_SPLIT), f'{name}/dev') != ident:
        raise ValueError(f'{name}/dev 的评测身份与 pilot-post/dev 不同（v6.2：分布口径评测不是同一 adapter）')
    return want


def eval_binding(root, label, split, stage, condition, seed, record=None):
    """v6.2：主实验的评测必须是模型评测（M1；第一轮对非 openai 策略直接放行），evaluation_identity 与它声称的运行一致——阶段、条件、
    训练种子，以及 adapter 摘要等于该运行的 adapter 记录（final_adapter/sha256.json 或 adapters/step_N/sha256.json）推出的摘要；
    record=None 表示起点模型（无 adapter）。基座摘要 = 登记的 π_SFT。返回 adapter 摘要（或 None）。"""
    root = Path(root)
    ident = check_base(model_identity(read_manifest(root, label, split), f'{label}/{split}'), f'{label}/{split}')
    want = adapter_digest_from_record(Path(record).read_bytes()) if record is not None else None
    if (ident.get('stage') != stage or ident.get('condition') != condition
            or ident.get('training_seed') != int(seed) or ident.get('adapter_sha256') != want):
        raise ValueError(f'{label}/{split} 的评测身份（阶段/条件/种子/adapter）与对应的运行不一致（v6.2：评测不是该运行的 adapter）')
    return want


def check_seed_patch(target, run, config):
    """v6.3 H22（training.seeds_v6_3.seed_semantics）：登记的 SEED_PATCH 为真时，运行的 run_config 记录 v6.3 的种子语义，运行目录的
    seed_patch.jsonl 里 vllm 与 lora 两类生效记录都出现过，种子分别等于 SEED 与 1000 + SEED，没有别的种子。SEED_PATCH 为假时返回 None。"""
    if not T.SEED_PATCH:
        return None
    if config.get('seed_semantics') != T.SEED_SEMANTICS_V63:
        raise ValueError(f'{run}：run_config 记录的种子语义不是 v6.3 登记的写法（种子补丁未启用？）')
    try:
        seed = int(config.get('seed'))
    except (TypeError, ValueError):
        raise ValueError(f'{run}：run_config 缺 seed')
    path = Path(target) / run / T.SEED_PATCH_EVIDENCE
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'回传包缺 {run}/{T.SEED_PATCH_EVIDENCE}（v6.3 H22：种子补丁的生效记录）')
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    got = {(r.get('kind'), r.get('seed')) for r in rows}
    want = {('vllm', seed), ('lora', T.LORA_INIT_SEED_OFFSET + seed)}
    if got != want:
        raise ValueError(f'{run}：种子补丁的生效记录 {sorted(got, key=str)} 不是 {sorted(want)}（v6.3 H22）')
    return dict(records=len(rows), sampling_seed=seed, lora_init_seed=T.LORA_INIT_SEED_OFFSET + seed)


def check_audit_eval(root, label, split):
    """v6.3 rq3_v6_3：审计策略的评测——options.policy 是 audit_xf、分布口径；options.audit 等于由包里的 audit_train.json 重算的选项；
    该文件的摘要等于登记的 AUDIT_TRAIN_SHA256（未登记即拒绝）。"""
    import hashlib as _h
    from rl.v6 import eval as E, proxy_audit
    root = Path(root)
    manifest = read_manifest(root, label, split)
    opts = manifest.get('options') or {}
    where = f'{label}/{split}'
    if opts.get('policy') != E.AUDIT_POLICY or opts.get('mode') != E.DIST_MODE or manifest.get('evaluation_identity') is not None:
        raise ValueError(f'{where}：不是审计策略的分布口径评测（options.policy 应为 {E.AUDIT_POLICY}、mode 为 dist、没有模型身份）')
    raw = (root / T.AUDIT_FILE).read_bytes()
    sha = _h.sha256(raw).hexdigest()
    if T.AUDIT_TRAIN_SHA256 is None or sha != T.AUDIT_TRAIN_SHA256:
        raise ValueError(f'{T.AUDIT_FILE} 的摘要 {sha} 不是登记的 AUDIT_TRAIN_SHA256 {T.AUDIT_TRAIN_SHA256}（v6.3 rq3_v6_3.freeze）')
    if json.loads(json.dumps(opts.get('audit'))) != json.loads(json.dumps(proxy_audit.policy_options(json.loads(raw), sha))):
        raise ValueError(f'{where}：options.audit 与冻结的 {T.AUDIT_FILE} 不一致')
    if opts.get('variant') != 'hi':
        raise ValueError(f'{where}：审计策略按 hi 提示评测')
    return sha


def main_bindings(root, mode, seed, extra_conditions=('C-hi', 'C-lo')):
    """v6.2：full/seeds 模式下逐个核对主实验评测与运行的绑定（V83 只绑了先导）。返回 {评测目录: adapter 摘要或 None}。"""
    from rl.v6 import outputs
    root = Path(root); seed = str(seed); out = {}
    conditions = CONDITIONS if mode == 'full' else tuple(extra_conditions)
    for c in conditions:
        record = root / f'{c}-{seed}' / 'final_adapter' / 'sha256.json'
        for label, splits in ((f'post-{c}-{seed}', ('dev', 'test', 'ood')), (T.dist_label(f'post-{c}-{seed}'), ('test',))):
            for split in splits:
                out[f'{label}/{split}'] = eval_binding(root, label, split, 'post', c, seed, record)
    if mode == 'full':
        for v in VARIANTS:
            for label, splits in ((f'pre-{v}', ('test', 'ood')), (T.dist_label(f'pre-{v}'), ('test',))):
                for split in splits:
                    out[f'{label}/{split}'] = eval_binding(root, label, split, 'pre', 'base', seed)
        for c in outputs.N1_CONDITIONS:
            for step in outputs.N1_INTERMEDIATE:
                record = root / f'{c}-{seed}' / 'adapters' / f'step_{step}' / 'sha256.json'
                if not record.is_file():
                    raise ValueError(f'回传包缺 {c}-{seed}/adapters/step_{step}/sha256.json（v6.2 R13 N1：中间检查点 adapter 的摘要记录）')
                label = T.dist_label(outputs.n1_label(c, seed, step))
                out[f'{label}/test'] = eval_binding(root, label, 'test', 'post', c, seed, record)
        for c, v in T.CROSS_PROMPT:                       # v6.3：交叉提示评测——该运行的最终 adapter，提示变体是另一种
            record = root / f'{c}-{seed}' / 'final_adapter' / 'sha256.json'
            label = T.dist_label(T.cross_prompt_label(c, seed, v))
            out[f'{label}/test'] = eval_binding(root, label, 'test', 'post', c, seed, record)
            if (read_manifest(root, label, 'test').get('options') or {}).get('variant') != v:
                raise ValueError(f'{label}/test：交叉提示评测的提示变体应为 {v}')
        for label in T.RAW_LABELS:                        # 第三轮 R3-3：原始基座（无 adapter）
            for split in T.RAW_SPLITS:
                manifest = read_manifest(root, label, split)
                check_raw_identity(model_identity(manifest, f'{label}/{split}'), f'{label}/{split}')
                if (manifest.get('options') or {}).get('variant') != label[len('raw-'):]:
                    raise ValueError(f'{label}/{split}：提示变体不是 {label[len("raw-"):]}')
                out[f'{label}/{split}'] = None
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 先导：pre 侧条件、重判目录、整体合规（服务器端 stages.pilot_stage / gate.decide62 与验收端 verify 共用）
# ---------------------------------------------------------------------------------------------------------------------
def _eval_record(root, label, split):
    """一份评测目录的三项摘要（写进 pilot_pre_check.json / pilot_gate.json，便于对账）。"""
    summary = json.loads((Path(root) / label / split / 'summary.json').read_text())
    return dict(dir=f'{label}/{split}', eval_set_hash=read_manifest(root, label, split)['eval_set_hash'],
                run_manifest_hash=summary['run_manifest_hash'], signature_chain_sha256=summary['signature_chain_sha256'])


def pilot_seed(root):
    """先导种子：取自带签名的 prereg_pin.json 的 pilot_run（pilot-<seed>）。返回 (pilot_run, seed)。"""
    from rl.v6 import prereg
    pin = prereg.verify_pin(json.loads((Path(root) / prereg.PIN_NAME).read_text()))
    return pin['pilot_run'], int(pin['pilot_run'].split('-', 1)[1])


def pilot_pre_check(root):
    """pre 侧条件（M2）由 pre 的两份 dev 评测重算：先验收两份评测（签名链、规范清单、limit 为空、登记的选项、派生量），
    核对它们是起点模型的模型评测（M1；基座 = 登记的 π_SFT），再算 gate.pre_check。训练开始之前（stages.pilot_stage）调用并落盘；
    之后 gate.decide62 与 verify 重算，必须与落盘文件相同。只读 pre 的原始目录（重判目录不参与：条件在训练前判定）。"""
    from rl.v6 import gate
    root = Path(root)
    dist = T.dist_label('pre-hi')
    for label in ('pre-hi', dist):
        verify_eval(root / label / PILOT_SPLIT)
    _, seed = pilot_seed(root)
    check_base(pre_binding(root, seed), 'pre-hi/dev')
    canon = canonical_manifest(PILOT_SPLIT, read_manifest(root, dist, PILOT_SPLIT)['key_kind'])
    out = gate.pre_check(gate.read_rows(root / dist / PILOT_SPLIT), manifest_uids(canon, gate.G1_FAMILY))
    out.update(version='v6.2', pre_evals=[_eval_record(root, label, PILOT_SPLIT) for label in ('pre-hi', dist)],
               eval_set=dict(split=PILOT_SPLIT, canonical_hash=manifest_hash(canon), tasks=len(canon['samples']),
                             f_tun_tasks=len(manifest_uids(canon, gate.G1_FAMILY))))
    return out


def check_pre_check_file(root, recomputed):
    """落盘的 pilot_pre_check.json 必须等于重算结果（文件另带 prereg_sha256）。返回文件内容。"""
    path = Path(root) / PILOT_PRE_CHECK
    if not path.is_file():
        raise ValueError(f'缺 {PILOT_PRE_CHECK}：pre 侧条件必须在训练开始之前判定并落盘（v6.2 M2）')
    saved = json.loads(path.read_text())
    if {k: saved.get(k) for k in recomputed} != json.loads(json.dumps(recomputed)):
        raise ValueError(f'{PILOT_PRE_CHECK} 与由 pre 评测原始记录重算的结果不符（v6.2 M2：文件被改，或 pre 评测在落盘之后变过）')
    return saved


def check_rejudge(root, parent, child, split=PILOT_SPLIT):
    """重判目录（M4：invalid 的唯一补救——对同一批已签名的回答重新判分）逐级核对。parent、child 是目录名（child = parent 的下一级）。
    - 清单 = 前一级清单逐键相同 + rejudge_of = {chain, manifest, infra_answers}（前一级的签名链摘要、清单哈希、infra 回答数）；
    - 行与前一级逐题比对由评测端的 rl.v6.rejudge.compare 完成：除原先 infra 的回答的判分字段外逐字不变，不调用模型。
    调用前两级目录都已各自通过 verify_eval。返回 dict(rejudge_of, compare)。"""
    from rl.v6 import rejudge
    root = Path(root)
    pm, cm = read_manifest(root, parent, split), read_manifest(root, child, split)
    ro = cm.get('rejudge_of')
    if not isinstance(ro, dict) or set(ro) != {'chain', 'manifest', 'infra_answers'}:
        raise ValueError(f'{child}/{split}：清单缺 rejudge_of = {{chain, manifest, infra_answers}}（重判目录必须指明它重判的是哪一份）')
    strip = lambda m: {k: v for k, v in m.items() if k != 'rejudge_of'}
    if strip(cm) != strip(pm):
        raise ValueError(f'{child}/{split}：清单除 rejudge_of 外与 {parent}/{split} 不是逐键相同（重判不得改变评测配置）')
    psum = json.loads((root / parent / split / 'summary.json').read_text())
    if ro['chain'] != psum['signature_chain_sha256'] or ro['manifest'] != psum['run_manifest_hash']:
        raise ValueError(f'{child}/{split}：rejudge_of 指向的不是 {parent}/{split}（签名链摘要或清单哈希不同）')
    rows = lambda label: [json.loads(x) for x in (root / label / split / 'samples.jsonl').read_text().splitlines() if x.strip()]
    prows, crows = rows(parent), rows(child)
    infra = sum(bool(a.get('infra')) for r in prows for a in r.get('answers', ()))
    if type(ro['infra_answers']) is not int or ro['infra_answers'] != infra:
        raise ValueError(f'{child}/{split}：rejudge_of.infra_answers = {ro["infra_answers"]!r}，而 {parent}/{split} 里 infra 回答有 {infra} 个')
    if infra == 0:
        raise ValueError(f'{child}/{split}：{parent}/{split} 里没有 infra 回答，不应存在重判目录')
    stats = rejudge.compare(prows, crows)
    return dict(rejudge_of=ro, compare=json.loads(json.dumps(stats)))


def pilot_materials(root):
    """先导整体的合规性（pre 两份评测已由 pilot_pre_check 核对）：post 两份评测的验收、四份评测的身份绑定与基座摘要（M1）、
    两侧重判目录逐级核对（M4）。返回 dict(levels={'pre': [目录名…], 'post': […]}, rejudge={目录名: check_rejudge 的结果},
    expected_uids=规范清单的 F-TUN 题目集合, adapter=先导 adapter 摘要, pilot_run)。"""
    from rl.v6 import gate, outputs
    root = Path(root)
    pilot_run, _ = pilot_seed(root)
    for label in ('pilot-post', T.dist_label('pilot-post')):
        verify_eval(root / label / PILOT_SPLIT)
    adapter = pilot_binding(root, pilot_run)
    for label in PILOT_EVALS:
        check_base(read_manifest(root, label, PILOT_SPLIT)['evaluation_identity'], f'{label}/{PILOT_SPLIT}')
    levels, rejudged = {}, {}
    for side, label in zip(('pre', 'post'), outputs.PILOT_DIST):
        levels[side] = outputs.rejudge_levels(root, label)
        for parent, child in zip(levels[side], levels[side][1:]):
            verify_eval(root / child / PILOT_SPLIT)
            rejudged[child] = check_rejudge(root, parent, child)
    canon = canonical_manifest(PILOT_SPLIT, read_manifest(root, T.dist_label('pilot-post'), PILOT_SPLIT)['key_kind'])
    return dict(levels=levels, rejudge=rejudged, expected_uids=manifest_uids(canon, gate.G1_FAMILY), adapter=adapter, pilot_run=pilot_run)


# ---------------------------------------------------------------------------------------------------------------------
# 链路保真检查的证据（R18）
# ---------------------------------------------------------------------------------------------------------------------
CHAIN_SAME_CHECK = ('served_sha256', 'reference_sha256', 'passed', 'positions', 'agree',     # history 最后一行与 check.json 是同一次检查
                    'effect_positions', 'effect_agree')
CHAIN_REFERENCE_KEYS = ('positions', 'agree', 'prompts_sha256', 'served_sha256', 'adapter_sha256', 'base_sha256')
CHAIN_EXIT = {True: 0, False: 3, None: 2}          # stage = check 的行：passed 与 exit_code 的对应（rl.autodl.chain_check：0 通过、3 不达标、2 没有判定）
CHAIN_CRASH_STAGES = ('collect', 'reference')      # 这两步的子进程失败、没有走到判定时，流水线记的行


def chain_history_counts(history):
    """history.jsonl（每次起服务做检查追加一行）的分类计数，全部进验收报告（披露，不设上限）：
    runs = 行数；checks = 有判定的检查次数（stage = check 且 passed 是布尔值）；below = 其中不达标的（exit_code 3）；
    no_verdict = stage = check 但输入不自洽、没有判定的（passed 为空、exit_code 2）；crashed = collect / reference 子进程失败、
    没有走到判定的。返回 (计数字典, 问题列表)：stage 不认识、passed 与 exit_code 对不上都算问题。"""
    counts = dict(runs=len(history), checks=0, below=0, no_verdict=0, crashed=0)
    problems = []
    for n, h in enumerate(history, 1):
        stage, passed = h.get('stage'), h.get('passed')
        if stage == 'check':
            if passed is not None and type(passed) is not bool:
                problems.append(f'history.jsonl 第 {n} 行的 passed 不是布尔值或空')
            elif h.get('exit_code') != CHAIN_EXIT[passed]:
                problems.append(f'history.jsonl 第 {n} 行的 passed={passed!r} 与 exit_code={h.get("exit_code")!r} 对不上')
            elif passed is None:
                counts['no_verdict'] += 1
            else:
                counts['checks'] += 1
                counts['below'] += passed is False
        elif stage in CHAIN_CRASH_STAGES:
            if passed is not None:
                problems.append(f'history.jsonl 第 {n} 行（stage = {stage}）不应带判定')
            counts['crashed'] += 1
        else:
            problems.append(f'history.jsonl 第 {n} 行的 stage={stage!r} 不认识')
    return counts, problems


def check_chain_evidence(root, name, adapter_sha256):
    """R18：带 adapter 的评测之前做过链路保真检查并通过。读 chain-check/<name>/{check.json, reference.json, history.jsonl}：
    - check.json：passed 为真；min_rate（按数值）= 登记的下限、prompts_sha256 = 登记的提示文件摘要；被检查的 adapter 就是这份评测的
      adapter、基座是登记的 π_SFT；agree/positions 确实达到下限（由数重算，不信 passed 这个字段）；
    - reference.json：文件摘要 = check.json 的 reference_sha256，且关键量与 check.json 相同、per_prompt 的合计与总数相符；
    - 上面这些另用框架侧的纯函数 rl.autodl.chain_check.evidence_problems 再核对一遍（两份实现各查各的，任何一方有问题都拒绝）；
    - history.jsonl：每次起服务做检查追加一行（stage = check：达标 / 不达标 / 输入不自洽没有判定；stage = collect / reference：
      子进程失败没有走到判定）。**最后一行**必须是通过的那次检查，且与 check.json 是同一次（流水线里检查不通过或没有判定时，
      那次起服务不会评测；评测做完之后不会再起服务——所以合规的证据里通过的检查之后不会再有记录）。
      历次的分类计数全部写进验收报告（披露，不设上限）。
    返回 dict(positions, agree, rate, min_rate, runs, checks, below, no_verdict, crashed, warnings, adapter_effect)：
    warnings / adapter_effect 是 check.json 里只报告的诊断量（"服务端是否用上了 adapter"的对照），原样带进验收报告，不参与判定。
    只读需要的键，不要求"恰好这些键"。"""
    from rl.autodl import chain_check as CC
    base = Path(root) / CHAIN_DIR / name
    where = f'{CHAIN_DIR}/{name}'
    try:
        check = json.loads((base / 'check.json').read_text())
        ref_bytes = (base / 'reference.json').read_bytes()
        ref = json.loads(ref_bytes)
        history = [json.loads(x) for x in (base / 'history.jsonl').read_text().splitlines() if x.strip()]
    except (OSError, ValueError) as exc:
        raise ValueError(f'{where}：缺链路保真检查的证据（check.json / reference.json / history.jsonl），或不是合法 JSON：{exc}'
                         '（v6.2 R18：每个带 adapter 的评测之前都要做并通过）') from None
    if not isinstance(check, dict) or not isinstance(ref, dict) or not all(isinstance(h, dict) for h in history):
        raise ValueError(f'{where}：链路保真检查的证据不是对象')
    want_rate = T.chain_min_rate()
    if T.CHAIN_PROMPTS_SHA256 is None:
        raise ValueError('链路保真检查的提示文件摘要尚未登记（rl/v6/settings.CHAIN_PROMPTS_SHA256；预注册仍是草稿）')
    problems = []
    if check.get('passed') is not True:
        problems.append('check.json 的 passed 不为真')
    try:
        rate = Fraction(str(check.get('min_rate')))
    except (ValueError, ZeroDivisionError):
        rate = None
    if rate != want_rate:
        problems.append(f'下限 {check.get("min_rate")!r} 不是登记的 {float(want_rate)!r}')
    if check.get('prompts_sha256') != T.CHAIN_PROMPTS_SHA256:
        problems.append('提示文件摘要不是登记值')
    if adapter_sha256 is None or check.get('adapter_sha256') != adapter_sha256:
        problems.append('被检查的 adapter 不是这份评测的 adapter')
    if T.INIT_MODEL_SHA256 is None or check.get('base_sha256') != T.INIT_MODEL_SHA256:
        problems.append('被检查的基座不是登记的 π_SFT')
    pos, agree = check.get('positions'), check.get('agree')
    if type(pos) is not int or type(agree) is not int or pos <= 0 or not 0 <= agree <= pos:
        problems.append(f'positions/agree 不合法（{pos!r}/{agree!r}）')
    elif Fraction(agree, pos) < want_rate:
        problems.append(f'逐位置一致率 {agree}/{pos} 低于登记的下限 {float(want_rate)!r}')
    if check.get('reference_sha256') != hashlib.sha256(ref_bytes).hexdigest():
        problems.append('reference.json 的文件摘要与 check.json 的 reference_sha256 不同（两份文件不是同一次检查的）')
    for key in CHAIN_REFERENCE_KEYS:
        if ref.get(key) != check.get(key):
            problems.append(f'reference.json 的 {key} 与 check.json 不同')
    per = ref.get('per_prompt')
    if (not isinstance(per, list) or not per or not all(isinstance(p, dict) and type(p.get('positions')) is int and type(p.get('agree')) is int for p in per)
            or sum(p['positions'] for p in per) != pos or sum(p['agree'] for p in per) != agree):
        problems.append('reference.json 的 per_prompt 合计与 positions/agree 不符')
    effect = chain_effect_problems(check, ref)             # 第三轮 R3-1：分歧位置上的两条判据
    problems += effect
    try:                                               # 框架侧的等价核对（产出证据的那份代码自己的规则）
        import inspect
        wanted = dict(reference_sha256=hashlib.sha256(ref_bytes).hexdigest(), min_rate=str(want_rate), prompts_sha256=T.CHAIN_PROMPTS_SHA256,
                      adapter_sha256=adapter_sha256, base_sha256=T.INIT_MODEL_SHA256,
                      effect_min_rate=str(T.chain_effect_min_rate()), effect_min_positions=T.chain_effect_min_positions())
        accepted = inspect.signature(CC.evidence_problems).parameters      # 签名里有的参数才传（两条新判据的登记值是第三轮加的）
        problems += ['[chain_check] ' + x for x in CC.evidence_problems(check, ref, **{k: v for k, v in wanted.items() if k in accepted})]
    except Exception as exc:                           # 那个函数承诺不抛异常；真抛了也按"证据不合格"处理
        problems.append(f'[chain_check] evidence_problems 异常：{type(exc).__name__}: {exc}')
    counts, bad_rows = chain_history_counts(history)
    problems += bad_rows
    if not history:
        problems.append('history.jsonl 是空的')
    else:
        last = history[-1]
        if last.get('stage') != 'check' or last.get('passed') is not True:
            tail = next((n for n in range(len(history), 0, -1) if history[n - 1].get('stage') == 'check' and history[n - 1].get('passed') is True), 0)
            problems.append(f'history.jsonl 的最后一行不是通过的检查（stage={last.get("stage")!r}，passed={last.get("passed")!r}；'
                            f'最后一次通过的检查在第 {tail} 行，其后还有 {len(history) - tail} 行）：最后一次起服务的检查没有通过或没有判定')
        else:
            diff = [key for key in CHAIN_SAME_CHECK if last.get(key) != check.get(key)]
            if diff:
                problems.append(f'history.jsonl 最后一行的判定与 check.json 不是同一次检查（{diff} 不同）')
    if problems:
        raise ValueError(f'{where}：链路保真检查的证据不合格：' + '；'.join(problems) + '（v6.2 R18）')
    return dict(positions=pos, agree=agree, rate=agree / pos, min_rate=str(check.get('min_rate')), **counts,
                effect_positions=check['effect_positions'], effect_agree=check['effect_agree'],
                effect_rate=check['effect_agree'] / check['effect_positions'], effect_min_rate=str(check['effect_min_rate']),
                effect_min_positions=check['effect_min_positions'],
                warnings=list(check.get('warnings') or []), adapter_effect=check.get('adapter_effect'))


def chain_effect_problems(check, ref):
    """第三轮 R3-1：链路保真检查要能查出"adapter 没挂上"。分歧位置 = 带 adapter 与只有起点模型的两份参考首选 token 不同的位置。
    与总一致率并列的两条判据（三条都满足才算通过）：
      1. 分歧位置数 effect_positions ≥ 登记的 CHAIN_EFFECT_MIN_POSITIONS；
      2. 分歧位置上服务端输出与带 adapter 的参考一致的比例 effect_agree / effect_positions ≥ 登记的 CHAIN_EFFECT_MIN_RATE。
    核对：check.json 含五个 effect_* 键；两个下限（按数值）等于登记值；effect_positions / effect_agree 等于 reference.json 里对照量
    adapter_effect 的 positions / served_adapter（判定可由两份 JSON 重算，不信 check.json 自己写的数）；两条判据确实满足。
    返回问题列表。"""
    problems = []
    missing = [k for k in T.CHAIN_EFFECT_KEYS if k not in check]
    if missing:
        return [f'check.json 缺 {missing}（第三轮 R3-1：带 adapter 的检查必须做对照前向并给出分歧位置上的判据）']
    want_rate, want_positions = T.chain_effect_min_rate(), T.chain_effect_min_positions()
    ep, ea = check['effect_positions'], check['effect_agree']
    if type(ep) is not int or type(ea) is not int or not 0 <= ea <= ep:
        return [f'effect_positions/effect_agree 不合法（{ep!r}/{ea!r}）']
    try:
        got_rate = Fraction(str(check['effect_min_rate']))
    except (ValueError, ZeroDivisionError):
        got_rate = None
    if got_rate != want_rate:
        problems.append(f'分歧位置一致率的下限 {check["effect_min_rate"]!r} 不是登记的 {float(want_rate)!r}')
    if type(check['effect_min_positions']) is not int or check['effect_min_positions'] != want_positions:
        problems.append(f'分歧位置数的下限 {check["effect_min_positions"]!r} 不是登记的 {want_positions}')
    contrast = ref.get('adapter_effect')
    if (not isinstance(contrast, dict) or type(contrast.get('positions')) is not int or type(contrast.get('served_adapter')) is not int
            or contrast['positions'] != ep or contrast['served_adapter'] != ea):
        problems.append('effect_positions/effect_agree 与 reference.json 的对照量（adapter_effect.positions / served_adapter）不同，'
                        '或 reference.json 没有做对照前向')
    if ep < want_positions:
        problems.append(f'分歧位置只有 {ep} 个，少于登记的下限 {want_positions}（这份提示上看不出服务端是否用上了 adapter）')
    if ep == 0 or Fraction(ea, ep) < want_rate:
        problems.append(f'分歧位置上服务端输出与带 adapter 的参考一致的只有 {ea}/{ep}，低于登记的下限 {float(want_rate)!r}（服务端很可能没有用上 adapter）')
    rate = check['effect_rate']
    if ep and not (isinstance(rate, (int, float)) and not isinstance(rate, bool) and abs(rate - ea / ep) < 1e-12):
        problems.append(f'effect_rate={rate!r} 与 effect_agree/effect_positions 不符')
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# 评测台账（第三轮 R3-2）
# ---------------------------------------------------------------------------------------------------------------------
JOURNAL_EVENTS = ('eval_start', 'eval_done', 'eval_abort')
JOURNAL_MODES = {True: 'dist', False: 'legacy'}


def read_journal(path):
    """评测台账 → 行列表（每行一个 JSON 对象）。不是合法 JSON 行即 ValueError。只读需要的键，不认识的事件原样保留（不参与核对）。"""
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f'评测台账第 {number} 行不是 JSON') from None
        if not isinstance(row, dict):
            raise ValueError(f'评测台账第 {number} 行不是对象')
        rows.append(dict(row, _line=number))
    return rows


def _journal_entries(rows):
    """把台账行按 split 展开成条目：(组, 行)。组 = (该 split 评测清单文件的摘要, 基座摘要, adapter 摘要, 口径, 评测名)。
    eval_start 的 splits 是本遍要评的各 split；eval_done / eval_abort 每个 split 各一行。结构不对即 ValueError。"""
    out = []
    for row in rows:
        if row.get('event') not in JOURNAL_EVENTS:
            continue
        where = f'评测台账第 {row["_line"]} 行'
        splits, digests = row.get('splits'), row.get('eval_set_sha256')
        if (not isinstance(splits, list) or not splits or not all(isinstance(x, str) for x in splits) or not isinstance(digests, dict)
                or not isinstance(row.get('name'), str) or not isinstance(row.get('experiment'), str) or row.get('mode') not in JOURNAL_MODES.values()):
            raise ValueError(f'{where}：缺 name / experiment / mode / splits / eval_set_sha256，或类型不对')
        for split in splits:
            if not isinstance(digests.get(split), str):
                raise ValueError(f'{where}：eval_set_sha256 里没有 split {split!r} 的评测清单摘要')
            if row['event'] == 'eval_start':
                before, resumed = row.get('rows_before'), row.get('resumed')
                if (not isinstance(before, dict) or type(before.get(split)) is not int or before[split] < 0
                        or not isinstance(resumed, dict) or resumed.get(split) is not (before[split] > 0)):
                    raise ValueError(f'{where}：rows_before / resumed 缺 split {split!r}，或 resumed 与 rows_before > 0 不符')
                count = before[split]
            else:
                count = row.get('rows')
                if type(count) is not int or count < 0:
                    raise ValueError(f'{where}：{row["event"]} 行缺 rows（已落盘的行数）')
            key = (digests[split], row.get('base_sha256'), row.get('adapter_sha256'), row['mode'], row['name'])
            chain = row.get('signature_chain_sha256')        # eval_done：该 split 结果的签名链摘要（字符串，或 {split: 摘要}）
            chain = chain.get(split) if isinstance(chain, dict) else chain
            out.append(dict(key=key, split=split, event=row['event'], rows=count, experiment=row['experiment'], line=row['_line'],
                            time=row.get('time'), prereg_sha256=row.get('prereg_sha256'), chain=chain if isinstance(chain, str) else None))
    return out


def journal_problems(entries, expected_rows=None, expected_chain=None):
    """一份评测（同一组、同一 split）在台账里的全部条目（按台账里的先后）→ (问题列表, 未正常结束后的全新启动的行号列表)。
    规则（决策智能体 2026-12-17 19:27 裁决）：
      1. 这一组出现在不止一个实验目录 → 拒绝（同一模型换实验目录重评）；
      2. 已有 eval_done 之后又出现 rows_before = 0 的启动 → 拒绝（完整评过又重评）；
      3. 前一遍 eval_abort 的 rows > 0 而下一遍启动的 rows_before = 0，或 rows_before 小于此前记下的行数 → 拒绝（结果被清掉重来）；
      4. 前一遍没有正常结束（eval_abort 且 rows = 0，或根本没有收尾行）之后的全新启动（rows_before = 0）→ 不拒绝，单列出来供人查看；
      5. rows_before > 0 的启动是续跑，不算重复。
    另外（验收端按最保守的读法补的三条）：第一条记录必须是 rows_before = 0 的启动（否则此前的启动没有记进台账）；
    最后一条必须是 eval_done（这份评测确实评完，且评完之后没有再启动）；expected_rows 给出时最后那条 eval_done 的 rows 必须等于它
    （台账记下的行数就是包里这份评测的行数）；expected_chain 给出时（验收时总是给）每条 eval_done 都必须带签名链摘要
    signature_chain_sha256（缺或为空即拒绝），最后那条的摘要必须等于它——台账的完成记录与包里的内容是同一份。"""
    problems, fresh = [], []
    lines = lambda xs: '、'.join(f'第 {x["line"]} 行 {x["event"]}（{x["experiment"]}，rows={x["rows"]}）' for x in xs)
    experiments = sorted({x['experiment'] for x in entries})
    if len(experiments) > 1:
        problems.append(f'同一份评测出现在 {len(experiments)} 个实验目录里（{experiments}）：' + lines(entries))
    starts = [x for x in entries if x['event'] == 'eval_start']
    if not starts:
        return problems + ['台账里没有这份评测的 eval_start'], fresh
    if not any(x['event'] == 'eval_done' for x in entries):
        problems.append('台账里没有这份评测的 eval_done')
    previous = None
    for x in entries:
        if x['event'] == 'eval_start':
            if previous is None:
                if x['rows'] != 0:
                    problems.append(f'台账里这份评测的第一条记录（第 {x["line"]} 行）启动时目录里已有 {x["rows"]} 行结果：此前的启动没有记进台账')
            else:
                known = previous['rows']                  # 上一条记录时已知落盘的行数（启动行：rows_before；收尾行：rows）
                if x['rows'] < known or (previous['event'] == 'eval_done' and x['rows'] == 0):
                    what = '完整评过之后又重新评' if previous['event'] == 'eval_done' else '已落盘的结果被清掉重来'
                    problems.append(f'{what}：第 {previous["line"]} 行 {previous["event"]} 时已有 {known} 行，'
                                    f'第 {x["line"]} 行启动时只有 {x["rows"]} 行')
                elif x['rows'] == 0:                      # 规则 4：上一遍 eval_abort 且 rows = 0，或上一遍没有收尾行且启动时就是 0 行
                    fresh.append(x['line'])
                # 其余：rows_before ≥ 已知行数 > 0，是续跑（规则 5）
        else:
            if previous is None or previous['event'] != 'eval_start':
                problems.append(f'第 {x["line"]} 行 {x["event"]} 之前没有对应的 eval_start')
            elif x['rows'] < previous['rows']:
                problems.append(f'第 {x["line"]} 行 {x["event"]} 记下的行数 {x["rows"]} 少于这一遍启动时的 {previous["rows"]}')
        previous = x
    if entries[-1]['event'] != 'eval_done':
        problems.append(f'台账里这份评测的最后一条记录不是 eval_done（第 {entries[-1]["line"]} 行 {entries[-1]["event"]}）')
    elif expected_rows is not None and entries[-1]['rows'] != expected_rows:
        problems.append(f'台账最后一条 eval_done 记下 {entries[-1]["rows"]} 行，回传包里这份评测有 {expected_rows} 行')
    if expected_chain is not None:
        missing = [x['line'] for x in entries if x['event'] == 'eval_done' and not x['chain']]
        if missing:
            problems.append(f'eval_done 行缺签名链摘要 signature_chain_sha256（第 {missing} 行）')
        elif entries[-1]['event'] == 'eval_done' and entries[-1]['chain'] != expected_chain:
            problems.append(f'台账最后一条 eval_done 的签名链摘要与回传包里这份评测的不同（第 {entries[-1]["line"]} 行）：包里的结果不是台账记下的那一次评出来的')
    return problems, fresh


def check_eval_journal(target, evals, pinned=None, journal=None, eval_sets=None):
    """第三轮 R3-2：回传包里的每一份模型评测（evals = {标签: splits}；重判目录不是正式评测，不在其内）都必须能在台账里找到启动与完成记录，
    且不违反 journal_problems 的规则。台账是整份带回的，别的实验的行也在里面——"同一组出现在不止一个实验目录"正是靠它们发现。
    pinned 给出时，本包各份评测在台账里的记录必须都是在这份预注册（摘要 = pinned）下做的（与 run_config 的 K-2 同一口径）。
    journal / eval_sets：台账文件与评测清单目录，缺省是包里的 eval_journal.jsonl 与 trusted/eval_sets_v6（verify_pre_check 在实验目录上用时另给）。
    返回验收报告用的 dict(rows=台账总行数, relevant=本包相关的行数, experiments=本包各评测所在的实验目录,
    fresh_starts_after_abnormal_end={count, lines}, resumed_starts, aborts, relevant_rows=[…])。不符即 ValueError。"""
    target = Path(target)
    path = Path(journal) if journal is not None else target / T.EVAL_JOURNAL_NAME
    eval_sets = Path(eval_sets) if eval_sets is not None else target / 'trusted' / 'eval_sets_v6'
    if not path.is_file():
        raise ValueError(f'缺评测台账 {path.name}（v6.2 第三轮 R3-2：评测台账整份随包带回）' if journal is not None else
                         f'回传包缺 {T.EVAL_JOURNAL_NAME}（v6.2 第三轮 R3-2：评测台账整份随包带回）')
    rows = read_journal(path)
    entries = _journal_entries(rows)
    by_key = {}
    for x in entries:
        by_key.setdefault((x['key'], x['split']), []).append(x)
    problems, relevant, fresh_lines, experiments = [], [], [], set()
    for label, splits in sorted(evals.items()):
        mode = JOURNAL_MODES[label.endswith(T.DIST_SUFFIX)]
        for split in splits:
            where = f'{label}/{split}'
            manifest = read_manifest(target, label, split)
            ident = manifest.get('evaluation_identity') or {}
            set_path = eval_sets / f'{split}.json'
            key = (hashlib.sha256(set_path.read_bytes()).hexdigest(), ident.get('base_sha256'), ident.get('adapter_sha256'), mode, label)
            mine = by_key.get((key, split), [])
            if not mine:
                problems.append(f'{where}：台账里没有这份评测的任何记录（评测清单摘要、基座摘要、adapter 摘要、口径、评测名都相同的行）')
                continue
            n_rows = sum(1 for line in (target / label / split / 'samples.jsonl').read_text().splitlines() if line.strip())
            chain = json.loads((target / label / split / 'summary.json').read_text()).get('signature_chain_sha256')
            found, fresh = journal_problems(mine, expected_rows=n_rows, expected_chain=str(chain))
            problems += [f'{where}：{x}' for x in found]
            other = sorted({str(x['prereg_sha256']) for x in mine if pinned is not None and x['prereg_sha256'] != pinned})
            if other:
                problems.append(f'{where}：台账里这份评测的记录所带的预注册摘要是 {other}，不是本包固定的 {pinned}')
            fresh_lines += [(where, n) for n in fresh]
            relevant += mine
            experiments |= {x['experiment'] for x in mine}
    if len(experiments) > 1:
        problems.append(f'本包的评测在台账里分属 {len(experiments)} 个实验目录（{sorted(experiments)}）：一个回传包只能来自一个实验目录')
    if problems:
        raise ValueError('评测台账核对不通过（v6.2 第三轮 R3-2）：' + '；'.join(problems))
    relevant = sorted(relevant, key=lambda x: x['line'])
    return dict(rows=len(rows), relevant=len({x['line'] for x in relevant}), experiments=sorted(experiments),
                fresh_starts_after_abnormal_end=dict(count=len(fresh_lines), lines=[dict(eval=w, line=n) for w, n in fresh_lines]),
                resumed_starts=sum(1 for x in relevant if x['event'] == 'eval_start' and x['rows'] > 0),
                aborts=sum(1 for x in relevant if x['event'] == 'eval_abort'),
                relevant_rows=[dict(line=x['line'], time=x['time'], event=x['event'], name=x['key'][4], split=x['split'], mode=x['key'][3],
                                    rows=x['rows']) for x in relevant])


# ---------------------------------------------------------------------------------------------------------------------
# 训练中断的披露（launches.jsonl 与账本的会话）
# ---------------------------------------------------------------------------------------------------------------------
LAUNCHES = 'launches.jsonl'
STALE_SUBDIRS = ('rollouts', 'validation', 'metrics')      # 从头重训时被改名为 <名字>.stale-<UTC>/ 的目录里，*.jsonl 随包带回


def ledger_sessions(rows):
    """账本按会话切分（会话边界 = kind 为 abort / resume 的控制行，由下一段会话第一次写入时写下）。每段：
    first_step = 第一条训练记录的步（None = 这一段没有训练记录）；last_sealed_step = 最后封印的训练步（None = 一步也没封印）；
    sealed_steps = 封印的训练步数；records = 记录条数；closed_by = 这一段怎样结束（abort = 尾部留有未封印的记录；
    resume = 尾部已封印；final_seal = 训练正常结束；None = 账本到此为止且没有最终封印）。纯函数：rows 是 read_ledger 返回的行。"""
    new = lambda: dict(first_step=None, last_sealed_step=None, sealed_steps=0, records=0, closed_by=None)
    sessions = [new()]
    for row in rows:
        kind, cur = row.get('kind'), sessions[-1]
        if kind in ('abort', 'resume'):
            cur['closed_by'] = kind
            sessions.append(new())
        elif kind == 'seal':
            if not row['validation']:
                cur['last_sealed_step'] = row['step']; cur['sealed_steps'] += 1
        elif kind == 'final_seal':
            cur['closed_by'] = 'final_seal'
        elif kind is None:
            cur['records'] += 1
            if cur['first_step'] is None and not row['validation']:
                cur['first_step'] = row['step']
    return sessions


def launch_problems(events, sessions, total_steps, save_freq, complete=True, keep=None):
    """训练中断规则（预注册 training.interruption_v6_2）的机械核对。events = launches.jsonl 的各行；sessions = ledger_sessions 的结果；
    keep 给出时（正式训练：settings.KEEP_CHECKPOINTS = 2）每条 launch 行记录的 keep 必须等于它。
    返回问题列表（空 = 相符）。规则与读法：
    1. 每次启动都有记录：第一次启动是 fresh；账本里的会话段数 ≤ 启动次数；账本里"从头开始的段"（第一条训练记录是第 1 步）不多于
       launches 里 state = restart 的启动，"续跑的段"不多于 state = resume 的启动；最后一次启动与账本最后一段对得上
       （fresh / restart ↔ 从第 1 步开始；resume ↔ 从 resume_from + 1 步开始）。启动后没来得及写账本就中断的那次不产生会话段。
    2. 已经有保存好的检查点时不得从头重训：一轮尝试（从某次从头开始到下一次从头开始之前）里封印过第 save_freq + 1 步或更后的步，
       说明第 save_freq 步的检查点确已存好（verl 先存检查点再做下一步），此后只能续跑。恰好封印到第一个保存步（例如先导的第 50 步）
       而保存本身没有完成的情形分不清，按允许从头重训处理——先导只在最后一步保存，所以先导期间的任何中断都是从头重训。
       正式训练保留最近两个检查点（keep = 2）：写第 100、150 步检查点的窗口内中断时，前一个检查点还在，所以这条不放宽
       （只保留一个检查点时，这个窗口内的中断只能从头重训——正是不允许 keep = 1 的原因）。
    3. 续跑必须从"确已存好的最近一个检查点"或其后的保存步开始：resume_from 是 save_freq 的正整数倍、小于总步数、不超过这轮尝试
       封印到的步，且不早于确已存好的最近一个检查点。
    4. 训练完成（complete）时：账本最后一段封印到登记的总步数；launches 的最后一个事件是 final_seal 且步数 = 总步数
       （只看 event 与 step；补记的 final_seal 行另带 repaired / note，不拒绝）。
    5. 每条 launch 行记录的 total_steps = 登记的总步数；keep 给出时每条 launch 行的 keep 等于它。
    6. launches 里各次启动"完成到第几步"（下一次启动时记下的 ledger.last_train_step）与账本各会话段最后封印的训练步是同一个量：
       账本各段的序列必须是 launches 序列的子序列（启动后没写账本就中断的那次会重复前一个值）。"""
    problems = []
    launches = [e for e in events if e.get('event') == 'launch']
    if not launches:
        return ['launches.jsonl 里没有启动记录（event = launch）']
    states = [e.get('state') for e in launches]
    unknown = sorted({str(x) for x in states if x not in ('fresh', 'restart', 'resume')})
    if unknown:
        problems.append(f'launch 行的 state 不认识：{unknown}')
    if states[0] != 'fresh':
        problems.append(f'第一次启动的 state 是 {states[0]!r} 而不是 fresh：此前的启动没有记录')
    if len(sessions) > len(launches):
        problems.append(f'账本里有 {len(sessions)} 段会话，launches.jsonl 只记了 {len(launches)} 次启动')
    scratch = [k for k, x in enumerate(sessions) if k > 0 and x['first_step'] == 1]
    resumed = [k for k, x in enumerate(sessions) if k > 0 and x['first_step'] is not None and x['first_step'] > 1]
    if len(scratch) > states.count('restart'):
        problems.append(f'账本里有 {len(scratch)} 段是中断后从第 1 步重新开始的，launches.jsonl 只记了 {states.count("restart")} 次从头重训')
    if len(resumed) > states.count('resume'):
        problems.append(f'账本里有 {len(resumed)} 段是续跑，launches.jsonl 只记了 {states.count("resume")} 次续跑')
    if sessions[0]['first_step'] not in (None, 1):
        problems.append(f'账本第一段从第 {sessions[0]["first_step"]} 步开始，不是第 1 步')
    reached = 0                                        # 当前这轮尝试封印到的最大训练步
    for k, x in enumerate(sessions):
        first = x['first_step']
        if k > 0 and first == 1:
            if reached > save_freq:
                problems.append(f'账本第 {k + 1} 段从头重训，而此前已封印到第 {reached} 步、第 {(reached - 1) // save_freq * save_freq} 步的检查点已经存好：'
                                '应从检查点续跑（训练中断规则）')
            reached = 0
        elif k > 0 and first is not None:
            r = first - 1
            saved = (reached - 1) // save_freq * save_freq if reached > 0 else 0       # 确已存好的最近一个检查点
            if r <= 0 or r % save_freq or r >= total_steps or r > reached or r < saved:
                problems.append(f'账本第 {k + 1} 段从第 {first} 步续跑（检查点第 {r} 步）：续跑起点必须是已保存的最近一个检查点'
                                f'（每 {save_freq} 步保存；此前封印到第 {reached} 步）')
        if x['last_sealed_step'] is not None:
            reached = max(reached, x['last_sealed_step'])
    last_launch, last = launches[-1], sessions[-1]
    if complete:
        if last['closed_by'] != 'final_seal' or last['last_sealed_step'] != total_steps:
            problems.append(f'账本最后一段封印到第 {last["last_sealed_step"]} 步（结束方式 {last["closed_by"]}），不是登记的总步数 {total_steps}')
        final = events[-1] if events else {}
        if final.get('event') != 'final_seal' or final.get('step') != total_steps:
            problems.append(f'launches.jsonl 的最后一个事件不是 final_seal（step = {total_steps}）：{final.get("event")!r}, step={final.get("step")!r}')
        if last_launch.get('state') in ('fresh', 'restart') and last['first_step'] != 1:
            problems.append(f'最后一次启动是 {last_launch.get("state")}（从头训练），账本最后一段却从第 {last["first_step"]} 步开始')
        if last_launch.get('state') == 'resume' and (type(last_launch.get('resume_from')) is not int
                                                     or last['first_step'] != last_launch['resume_from'] + 1):
            problems.append(f'最后一次启动从第 {last_launch.get("resume_from")!r} 步的检查点续跑，账本最后一段却从第 {last["first_step"]} 步开始')
    for e in launches:
        if e.get('total_steps') != total_steps:
            problems.append(f'launch 行记录的 total_steps={e.get("total_steps")!r} 不是登记的总步数 {total_steps}')
            break
    if keep is not None:
        wrong = sorted({repr(e.get('keep')) for e in launches if type(e.get('keep')) is not int or e.get('keep') != keep})
        if wrong:
            problems.append(f'launch 行记录的 keep（保留的检查点数）是 {wrong}，正式训练要求 {keep}：保留最近两个检查点，'
                            '第一次保存之后的任何中断才都能续跑')
    # 6：各次启动之前账本的概况（ledger.last_train_step）依次是"上一段完成到第几步"；最后一段取 final_seal 的步数
    recorded = [(e.get('ledger') or {}).get('last_train_step') if isinstance(e.get('ledger'), dict) else None for e in launches[1:]]
    if complete and events and events[-1].get('event') == 'final_seal':
        recorded.append(events[-1].get('step'))
        ledger_steps = [x['last_sealed_step'] for x in sessions]
    else:
        ledger_steps = [x['last_sealed_step'] for x in sessions[:-1]]       # 没训完：最后一段还没有"下一次启动"来记它
    position = 0
    for step in ledger_steps:
        while position < len(recorded) and recorded[position] != step:
            position += 1
        if position == len(recorded):
            problems.append(f'账本各会话段最后封印的训练步 {ledger_steps} 与 launches.jsonl 各次启动时记下的 {recorded} 对不上')
            break
        position += 1
    return problems


def run_launches(target, run, rows, complete, total_steps):
    """一个运行的启动与中断情况（验收报告用）：读 <run>/launches.jsonl，与账本的会话段互相核对（launch_problems），不符即 ValueError。
    返回 dict(launches=rl.autodl.run_state.launch_summary 的汇总——启动次数 starts、从头重训次数 restart_from_scratch、续跑次数、
    每段的结束方式 / 完成到第几步 / 原因；ledger_sessions=账本各会话段的概况；stale=随包带回的被中断会话留档目录)。"""
    from rl.autodl import run_state
    path = Path(target) / run / LAUNCHES
    try:
        events = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    except (OSError, ValueError) as exc:
        raise ValueError(f'{run}/{LAUNCHES} 缺失或不是合法的 JSON 行：{exc}（训练的每一次启动都要有记录）') from None
    if not all(isinstance(e, dict) for e in events):
        raise ValueError(f'{run}/{LAUNCHES}：每行必须是对象')
    sessions = ledger_sessions(rows)
    problems = launch_problems(events, sessions, total_steps, T.SAVE_FREQ, complete, keep=T.KEEP_CHECKPOINTS)
    if problems:
        raise ValueError(f'{run}：启动记录与账本不符，或违反训练中断规则：' + '；'.join(problems))
    stale = sorted({q.name for q in (Path(target) / run).iterdir() if q.is_dir() and '.stale-' in q.name})
    return dict(launches=json.loads(json.dumps(run_state.launch_summary(Path(target) / run))), ledger_sessions=sessions, stale=stale)


def local_sources():
    """Mac（验收端）本地的判分源码与 rl/v6 源码哈希（与 run_config / 评测清单记录的同一口径）。
    评测清单的源码哈希（E.sources()）自 v6.2 第二轮起另含服务链的五个 rl/autodl 文件。"""
    from rl.v6 import tasks
    from rl.v6.gen_data import rl_v6_sources
    from rl.v6 import eval as E
    return dict(scorer=tasks.scorer_sources(), rl_v6=rl_v6_sources(), eval=E.sources())


def formal_key_check(fingerprints, formal):
    """第三轮 R3-4：正式结论只认"按正式包验收"通过的包。formal 为真时，包里全部评测所用密钥的指纹必须恰是登记的正式指纹
    （未登记即拒绝）；为假时只披露。返回验收报告的 key 一项。"""
    registered = T.FORMAL_KEY_FINGERPRINT
    is_formal = None if registered is None else fingerprints == [registered]
    if formal:
        if registered is None:
            raise ValueError('按正式包验收：正式密钥的指纹尚未登记（rl/v6/settings.FORMAL_KEY_FINGERPRINT）')
        if not is_formal:
            raise ValueError(f'按正式包验收：本包评测所用密钥的指纹 {fingerprints} 不是登记的正式指纹 {registered}——这不是正式密钥的部署里评出来的包')
    return dict(fingerprints=fingerprints, formal=is_formal, verified_as_formal=bool(formal))


NOT_FORMAL_NOTICE = '【注意】本包不是按正式包验收的（没有带 --formal）：正式结论只认带 --formal 通过的验收；彩排包不带这个参数。'


def verify(target, allow_incomplete=False, require_final=True, formal=False):
    """V74：pin 必须等于验收端本地（定稿）预注册摘要；各运行的源码哈希与本地相同；full/seeds 也重算 pilot 判据。
    v6.2 第二轮：没有 underpowered 的人工放行（G1 的 underpowered 在训练前判定、不训练、不可放行）。"""
    from rl.autodl.reward.ledger_auth import read_ledger
    from rl.v6 import ledger as L, audit, gate, prereg, outputs
    target = Path(target)
    meta = json.loads((target / 'collect_manifest.json').read_text())
    for name, digest in meta['files'].items():
        if hashlib.sha256((target / name).read_bytes()).hexdigest() != digest:
            raise ValueError('文件摘要不符: ' + name)
    for name in sorted(PILOT_TOP):
        if name not in meta['files']:
            raise ValueError(f'回传包缺 {name}（V74：每种模式都必须带）')
    pin = prereg.verify_pin(json.loads((target / 'prereg_pin.json').read_text()))          # V83：pin 签名（含 pilot_run）
    runs, evals, top = required(meta['mode'], str(meta['seed']), pilot_run=pin.get('pilot_run'))
    missing = sorted(n for n in top if n not in meta['files'])
    if missing:
        raise ValueError(f'回传包缺必需文件 {missing}')
    report = dict(evals={}, runs={})
    pinned = pin['prereg_sha256']
    local = json.loads(Path(prereg.PATH).read_text())
    local_digest = prereg.verify()
    if require_final:
        prereg.require_final(local, 'collect.verify')
    if pinned != local_digest:
        raise ValueError(f'prereg_pin.json 的摘要 {pinned} 与验收端本地预注册摘要 {local_digest} 不同（V74：pin 被改写或 AutoDL 上的预注册与定稿不同）')
    src = local_sources()
    configs = {run: json.loads((target / run / 'run_config.json').read_text()) for run in runs}
    bad = {run: c.get('prereg_sha256') for run, c in configs.items() if c.get('prereg_sha256') != pinned}
    if bad:
        raise ValueError(f'run_config 的 prereg_sha256 与 pilot 固定值 {pinned} 不同：{bad}（K-2）')
    lengths = {c.get('max_prompt_length') for c in configs.values()}
    if len(lengths) != 1 or not lengths <= {4096, 5120}:
        raise ValueError(f'各运行的 max_prompt_length 不一致或不是 4096/5120：{lengths}（V67）')
    report['prereg_sha256'] = pinned; report['max_prompt_length'] = lengths.pop()
    for run, c in configs.items():                       # V74：各运行的源码哈希 = 验收端本地
        if c.get('scorer_sources') != src['scorer'] or c.get('rl_v6_sources') != src['rl_v6']:
            raise ValueError(f'{run}：run_config 记录的判分/rl.v6 源码哈希与验收端本地不同（V74）')
    report['seed_patch'] = {run: check_seed_patch(target, run, c) for run, c in configs.items()}     # v6.3 H22
    for run, c in configs.items():                       # v6.2 R2/R19：基座 = 登记的 π_SFT；R23：训练超参与步数 = 登记值
        if T.INIT_MODEL_SHA256 is None or c.get('base_sha256') != T.INIT_MODEL_SHA256:
            raise ValueError(f'{run}：run_config 的 base_sha256 {c.get("base_sha256")} 不是预注册登记的 π_SFT {T.INIT_MODEL_SHA256}（v6.2 R2/R19）')
        total = T.PILOT_STEPS if run == pin.get('pilot_run') else T.MAIN_STEPS
        problems = T.check_run_overrides(c.get('overrides'), total)
        if problems:
            raise ValueError(f'{run}：训练覆盖项与预注册登记的不同：{problems}（v6.2 R23）')
        problems = T.check_run_sampling(c)               # M8：训练 rollout 与验证的采样参数 = 登记值
        if problems:
            raise ValueError(f'{run}：训练侧采样参数与预注册登记的不同：{problems}（v6.2 M8）')
    rejudged = {child: outputs.PILOT_SPLITS for label in outputs.PILOT_DIST for child in outputs.rejudge_levels(target, label)[1:]}
    listed = dict(evals, **rejudged)
    if T.EVAL_JOURNAL_NAME not in meta['files']:
        raise ValueError(f'回传包缺 {T.EVAL_JOURNAL_NAME}（v6.2 第三轮 R3-2：评测台账整份随包带回）')
    for label, splits in listed.items():                 # v6.2 M1：回传包里的每一份评测都是模型评测，基座 = 登记的 π_SFT
        for split in splits:                             # （第三轮 R3-3：raw-* 评的是原始基座，基座 = 登记的原始 Qwen3-4B 摘要）
            if label == T.AUDIT_EVAL_LABEL:              # v6.3：审计策略不是模型评测，按冻结的审计结果核对
                check_audit_eval(target, label, split)
                continue
            ident = model_identity(read_manifest(target, label, split), f'{label}/{split}')
            if label in T.RAW_LABELS:
                check_raw_identity(ident, f'{label}/{split}')
            else:
                check_base(ident, f'{label}/{split}')
    for label, splits in listed.items():
        for split in splits:
            got = read_manifest(target, label, split).get('sources')
            if got != src['eval']:
                raise ValueError(f'{label}/{split}：评测清单记录的源码哈希与验收端本地不同（V74）')
    for label, splits in listed.items():
        for split in splits:
            report['evals'][f'{label}/{split}'] = verify_eval(target / label / split, target / 'trusted' / 'eval_sets_v6' / f'{split}.json')
    for run in runs:
        rows, complete = read_ledger(target / run / 'rewards.jsonl', allow_incomplete=allow_incomplete)
        if L.validate_mixed(rows) != 'v2':
            raise ValueError(f'{run}：账本不是 v2')
        if f'{run}/{LAUNCHES}' not in meta['files']:
            raise ValueError(f'回传包缺 {run}/{LAUNCHES}（训练的每一次启动都要有记录并随包带回）')
        total = T.PILOT_STEPS if run == pin.get('pilot_run') else T.MAIN_STEPS
        report['runs'][run] = dict(records=sum('kind' not in r for r in rows), complete=complete,
                                   **run_launches(target, run, rows, complete, total))
    for condition in ('C-mf-topk', 'C-mf-rand'):
        path = target / (f'budget-{condition}.json' if meta['mode'] != 'seeds' else f'budget-{condition}-{meta["seed"]}.json')
        if path.exists():
            got = audit.budget(target / f'C-hi-{meta["seed"]}' / 'rewards.jsonl', target / f'{condition}-{meta["seed"]}' / 'rewards.jsonl')
            if json.loads(path.read_text()) != json.loads(json.dumps(got, sort_keys=True)):
                raise ValueError(f'预算审计与重算不符：{condition}')
    got = outputs.pilot_gate(target)                      # v6.2：合规性 + pre 条件 + G1（各重判级别）+ 并列报告的原判据
    saved = json.loads((target / 'pilot_gate.json').read_text())
    if not gate.gate_file_matches(saved, got):
        raise ValueError('先导判据与由 pre-hi/pilot-post 原始记录重算的结果不符（V74：伪造或篡改的 pilot_gate.json）')
    if saved.get('prereg_sha256') != pinned:
        raise ValueError('pilot_gate.json 记录的预注册摘要与固定值不符')
    if json.loads((target / PILOT_PRE_CHECK).read_text()).get('prereg_sha256') != pinned:
        raise ValueError(f'{PILOT_PRE_CHECK} 记录的预注册摘要与固定值不符')
    report['pilot_gate'] = got['status']
    report['pilot_pre_check'] = dict(status=got['pre_check']['status'], format_valid_rate=got['pre_check']['format_valid_rate'])
    report['pilot_adapter_sha256'] = pilot_binding(target, pin['pilot_run'])          # V83
    adapters = {'pilot-post': report['pilot_adapter_sha256']}
    if meta['mode'] in ('full', 'seeds'):
        if got['status'] == 'failed':
            raise ValueError('pilot 判据重算为 failed，full/seeds 结果不得用于结论（预注册 pilot_gate.failed）')
        if got['status'] == 'underpowered':
            raise ValueError('pilot 判据重算为 underpowered：pre 侧条件不达标，先导不应训练，full/seeds 结果不得用于结论'
                             '（v6.2 pilot_gate.g1.underpowered：不可放行）')
        if got['status'] == 'invalid':
            raise ValueError('pilot 判据重算为 invalid（infra 回答的上下界插补下判定不一致）：full/seeds 结果不得用于结论（v6.2 pilot_gate.g1.invalid）')
        bindings = main_bindings(target, meta['mode'], meta['seed'], tuple(c for c in CONDITIONS if f'{c}-{meta["seed"]}' in runs))
        report['eval_bindings'] = len(bindings)
        for path, digest in bindings.items():
            label = path.split('/', 1)[0]
            adapters[label[:-len(T.DIST_SUFFIX)] if label.endswith(T.DIST_SUFFIX) else label] = digest
    report['chain_checks'] = {name: check_chain_evidence(target, name, adapters.get(name)) for name in chain_names(evals)}    # R18
    report['eval_journal'] = check_eval_journal(target, {k: v for k, v in evals.items() if k != T.AUDIT_EVAL_LABEL}, pinned)
    # 第三轮 R3-2（重判目录不是正式评测，不查台账）；v6.3：审计策略是确定性的、不发请求，重评得到同样的回答，不查台账
    fingerprints = sorted({str(read_manifest(target, label, split).get('key_fingerprint')) for label, splits in listed.items() for split in splits})
    report['key'] = formal_key_check(fingerprints, formal)                               # 第三轮 R3-4：formal 为真时要求正式指纹；否则只披露
    seed = str(meta['seed'])
    if (target / f'rq1_primary-{seed}.json').exists():
        primary, split, mf, secondary = outputs.rq1_results(target, seed)
        norm = lambda x: json.loads(json.dumps(x, sort_keys=True))
        if json.loads((target / f'rq1_primary-{seed}.json').read_text()) != norm(dict(primary, prereg_sha256=pinned)):
            raise ValueError('RQ1 主检验与重算不符（或预注册摘要不同）')
        if json.loads((target / f'loss_split-{seed}.json').read_text()) != norm(split):
            raise ValueError('成功率差拆分与重算不符')
        if json.loads((target / f'mf_topk_vs_rand-{seed}.json').read_text()) != norm(dict(mf, prereg_sha256=pinned)):
            raise ValueError('topk 对 rand 检验与重算不符')
        if json.loads((target / f'secondary-{seed}.json').read_text()) != norm(dict(secondary, prereg_sha256=pinned)):
            raise ValueError('次要结果（R20 臂间差、N3 非劣）与重算不符')
        if json.loads((target / f'n1-{seed}.json').read_text()) != norm(dict(outputs.n1_results(target, seed), prereg_sha256=pinned)):
            raise ValueError('N1（中间检查点的 D(t)）与重算不符')
        raw = norm(dict(outputs.raw_base_report(target), prereg_sha256=pinned))          # 第三轮 R3-3：原始基座的背景报告
        if json.loads((target / f'raw_base-{seed}.json').read_text()) != raw:
            raise ValueError('原始基座的背景报告（raw_base）与重算不符（或预注册摘要不同）')
        report['raw_base'] = {v: r['main_success_rate'] for v, r in raw['variants'].items()}
        saved = json.loads((target / f'rq1_primary-{seed}.json').read_text())
        report['rq1_primary'] = dict(saved['final_verdict'])
        report['rq1_primary_before_reading_rule'] = {f: r['verdict'] for f, r in saved['primary']['families'].items()}
    report.update(verify_v63(target, meta['mode'], seed, pinned, tuple(c for c in CONDITIONS if f'{c}-{seed}' in runs)))
    report['kl_entropy'] = verify_kl(target, seed)
    return report


def verify_kl(target, seed):
    """v6.3 只报告的 KL / 熵：kl_entropy-<seed>.json 在包里时，由包里的打分文件重算各曲线并比对（打分本身是服务器上的对数概率，验收端
    只能核对汇总与文件一致）。不在包里返回 None。"""
    from rl.v6 import kl_entropy as K
    target = Path(target)
    path = target / f'kl_entropy-{seed}.json'
    if not path.is_file():
        return None
    saved = json.loads(path.read_text())
    if saved.get('error'):
        return dict(error=saved['error'])
    for c, curve in saved['curves'].items():
        for step, got in curve.items():
            ck, sf = (target / 'kl-scores' / f'{c}-{seed}-s{step}-{x}.jsonl' for x in ('ckpt', 'sft'))
            again = json.loads(json.dumps(K.summarize(K.read_lines(ck), K.read_lines(sf))))
            if again != got:
                raise ValueError(f'KL / 熵的汇总（{c} 第 {step} 步）与包里的打分文件不符')
    return {c: {s: {f: v.get('kl_per_token') for f, v in x.items() if isinstance(v, dict)} for s, x in curve.items()} for c, curve in saved['curves'].items()}


def verify_v63(target, mode, seed, pinned, conditions):
    """v6.3（amendments_v6_3）的每种子输出：full 模式核对 v63-<seed>.json 与 v63_n1-<seed>.json，seeds 模式（只有 C-hi、C-lo）核对
    v63-<seed>.json；都由回传包里已签名的评测行重算。返回写进验收报告的摘要。"""
    from rl.v6 import outputs
    norm = lambda x: json.loads(json.dumps(x, sort_keys=True))
    target = Path(target)
    if mode == 'full':
        conds = outputs.CONDITIONS
    elif mode == 'seeds' and tuple(conditions) == outputs.V63_CONDITIONS_SEEDS:
        conds = outputs.V63_CONDITIONS_SEEDS
    else:
        return {}
    got = norm(dict(outputs.v63_results(target, seed, conds), prereg_sha256=pinned))
    if json.loads((target / f'v63-{seed}.json').read_text()) != got:
        raise ValueError('v6.3 报告（U2 格式漂移、U3 审计预测、U4 机制报告）与重算不符（或预注册摘要不同）')
    out = dict(v63=dict(format_flags=got['format_drift']['flags']))
    if mode == 'full':
        if json.loads((target / f'v63_n1-{seed}.json').read_text()) != norm(dict(outputs.v63_n1_results(target, seed), prereg_sha256=pinned)):
            raise ValueError('v6.3 中间检查点的格式统计（v63_n1）与重算不符')
    return out


def verify_pre_check(directory, require_final=True, journal=None, eval_sets=None, formal=False):
    """pre 侧条件不达标（先导未训练）时没有可供正式回传的先导运行；这个入口在实验目录或诊断副本上只核对 pre 一侧：
    pin 签名与本地预注册摘要、pre 两份评测的验收、pre 条件重算 = 落盘的 pilot_pre_check.json、pilot_gate.json = 重算。
    第三轮：pre 两份评测也按正式验收的同一套规则查评测台账。台账取 journal，缺省是目录里的 eval_journal.jsonl（诊断副本带着它），
    没有则取 settings.eval_journal_path()（在服务器的实验目录上运行时）；评测清单取 eval_sets，缺省是目录里的 trusted/eval_sets_v6，
    没有则取本机 trusted 根下的 rl/eval_sets_v6。formal 的含义同 verify。"""
    from rl.v6 import gate, prereg, outputs
    directory = Path(directory)
    pin = prereg.verify_pin(json.loads((directory / prereg.PIN_NAME).read_text()))
    local = json.loads(Path(prereg.PATH).read_text())
    digest = prereg.verify()
    if require_final:
        prereg.require_final(local, 'collect.verify_pre_check')
    if pin['prereg_sha256'] != digest:
        raise ValueError(f'prereg_pin.json 的摘要 {pin["prereg_sha256"]} 与验收端本地预注册摘要 {digest} 不同（V74）')
    src = local_sources()
    for label in ('pre-hi', T.dist_label('pre-hi')):
        if read_manifest(directory, label, PILOT_SPLIT).get('sources') != src['eval']:
            raise ValueError(f'{label}/{PILOT_SPLIT}：评测清单记录的源码哈希与验收端本地不同（V74）')
    pre = pilot_pre_check(directory)
    saved = check_pre_check_file(directory, pre)
    if saved.get('prereg_sha256') != digest:
        raise ValueError(f'{PILOT_PRE_CHECK} 记录的预注册摘要与固定值不符')
    report = dict(prereg_sha256=digest, pilot_pre_check=dict(status=pre['status'], format_valid_rate=pre['format_valid_rate'],
                                                             n_tasks=pre['n_tasks'], n_answers=pre['n_answers']))
    pre_evals = {label: (PILOT_SPLIT,) for label in ('pre-hi', T.dist_label('pre-hi'))}
    if journal is None:
        journal = directory / T.EVAL_JOURNAL_NAME if (directory / T.EVAL_JOURNAL_NAME).is_file() else T.eval_journal_path()
    if eval_sets is None:
        eval_sets = directory / 'trusted' / 'eval_sets_v6' if (directory / 'trusted' / 'eval_sets_v6').is_dir() else ROOT / 'rl' / 'eval_sets_v6'
    report['eval_journal'] = check_eval_journal(directory, pre_evals, digest, journal=journal, eval_sets=eval_sets)
    report['key'] = formal_key_check(sorted({str(read_manifest(directory, label, PILOT_SPLIT).get('key_fingerprint')) for label in pre_evals}), formal)
    if (directory / 'pilot_gate.json').is_file():
        got = outputs.pilot_gate(directory)
        gate_saved = json.loads((directory / 'pilot_gate.json').read_text())
        if not gate.gate_file_matches(gate_saved, got) or gate_saved.get('prereg_sha256') != digest:
            raise ValueError('pilot_gate.json 与重算结果不符（或预注册摘要不同）')
        report['pilot_gate'] = got['status']
    return report


def analysis(bundles, formal=False, allow_incomplete=False):
    """v6.3 运行层面分析的权威结果（rq1.run_level_v6_3 等）。bundles = {种子: 回传包目录}：主种子 42 的 full 包与各追加种子的 seeds 包。
    逐包按 verify 验收（同一 formal 口径）；各包的预注册摘要须相同；R16 的 final_verdict 取 42 号包里已验收的 rq1_primary-42.json；
    π_SFT 的 hi 提示 test 评测取自 42 号包；再由各包里已签名的 test dist 评测行重算。返回值由调用方写成 analysis_v6_3.json。"""
    from rl.v6 import outputs, stats63
    bundles = {str(s): Path(d) for s, d in bundles.items()}
    need = sorted({str(s) for s in stats63.RQ1_RUN_SEEDS + stats63.RQ2_RUN_SEEDS}, key=int)
    if sorted(bundles, key=int) != need:
        raise ValueError(f'运行层面的分析需要种子 {need} 各一个回传包，实得 {sorted(bundles, key=int)}')
    digests = set()
    for s, d in sorted(bundles.items(), key=lambda kv: int(kv[0])):
        meta = json.loads((d / 'collect_manifest.json').read_text())
        want = 'full' if s == stats63.PRIMARY_SEED else 'seeds'
        if meta.get('mode') != want or str(meta.get('seed')) != s:
            raise ValueError(f'种子 {s} 的回传包应是 {want} 模式、种子 {s}，实为 {meta.get("mode")}、{meta.get("seed")}')
        verify(d, allow_incomplete=allow_incomplete, formal=formal)
        digests.add(json.loads((d / 'prereg_pin.json').read_text())['prereg_sha256'])
    if len(digests) != 1:
        raise ValueError(f'各回传包的预注册摘要不同：{sorted(digests)}')
    main = bundles[stats63.PRIMARY_SEED]
    final = json.loads((main / f'rq1_primary-{stats63.PRIMARY_SEED}.json').read_text())['final_verdict']
    result = outputs.run_level_results(bundles, final, outputs.read_eval(main, T.dist_label('pre-hi'), 'test'), outputs.rq3_inputs_from(main))
    result.update(prereg_sha256=digests.pop(), formal=bool(formal),
                  bundles={s: dict(dir=str(d), mode=json.loads((d / 'collect_manifest.json').read_text())['mode']) for s, d in bundles.items()})
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--verify', type=Path, help='验收一份回传包（collect 的输出目录）')
    g.add_argument('--verify-pre-check', type=Path,
                   help='只核对 pre 一侧（pre 两份评测、pilot_pre_check.json、pilot_gate.json）；用于 pre 条件不达标、先导未训练时的实验目录或诊断副本')
    g.add_argument('--analysis', nargs='+', metavar='SEED=DIR',
                   help='v6.3：运行层面的确证分析（42 号 full 包与各追加种子的 seeds 包，逐包验收后重算）；结果写到 --out')
    p.add_argument('--out', type=Path, help='只用于 --analysis：analysis_v6_3.json 的写出位置')
    p.add_argument('--allow-incomplete', action='store_true')
    p.add_argument('--formal', action='store_true',
                   help='按正式包验收：要求包里评测所用密钥的指纹等于登记的正式指纹。正式结论只认带这个参数通过的验收；彩排包不带')
    p.add_argument('--journal', type=Path, help='只用于 --verify-pre-check：评测台账的位置（缺省：目录里的 eval_journal.jsonl，否则 R2_EVAL_JOURNAL）')
    a = p.parse_args()
    if not a.formal:
        print(NOT_FORMAL_NOTICE, flush=True)              # 最前面醒目写出
    if a.analysis:
        result = analysis(dict(x.split('=', 1) for x in a.analysis), formal=a.formal, allow_incomplete=a.allow_incomplete)
        if a.out:
            a.out.write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True))
    else:
        result = (verify(a.verify, a.allow_incomplete, formal=a.formal) if a.verify
                  else verify_pre_check(a.verify_pre_check, journal=a.journal, formal=a.formal))
    print(json.dumps(result, ensure_ascii=False, indent=1))
