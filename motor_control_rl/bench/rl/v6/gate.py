"""先导学习信号判据 v6（S6；人类裁决 H13 H-b，V7/F12③）；v6.2（R17，人类 2026-12-17 签字）起先导的通过与否由 G1 决定，
原判据（本文件 paired）原样保留、并列报告，不再作通过依据——见文件后半 "v6.2：G1"。

以下为 v6 原判据的说明（原文保留）。

输入：同一组 dev 题上 pre（基座）与 post（先导 C-hi）各一份评测结果行（S5 的 v6 评测输出）。本模块只依赖每行的四个字段
（S5 必须提供，契约见 ROW_CONTRACT）：
  uid、family、difficulty、format_error（bool：回答格式非法——解析失败、超长、截断或判分 rejected_input）、
  main_success（bool：主口径成功——F-TUN 为 L3 K=3 平均裕量 robust_passed，F-DES 为 K=1 判定，F-EST 为主判据）、
  prompt_variant、template（V68：配对两侧的提示变体与模板必须一致，每侧只能有一种，否则拒绝）。

判据：
- **主判据 (a)**：只取 pre 格式合法的题（pre 已经会写格式，post 在这些题上的提升不可能来自"学会格式"），在该子集上同题配对：
  Δ = p_post − p_pre ≥ 10 pp（整数比较）且精确 McNemar 双侧 p < 0.01 → passed。
  子集题数 < MIN_SUBSET（100）时状态为 underpowered：既不算通过也不算失败，交人类（方案 B4.2）。
- **并列报告 (b)**：按格插补——pre 中格式非法的题以"基座在同一（族、档）格式合法回答上的成功率"作为期望成功
  （该格没有合法回答时退到同族，再退到 0），得 p_pre_fmt，报告 Δ_fmt 与配对 bootstrap 95% 区间（固定种子）。
  某族在 pre 中没有任何格式合法回答时，该族的插补退到 0，(b) 会把格式学习算成成功率提升：输出 imputation_degenerate
  （列出这些族/格）；主判据 (a) 不受影响（预注册 pilot_gate.imputation_note）。
- 全题 Δ（v5 判据）与格式错误率变化照旧报告，不作通过依据。
- 常数 DELTA_MIN、ALPHA、MIN_SUBSET、BOOTSTRAP、BOOTSTRAP_SEED 与 PREREG_v6.json 的 pilot_gate 数值由测试绑定（K-2 e）。
- 不实现"只奖励格式"的对照训练（H-b）。
"""
from fractions import Fraction
import json
import random
from pathlib import Path

from rl.autodl.gate import mcnemar_exact

DELTA_MIN = Fraction(10, 100)
ALPHA = Fraction(1, 100)
MIN_SUBSET = 100
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261127
ROW_CONTRACT = ('uid', 'family', 'difficulty', 'format_error', 'main_success', 'prompt_variant', 'template')
CRITERION = ('主判据(a)：pre 格式合法子集上同题配对 Δ≥10pp（整数比较）且精确 McNemar 双侧 p<0.01；子集 <100 题为 underpowered；'
             '并列(b)：按（族,档）插补的 Δ_fmt 与 bootstrap 区间；全题 Δ 只报告（H13 H-b）')


def _check(rows, name):
    for uid, r in rows.items():
        missing = [k for k in ROW_CONTRACT if k not in r]
        if missing:
            raise ValueError(f'{name} 行缺字段 {missing}（S5 评测输出契约）')
        if r['uid'] != uid or type(r['format_error']) is not bool or type(r['main_success']) is not bool:
            raise ValueError(f'{name} 行字段类型不符')
        if r['format_error'] and r['main_success']:
            raise ValueError(f'{name} 行格式非法却记成功')


def _paired(pairs):
    """pairs: [(pre_success, post_success)] → 统计与判定（同 rl/autodl/gate.paired 的口径）。"""
    n = len(pairs)
    b = sum(1 for x, y in pairs if y and not x)
    c = sum(1 for x, y in pairs if x and not y)
    k0 = sum(1 for x, _ in pairs if x); k1 = sum(1 for _, y in pairs if y)
    if n == 0:
        return dict(n=0, pre_successes=0, post_successes=0, discordant_post_only=0, discordant_pre_only=0,
                    delta=None, delta_exact=None, mcnemar_p=None, mcnemar_p_exact=None, meets=False)
    delta = Fraction(k1 - k0, n); p = mcnemar_exact(b, c)
    return dict(n=n, pre_successes=k0, post_successes=k1, discordant_post_only=b, discordant_pre_only=c,
                delta=float(delta), delta_exact=f'{delta.numerator}/{delta.denominator}',
                mcnemar_p=float(p), mcnemar_p_exact=f'{p.numerator}/{p.denominator}',
                meets=bool(delta >= DELTA_MIN and p < ALPHA))


def imputed_pre(pre):
    """(b) 每题的 pre 期望成功：合法 → 实际；非法 → 同格合法成功率（无则同族，再无则 0）。"""
    cell, fam = {}, {}
    for r in pre.values():
        if not r['format_error']:
            for table, key in ((cell, (r['family'], r['difficulty'])), (fam, r['family'])):
                s = table.setdefault(key, [0, 0]); s[0] += r['main_success']; s[1] += 1
    out = {}
    for uid, r in pre.items():
        if not r['format_error']:
            out[uid] = float(r['main_success'])
        else:
            s = cell.get((r['family'], r['difficulty'])) or fam.get(r['family'])
            out[uid] = s[0] / s[1] if s else 0.0
    return out


def bootstrap_ci(diffs, reps=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    rnd = random.Random(seed); n = len(diffs)
    if n == 0:
        return None
    means = sorted(sum(diffs[rnd.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [means[int(0.025 * reps)], means[int(0.975 * reps) - 1]]


def variants(rows, name):
    got = {(r['prompt_variant'], r['template']) for r in rows.values()}
    if len(got) != 1:
        raise ValueError(f'{name} 侧含多种提示变体/模板 {sorted(got)}（V68）')
    return got.pop()


def degenerate_cells(pre):
    """pre 中没有任何格式合法回答的族与（族,档）——这些格的插补退到 0（L-1 弱点 1）。"""
    fam_ok = {r['family'] for r in pre.values() if not r['format_error']}
    cell_ok = {(r['family'], r['difficulty']) for r in pre.values() if not r['format_error']}
    fams = sorted({r['family'] for r in pre.values()} - fam_ok)
    cells = sorted(f'{f}/{d}' for f, d in {(r['family'], r['difficulty']) for r in pre.values()} - cell_ok)
    return dict(families_without_valid=fams, cells_without_valid=cells)


def paired(pre, post):
    """pre/post: {uid: 行}。两侧题目集合必须相同（同题配对），提示变体与模板必须相同（V68）。"""
    if set(pre) != set(post) or not pre:
        raise ValueError('先导判据要求 pre 与 post 在同一组题上完成评测（同题配对）')
    _check(pre, 'pre'); _check(post, 'post')
    vp, vq = variants(pre, 'pre'), variants(post, 'post')
    if vp != vq:
        raise ValueError(f'先导判据两侧提示变体不一致：pre {vp}，post {vq}（V68：必须同一提示变体配对）')
    for uid in pre:
        if (pre[uid]['family'], pre[uid]['difficulty']) != (post[uid]['family'], post[uid]['difficulty']):
            raise ValueError('同一 uid 的族/档不一致')
    uids = sorted(pre)
    subset = [u for u in uids if not pre[u]['format_error']]
    a = _paired([(pre[u]['main_success'], post[u]['main_success']) for u in subset])
    status = 'underpowered' if a['n'] < MIN_SUBSET else ('passed' if a['meets'] else 'failed')
    imp = imputed_pre(pre)
    diffs = [float(post[u]['main_success']) - imp[u] for u in uids]
    full = _paired([(pre[u]['main_success'], post[u]['main_success']) for u in uids])
    n = len(uids)
    fmt0 = sum(pre[u]['format_error'] for u in uids); fmt1 = sum(post[u]['format_error'] for u in uids)
    families = {}
    for u in uids:
        f = families.setdefault(pre[u]['family'], dict(n=0, pre=0, post=0, subset_n=0, subset_pre=0, subset_post=0))
        f['n'] += 1; f['pre'] += pre[u]['main_success']; f['post'] += post[u]['main_success']
        if not pre[u]['format_error']:
            f['subset_n'] += 1; f['subset_pre'] += pre[u]['main_success']; f['subset_post'] += post[u]['main_success']
    deg = degenerate_cells(pre)
    return dict(status=status, passed=status == 'passed', criterion=CRITERION, prompt_variant=vp[0], template=vp[1],
                imputation_degenerate=dict(deg, degenerate=bool(deg['families_without_valid']),
                                           note='插补只作并列报告；族内无合法回答时 (b) 含格式学习，主判据 (a) 不受影响'),
                primary_valid_subset=a, min_subset=MIN_SUBSET,
                imputed=dict(p_pre_fmt=sum(imp.values()) / n, p_post=sum(post[u]['main_success'] for u in uids) / n,
                             delta_fmt=sum(diffs) / n, bootstrap95=bootstrap_ci(diffs), reps=BOOTSTRAP, seed=BOOTSTRAP_SEED),
                full_report_only=full, n=n,
                format_error_rate_pre=fmt0 / n, format_error_rate_post=fmt1 / n, format_error_rate_change=(fmt1 - fmt0) / n,
                by_family=families)


def read_rows(directory):
    rows = {}
    for line in (Path(directory) / 'samples.jsonl').read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row['uid'] in rows:
                raise ValueError('评测结果含重复 uid')
            rows[row['uid']] = row
    return rows


def decide(pre_dir, post_dir, out=None, prereg_sha256=None):
    result = paired(read_rows(pre_dir), read_rows(post_dir))
    result.update(pre=str(pre_dir), post=str(post_dir))
    if prereg_sha256 is not None:
        result['prereg_sha256'] = prereg_sha256
    if out is not None:
        out = Path(out)
        if out.exists() and json.loads(out.read_text()) != result:
            raise ValueError(f'{out} 已存在且结果不同，禁止覆盖')
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


# ---------------------------------------------------------------------------------------------------------------------
# v6.2：G1（预注册修订 R17，人类 2026-12-17 签字；第二轮按计划审查 M1–M4 改写——pre 条件提前、infra 上下界插补、题数合规，
# 这些改写待用户确认，见预注册 pending_human）。学习信号口径的先导判据。
#
# 输入：dev 上 pre（起点模型 π_SFT，hi 提示，不挂 adapter）与 post（先导 C-hi 的 adapter，运行时挂 LoRA）各一份**分布口径**评测
# （rl.v6.eval --samples-per-task 8 --temperature 1.0；每题一行，行内 answers 为 8 个回答，见 DIST_CONTRACT）。只计 F-TUN。
# 每个回答的 reward = 预注册奖励公式代入 L3 稳健 u_mean（格式非法记 0；评测端写入并签名，验收端由同一行的 scores 重算核对）。
#
# 一、合规性（不满足即报错，不是一种状态）：两侧题目集合相同且非空；F-TUN 的题目集合等于规范清单里的 F-TUN 题目集合
#     （expected_uids，由调用方用本机密钥重算给出；正式清单 100 题）；每题恰好 8 个回答；提示为 hi、两侧模板相同；
#     行不是先导前检查工具（rl.v6.prepilot）的产物。评测清单层面的合规（模型评测、身份、limit 为空、规范清单、签名链）
#     在 rl.v6.collect.pilot_materials（服务器端 decide62 与验收端 verify 共用）。
# 二、统计量（与第一轮相同）：题按 uid 升序；r̄_i = 8 个回答的 reward 均值；d_i = r̄_i^post − r̄_i^pre；Δr = mean_i d_i；
#     同题配对 bootstrap：random.Random(G1_BOOTSTRAP_SEED)，每次重抽依次取 n 个下标（randrange(n)）求 d 的均值，共 G1_BOOTSTRAP 次，
#     升序后下标 int(0.005·次数) = 10 为 99% 下界。达标 ⇔ Δr ≥ G1_DELTA_R（浮点比较）且下界 > 0。
# 三、infra 回答（重判后仍为 infra_failure）不剔除题目，按上下界插补，两种插补用同一组重抽下标（发生器只依赖题数与种子）：
#     最坏插补 W：post 的 infra 回答记 0、pre 的记 1；最好插补 B：post 记 1、pre 记 0。没有 infra 回答时 W = B = 第一轮的数值。
# 四、pre 侧条件：pre 的全部 F-TUN 回答里格式合法的比例 ≥ G1_MIN_PRE_FORMAT_RATE（19/20；分母是全部回答，不剔除任何题；
#     format_error 为真即非法，含 rejected_input；通过了解析的 infra 回答算合法）。训练开始之前由 stages.pilot_stage 判定并落盘
#     （pilot_pre_check.json）；不达标则不训练。
# 五、状态（次序即判定次序）：B 下仍不达标 → failed（先于一切：failed 不会被改判）；否则 pre 格式合法率不足 → underpowered；
#     否则 W 下达标 → passed；其余 → invalid。underpowered 不可放行；invalid 的补救只有对同一批已签名的回答重新判分
#     （rl.v6.rejudge，目录 <原目录>-rj<N>，N ≤ G1_REJUDGE_MAX），不重新生成、不重新评测、不重新训练；failed 不可重跑。
# F-DES、F-EST 的同一统计只报告。原判据 paired() 并列报告。
# 先导就绪预演（不属于先导）：同配置在训练分区预留题上按同一公式（最坏插补）计算，Δr ≥ G1_READY 且 95% 下界 ≥ G1_READY_LOWER 才上先导。
# 常数与 PREREG_v6.json 的 pilot_gate.g1 由测试逐项绑定。
# ---------------------------------------------------------------------------------------------------------------------
G1_FAMILY = 'F-TUN'
G1_VARIANT = 'hi'
G1_K = 8
G1_TEMPERATURE = 1.0
G1_DELTA_R = Fraction(3, 100)
G1_CI_LEVEL = Fraction(99, 100)
G1_BOOTSTRAP = 2000
G1_BOOTSTRAP_SEED = 20261127
G1_MIN_PRE_FORMAT_RATE = Fraction(19, 20)       # 第二轮（M2）：由 80% 提到 95%，且在训练开始之前判定
G1_READY = Fraction(9, 200)                     # 0.045 = 1.5 × 0.03
G1_READY_CI_LEVEL = Fraction(95, 100)           # 就绪线第二条：95% 区间下界
G1_READY_LOWER = Fraction(3, 100)               # ≥ 0.03
G1_REJUDGE_MAX = 3                              # 重判目录最多三级（<原目录>-rj1 … -rj3）
G1_IMPUTATIONS = {'worst': {'pre': 1.0, 'post': 0.0}, 'best': {'pre': 0.0, 'post': 1.0}}      # infra 回答的插补值（奖励的上下界）
G1_STATUS_ORDER = ('failed', 'underpowered', 'passed', 'invalid')
G1_REPORT_FAMILIES = ('F-TUN', 'F-DES', 'F-EST')
DIST_CONTRACT = ('uid', 'family', 'difficulty', 'prompt_variant', 'template', 'k', 'temperature', 'answers')
ANSWER_CONTRACT = ('index', 'format_error', 'reward', 'l3_pass', 'infra')
PREPILOT_FLAG = 'prepilot'                      # 先导前检查工具（rl.v6.prepilot）在行顶层写的标记；带标记的行只能进 readiness
G1_CRITERION = ('G1（v6.2 R17，第二轮改写）：只计 F-TUN；pre/post 各 8 个 temperature=1.0 的回答，reward = 预注册奖励公式代入 L3 稳健 u_mean（格式非法 0）；'
                '达标 = Δr（题级均值之差的平均）≥ 0.03 且同题配对 bootstrap（2000 次、种子 20261127）99% 区间下界 > 0；'
                'infra 回答按上下界插补（最坏：post 记 0、pre 记 1；最好：post 记 1、pre 记 0）；'
                '状态依次判定：最好插补下不达标 → failed；pre 格式合法率 < 95% → underpowered（训练前判定，不训练，不可放行）；'
                '最坏插补下达标 → passed；其余 invalid（只许对同一批已签名的回答重新判分）；failed 不可重跑')


def _check_dist(rows, name):
    for uid, r in rows.items():
        missing = [k for k in DIST_CONTRACT if k not in r]
        if missing:
            raise ValueError(f'{name} 行缺字段 {missing}（v6.2 分布口径评测契约）')
        if r['uid'] != uid or r['k'] != G1_K or float(r['temperature']) != G1_TEMPERATURE:
            raise ValueError(f'{name} 行不是 K={G1_K}、temperature={G1_TEMPERATURE} 的分布口径评测')
        ans = r['answers']
        if not isinstance(ans, list) or len(ans) != G1_K or [a.get('index') for a in ans] != list(range(G1_K)):
            raise ValueError(f'{name} 行的 answers 不是按 index 0..{G1_K - 1} 排列的 {G1_K} 个回答')
        for a in ans:
            missing = [k for k in ANSWER_CONTRACT if k not in a]
            if missing:
                raise ValueError(f'{name} 行的回答缺字段 {missing}')
            if type(a['format_error']) is not bool or type(a['infra']) is not bool:
                raise ValueError(f'{name} 行的回答字段类型不符')
            if a['infra']:
                if a['reward'] is not None:
                    raise ValueError(f'{name} 行：infra 回答不得带 reward')
            else:
                if type(a['reward']) not in (int, float) or not 0.0 <= a['reward'] <= 1.0:
                    raise ValueError(f'{name} 行：reward 必须是 [0,1] 内的数')
                if a['format_error'] and (a['reward'] != 0.0 or a['l3_pass']):
                    raise ValueError(f'{name} 行：格式非法的回答 reward 必须为 0 且不得记通过')


def _no_prepilot(rows, name):
    if any(r.get(PREPILOT_FLAG) for r in rows.values()):
        raise ValueError(f'{name} 侧含先导前检查工具（rl.v6.prepilot）的行：这类行只能用于就绪预演 readiness，不得进入 G1')


def _quantile_bounds(sorted_values, level):
    """百分位区间（与 bootstrap_ci 同一取法）：下界取第 int((1−level)/2·n) 个，上界取第 int((1+level)/2·n)−1 个。"""
    n = len(sorted_values)
    lo = int(Fraction(1, 2) * (1 - level) * n)
    hi = int(Fraction(1, 2) * (1 + level) * n) - 1
    return [sorted_values[lo], sorted_values[hi]]


def bootstrap_means(diffs, reps=G1_BOOTSTRAP, seed=G1_BOOTSTRAP_SEED):
    rnd = random.Random(seed); n = len(diffs)
    return sorted(sum(diffs[rnd.randrange(n)] for _ in range(n)) / n for _ in range(reps))


def _task_mean(row, fill):
    """题内 8 个回答的 reward 均值；infra 回答按 fill 记（上下界插补）。没有 infra 回答时与第一轮的题内均值逐位相同。"""
    return sum(fill if a['infra'] else float(a['reward']) for a in row['answers']) / len(row['answers'])


def format_counts(rows, uids):
    """(格式合法的回答数, 回答总数)。分母是全部回答，不剔除任何题；format_error 为真即非法（解析失败、超长、截断、rejected_input）；
    infra 回答按它自己的 format_error 计——通过了解析才会进仿真，所以一般算合法；解析就失败又碰上判分内部异常的回答算非法（保守）。"""
    total = sum(len(rows[u]['answers']) for u in uids)
    bad = sum(a['format_error'] for u in uids for a in rows[u]['answers'])
    return total - bad, total


def pre_format_ok(valid, total):
    """pre 格式合法率 ≥ G1_MIN_PRE_FORMAT_RATE（整数精确比较）。"""
    return total > 0 and Fraction(valid, total) >= G1_MIN_PRE_FORMAT_RATE


def _imputed(pre, post, uids, fill):
    """一种插补下的同题配对统计。fill = {'pre': x, 'post': y}：两侧 infra 回答的插补值。"""
    a = [_task_mean(pre[u], fill['pre']) for u in uids]
    b = [_task_mean(post[u], fill['post']) for u in uids]
    diffs = [y - x for x, y in zip(a, b)]
    means = bootstrap_means(diffs)
    delta = sum(diffs) / len(diffs)
    ci99 = _quantile_bounds(means, G1_CI_LEVEL)
    stat = dict(pre_reward_mean=sum(a) / len(a), post_reward_mean=sum(b) / len(b), delta_r=delta, ci99=ci99,
                ci95=_quantile_bounds(means, Fraction(95, 100)), meets=bool(delta >= float(G1_DELTA_R) and ci99[0] > 0.0))
    return stat, a, b


def g1_family(pre, post, family):
    """一族的同题配对统计（不作判定）。infra 回答不剔除题目，按上下界插补：worst / best 各给一份 Δr、99% 与 95% 区间与是否达标；
    顶层的 delta_r、ci99、ci95、pre_reward_mean、post_reward_mean 是最坏插补下的值（没有 infra 回答时两种插补相同）。
    另有题数、infra 回答数、两侧格式合法率（分母是全部回答）与每样本 L3 通过率（infra 回答按未通过计，只描述）。"""
    uids = sorted(u for u in pre if pre[u]['family'] == family)
    n_answers = len(uids) * G1_K
    infra = lambda rows: sum(a['infra'] for u in uids for a in rows[u]['answers'])
    out = dict(family=family, k=G1_K, n_tasks=len(uids), n_paired=len(uids), n_answers=n_answers,
               infra_answers=dict(pre=infra(pre), post=infra(post)),
               infra_tasks=sum(any(a['infra'] for a in pre[u]['answers'] + post[u]['answers']) for u in uids),
               reps=G1_BOOTSTRAP, seed=G1_BOOTSTRAP_SEED)
    if not uids:
        out.update(pre_reward_mean=None, post_reward_mean=None, delta_r=None, ci99=None, ci95=None, worst=None, best=None,
                   pre_format_valid_answers=0, post_format_valid_answers=0, pre_format_valid_rate=None, post_format_valid_rate=None,
                   pre_l3_pass_mean=None, post_l3_pass_mean=None, by_difficulty_descriptive={})
        return out
    worst, a, b = _imputed(pre, post, uids, G1_IMPUTATIONS['worst'])
    best, _, _ = _imputed(pre, post, uids, G1_IMPUTATIONS['best'])
    pre_valid, _ = format_counts(pre, uids); post_valid, _ = format_counts(post, uids)
    lp = lambda rows: sum(bool(x['l3_pass']) for u in uids for x in rows[u]['answers']) / n_answers
    by = {}
    for u, x, y in zip(uids, a, b):
        d = by.setdefault(str(pre[u]['difficulty']), dict(n=0, pre=0.0, post=0.0))
        d['n'] += 1; d['pre'] += x; d['post'] += y
    for d in by.values():
        d['pre'] /= d['n']; d['post'] /= d['n']; d['delta_r'] = d['post'] - d['pre']
    out.update({k: worst[k] for k in ('pre_reward_mean', 'post_reward_mean', 'delta_r', 'ci99', 'ci95')})
    out.update(worst=worst, best=best,
               pre_format_valid_answers=pre_valid, post_format_valid_answers=post_valid,
               pre_format_valid_rate=pre_valid / n_answers, post_format_valid_rate=post_valid / n_answers,
               pre_l3_pass_mean=lp(pre), post_l3_pass_mean=lp(post), by_difficulty_descriptive=dict(sorted(by.items())))
    return out


def g1_status(stat):
    """由 g1_family(…, 'F-TUN') 的统计给出状态。判定次序（预注册 pilot_gate.g1.status_order）：
    最好插补下仍不达标 → failed；否则 pre 格式合法率 < 95% → underpowered；否则最坏插补下达标 → passed；其余 invalid。"""
    if not stat['best']['meets']:
        return 'failed'
    if not pre_format_ok(stat['pre_format_valid_answers'], stat['n_answers']):
        return 'underpowered'
    return 'passed' if stat['worst']['meets'] else 'invalid'


def _g1_uids(rows, expected_uids, name):
    """合规性（M3）：该侧 F-TUN 的题目集合必须等于规范清单里的 F-TUN 题目集合，且非空。返回排好序的 uid。"""
    expected = set(expected_uids)
    got = {u for u, r in rows.items() if r['family'] == G1_FAMILY}
    if not expected:
        raise ValueError('G1：规范清单里没有 F-TUN 题（expected_uids 为空）')
    if got != expected:
        raise ValueError(f'G1：{name} 侧评到的 F-TUN 题目集合不等于规范清单的 F-TUN 题目集合（评到 {len(got)} 题，规范清单 {len(expected)} 题，'
                         f'缺 {len(expected - got)}、多 {len(got - expected)}）：先导门要求评完全部 F-TUN 题，题数不足不是一种状态')
    return sorted(got)


def _g1_variant(rows, name):
    v = variants(rows, name)
    if v[0] != G1_VARIANT:
        raise ValueError(f'G1 的评测必须用 {G1_VARIANT} 提示，{name} 侧是 {v[0]}')
    return v


def pre_check(pre, expected_uids):
    """pre 侧条件（M2）：在训练开始之前由 pre 的分布口径评测判定——全部 F-TUN 回答里格式合法的比例 ≥ 95%。
    pre：{uid: 分布口径评测行}；expected_uids：规范清单里的 F-TUN 题目集合。不达标 → status = 'underpowered'（不训练）。"""
    if not pre:
        raise ValueError('pre 条件：pre 的分布口径评测没有行')
    _check_dist(pre, 'pre'); _no_prepilot(pre, 'pre')
    v = _g1_variant(pre, 'pre')
    uids = _g1_uids(pre, expected_uids, 'pre')
    valid, total = format_counts(pre, uids)
    ok = pre_format_ok(valid, total)
    return dict(family=G1_FAMILY, k=G1_K, prompt_variant=v[0], template=v[1], n_tasks=len(uids), n_answers=total,
                n_format_valid=valid, n_format_error=total - valid,
                n_infra_answers=sum(a['infra'] for u in uids for a in pre[u]['answers']),
                format_valid_rate=valid / total, min_format_valid_rate=f'{G1_MIN_PRE_FORMAT_RATE.numerator}/{G1_MIN_PRE_FORMAT_RATE.denominator}',
                ok=ok, status='ok' if ok else 'underpowered',
                rule='pre 的全部 F-TUN 回答里格式合法的比例 ≥ 19/20（分母是全部回答，不剔除任何题；rejected_input 算非法）；'
                     '训练开始之前判定并落盘，不达标不训练（预注册 pilot_gate.g1.pre_condition）')


def g1(pre, post, expected_uids):
    """pre/post：{uid: 分布口径评测行}；expected_uids：规范清单里的 F-TUN 题目集合（必填）。合规性不满足即 ValueError。
    返回 G1 判定（status / passed）、两种插补下的统计与各族报告。"""
    if set(pre) != set(post) or not pre:
        raise ValueError('G1 要求 pre 与 post 在同一组题上完成分布口径评测（同题配对）')
    _check_dist(pre, 'pre'); _check_dist(post, 'post')
    _no_prepilot(pre, 'pre'); _no_prepilot(post, 'post')
    vp, vq = _g1_variant(pre, 'pre'), _g1_variant(post, 'post')
    if vp != vq:
        raise ValueError(f'G1 两侧提示变体不一致：pre {vp}，post {vq}（V68：必须同一提示变体配对）')
    for uid in pre:
        if (pre[uid]['family'], pre[uid]['difficulty']) != (post[uid]['family'], post[uid]['difficulty']):
            raise ValueError('同一 uid 的族/档不一致')
    _g1_uids(pre, expected_uids, 'pre'); _g1_uids(post, expected_uids, 'post')
    fams = {f: g1_family(pre, post, f) for f in G1_REPORT_FAMILIES if any(r['family'] == f for r in pre.values())}
    main = fams[G1_FAMILY]
    status = g1_status(main)
    return dict(status=status, passed=status == 'passed', criterion=G1_CRITERION, family=G1_FAMILY,
                prompt_variant=vp[0], template=vp[1], delta_min=float(G1_DELTA_R), ci_level=float(G1_CI_LEVEL),
                min_pre_format_rate=float(G1_MIN_PRE_FORMAT_RATE), status_order=list(G1_STATUS_ORDER),
                imputation=dict(worst='post 的 infra 回答记 0、pre 的 infra 回答记 1', best='post 的 infra 回答记 1、pre 的 infra 回答记 0',
                                note='两种插补用同一组重抽下标；没有 infra 回答时两者相同'),
                primary=main, report_only_families={f: v for f, v in fams.items() if f != G1_FAMILY})


def readiness(pre, post):
    """先导就绪预演（训练分区预留题，同一公式；不属于先导、可重复、次数全部披露）：最坏插补下 Δr ≥ G1_READY（0.045）且
    95% 区间下界 ≥ G1_READY_LOWER（0.03）才上先导（第二条是第二轮加的，待用户确认）。pre/post：{uid: 分布口径评测行}，
    可以是先导前检查工具（rl.v6.prepilot）的行（split = 'train'、带 prepilot 标记、盲法下没有 lo_pass / exploit / conservative）。
    不套用规范清单与 hi 提示的要求（预留题每族 50 道）；pre 的格式合法率只报告。"""
    _check_dist(pre, 'pre'); _check_dist(post, 'post')
    if set(pre) != set(post) or not pre:
        raise ValueError('就绪预演要求 pre 与 post 在同一组题上完成分布口径评测')
    if variants(pre, 'pre') != variants(post, 'post'):
        raise ValueError('就绪预演两侧提示变体或模板不一致（V68）')
    for uid in pre:
        if (pre[uid]['family'], pre[uid]['difficulty']) != (post[uid]['family'], post[uid]['difficulty']):
            raise ValueError('同一 uid 的族/档不一致')
    stat = g1_family(pre, post, G1_FAMILY)
    if not stat['n_tasks']:
        raise ValueError('就绪预演的评测里没有 F-TUN 题')
    w = stat['worst']
    meets_delta = bool(w['delta_r'] >= float(G1_READY)); meets_lower = bool(w['ci95'][0] >= float(G1_READY_LOWER))
    return dict(ready=meets_delta and meets_lower, threshold=float(G1_READY), lower_threshold=float(G1_READY_LOWER),
                ci_level=float(G1_READY_CI_LEVEL), delta_r=w['delta_r'], ci95_lower=w['ci95'][0],
                meets_delta=meets_delta, meets_lower=meets_lower,
                pre_format_valid_rate=stat['pre_format_valid_rate'],
                pre_format_ok=pre_format_ok(stat['pre_format_valid_answers'], stat['n_answers']),
                rule='最坏插补下 Δr ≥ 1.5 × 0.03 且同题配对 bootstrap 95% 区间下界 ≥ 0.03（预注册 pilot_gate.g1.readiness）；'
                     'pre_format_ok 只报告',
                primary=stat)


T0_FDES_DROP_WARN = Fraction(10, 100)           # 报告项：F-DES 温度 0 成功率下降超过 10 个百分点时提示人类复核（不作判据）
F_TUN_INFORMATIVE_MIN = Fraction(10, 100)       # R6（只报告）：先导后 F-TUN dev 稳健通过率 < 10% 时标注"检验信息量有限"


def t0_report(legacy):
    """由原判据 paired() 的输出抽出两条只报告的提示（不作通过依据）。"""
    fam = legacy['by_family']
    rate = lambda f, side: (Fraction(fam[f][side], fam[f]['n']) if f in fam and fam[f]['n'] else None)
    des0, des1 = rate('F-DES', 'pre'), rate('F-DES', 'post')
    tun0, tun1 = rate('F-TUN', 'pre'), rate('F-TUN', 'post')
    return dict(f_des_t0_success=[float(des0) if des0 is not None else None, float(des1) if des1 is not None else None],
                f_des_t0_drop_gt_10pp=bool(des0 is not None and des0 - des1 > T0_FDES_DROP_WARN),
                f_tun_t0_success=[float(tun0) if tun0 is not None else None, float(tun1) if tun1 is not None else None],
                f_tun_post_below_10pct=bool(tun1 is not None and tun1 < F_TUN_INFORMATIVE_MIN),
                note='只报告：F-DES 温度 0 成功率下降 > 10 个百分点时 main 前请人类复核；先导后 F-TUN dev 稳健通过率 < 10% 时主结论须标注'
                     '"策略未进入可行域，检验信息量有限"（R6）')


def decide_rows(pre_t0, post_t0, pre_dist, post_dist, expected_uids):
    """v6.2 先导判据（纯函数）：status/passed 取 G1（分布口径的两份）；原判据（温度 0、三族合并）并列报告。四个输入都是 {uid: 行}。"""
    result = g1(pre_dist, post_dist, expected_uids)
    legacy = paired(pre_t0, post_t0)
    result.update(version='v6.2', legacy_v6_criterion_report_only=legacy, t0_report_only=t0_report(legacy))
    return result


def not_trained(pre):
    """pre 侧条件不达标时的先导判据：训练开始之前判定，先导不训练；status = 'underpowered'（不可放行）。pre：pre_check 的输出。"""
    if pre.get('ok') is not False or pre.get('status') != 'underpowered':
        raise ValueError('not_trained 只用于 pre 侧条件不达标的情形')
    return dict(status='underpowered', passed=False, version='v6.2', stage='pre_check', criterion=G1_CRITERION, family=G1_FAMILY,
                status_order=list(G1_STATUS_ORDER), pre_check=pre, primary=None,
                reason='pre 侧条件不达标（pre 的 F-TUN 回答格式合法率 < 19/20）：训练开始之前判定，先导不训练；不可放行，'
                       '停止并保留记录，其他做法须修订预注册（预注册 pilot_gate.g1.underpowered）')


def gate_file_matches(saved, recomputed):
    """落盘的 pilot_gate.json 与重算结果是否一致：重算给出的每个键都必须相同（文件另带 prereg_sha256）。"""
    return {k: saved.get(k) for k in recomputed} == json.loads(json.dumps(recomputed))


def write_gate(out, result):
    """写 pilot_gate.json。已存在且内容相同 → 原样重写；内容不同 → 只有一种情形允许覆盖：落盘状态是 invalid、新结果的重判级数
    （rejudge_level）更高，且落盘内容等于新结果里记录的那一级（rejudge_history）——即 invalid 之后对同一批回答重新判分。
    其余一律拒绝（failed、passed、underpowered 不可改写；不许降级）。"""
    out = Path(out)
    new = json.loads(json.dumps(result))
    if out.exists():
        old = json.loads(out.read_text())
        if old != new:
            level, history = old.get('rejudge_level'), new.get('rejudge_history') or []
            body = lambda g: {k: v for k, v in g.items() if k not in ('rejudge_history', 'prereg_sha256')}
            allowed = (old.get('status') == 'invalid' and type(level) is int and 0 <= level < len(history)
                       and type(new.get('rejudge_level')) is int and new['rejudge_level'] > level
                       and old.get('prereg_sha256') == new.get('prereg_sha256')
                       and body(old) == history[level] and (old.get('rejudge_history') or []) == history[:level])
            if not allowed:
                raise ValueError(f'{out} 已存在且结果不同，禁止覆盖（只有 invalid 之后对同一批回答重新判分、重判级数升高时才更新）')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def decide62(root, out=None, prereg_sha256=None):
    """实验目录 → pilot_gate.json。服务器端入口（stages.pilot_stage）：先做与验收端相同的合规性核对
    （rl.v6.outputs.pilot_gate → rl.v6.collect.pilot_materials：四份 dev 评测都是登记的模型评测、题目清单是规范清单、
    没有 limit、签名链与派生量完好、重判目录逐级合规、pre 条件与落盘的 pilot_pre_check.json 一致），再算 G1。"""
    from rl.v6 import outputs
    result = outputs.pilot_gate(root)
    if prereg_sha256 is not None:
        result['prereg_sha256'] = prereg_sha256
    if out is not None:
        write_gate(out, result)
    return result
