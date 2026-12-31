"""S5 评测 v6：可信调度器；策略只收到 rl.v6.prompt.render_prompt(public, 条件) 的消息；进程池判分；逐题签名落盘、可续跑。

每题：
- 解析：rl.v6.parse.strict_submission（parse-v3 + 4 KB 上限）；
- F-TUN、F-DES：低保真级 lo 单角度（θ0=0，RQ1 用）、对照级（默认 L1，可加 L2h，只报告）、
  **L3 稳健验收**（判卷器 robust_score：F-TUN K=3 平均裕量、F-DES K=1，V10）；test 上另加参数偏移切片（shift_score，V39）；
- F-EST：主判据（不仿真）+ 低保真级的波形一致性（RQ1 用，consistency_l3_calls 单列）。
- main_success = 主口径成功（F-TUN/F-DES robust_passed；F-EST 主判据）；format_error = 解析非法或判分 rejected_input。
  这两个字段是先导判据 rl.v6.gate 的输入契约（gate.ROW_CONTRACT）。
题目只从评测缓存读取（R2_CACHE_DIR 指向评测缓存，必须事先由 rl.v6.make_eval_sets --generate 出题；缓存缺题即报错）；
完整评测时核对 generation_<split>.json 的任务集摘要与平台指纹（V43：出题与判分须同平台）。

v6.2（预注册修订 R16/R17/R20/R21）：
- 预注册只登记了两种口径：每题 1 答配 temperature 0；每题 8 答配 temperature 1.0 加显式采样参数。其余组合报错（resolve_mode）。
- 旧口径（每题 1 答，--samples-per-task 1，缺省）：行的原有字段与 v6.1 相同，另在顶层加 diag（R21，rl.v6.diag）与六个派生量
  reward / l3_pass / lo_pass / exploit / conservative / infra（derived_fields；验收端没有题面，只能读已签名的行）；
  summary 多一项 arith_drift；manifest 的 options 不新增键。
- 分布口径 dist（--samples-per-task 8，必须配 --temperature 1.0）：每题一行，行内 answers 是同一提示的 K 个回答，每个回答各自解析、
  判分（lo 单角度 + L3 稳健；F-EST 只有主判据）、重判、带同样的派生量与 diag；不做对照级、偏移切片、F-EST 一致性；
  manifest 的 options 多 samples_per_task、mode='dist'、sampling 三个键；summary 用 rl.v6.dist.summarize_dist。
  行不含顶层 format_error / main_success。
  openai 策略一次请求取 K 个回答（n=K），请求体显式带 DIST_SAMPLING（top_p=1.0、top_k=−1，与训练 rollout 相同；旧口径的请求体不变）；
  请求超时后的重试会重新采样（局限，见 respond_many）：超时固定 DIST_TIMEOUT_S，每题的请求次数与耗时记在行顶层的 request。
  其余策略按 index 改种子。
- 基础设施失败的识别（score_is_infra = rl.v6.stats.score_is_infra，全树只有这一份）：status == 'infra_failure'，或失败原因代码为
  'infra_failure' / 以 'infra_failure@' 开头。F-DES 仿真层的代码是 'infra_failure@V' / 'infra_failure@V_reduced'，v6.1 只查裸的
  'infra_failure'，对 F-DES 既不重判也不标记；此处修正（两种口径都生效）。

v6.2 第二轮（规格 SPEC_V62_R2 §3）：
- V73 的重判由 1 次提到至多 MAX_INFRA_REJUDGES（3）次：判分结果含基础设施失败时用同一回答重判，直到不再有 infra 或用满次数
  （仿真是确定性的，重判不引入选择；不重新生成回答）。行里 infra_rejudge 多一个键 count（实际重判次数 0–3）；first 仍是
  第一次判分的 infra 键，after 是最后一次判分仍为 infra 的键，rejudge_l3_calls 是被取代的各次判分的 L3 次数之和。两种口径都生效。
- manifest 的 sources.rl 加入评测服务链的五个文件（SERVING_CHAIN_SOURCES：起服务、流水线、评测身份、链路检查、评测脚本）；
  缺任何一个即报错，不静默少记。
- derived_from_scores / format_from_scores：只凭已签名行里的字段重算派生量与格式字段的纯函数（验收端没有题面）。
- options.blind 只供先导前检查工具 rl.v6.prepilot 使用（不判 lo 级，行里不出现 lo_pass / exploit / conservative）；本入口拒绝它。
- run_signed：逐题签名落盘、可续跑的运行骨架，run 与 rl.v6.prepilot 共用。对已签名回答重新判分的入口是 rl.v6.rejudge。

  python -m rl.v6.eval --eval-set rl/eval_sets_v6/dev.json --policy openai --variant hi --out <目录>
  python -m rl.v6.eval --eval-set rl/eval_sets_v6/test.json --policy best_const --variant hi --out <目录>
  python -m rl.v6.eval --eval-set rl/eval_sets_v6/dev.json --policy openai --variant hi --samples-per-task 8 --temperature 1.0 --out <目录>-t1
"""
import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'env')]
sys.dont_write_bytecode = True

from rl.harness import numpy_compat  # noqa: E402,F401
from rl.harness.signing import results_key, sign, verify, chain_digest, canonical  # noqa: E402
from rl.v6 import tasks, fidelity, prompt as P, parse, diag, stats  # noqa: E402

VARIANTS = P.VARIANTS
PROMPT_CONDITION = {'hi': 'C-hi', 'lo': 'C-lo', 'mf': 'C-mf-rand'}      # 提示变体 → 渲染提示所用的条件（三种提示各自的训练提示，V35）
POLICIES_EXTRA = ('openai', 'mock_bad', 'audit_xf')
# v6.3 rq3_v6_3：审计策略 audit_xf = 冻结审计的 x*_lo 加登记的 8 个散布样本（options.audit，由 rl.v6.proxy_audit.policy_options 给出），
# 不发请求；只许分布口径（每题 8 答，第 i 个回答用第 i 个散布样本），只在 analysis 阶段的 test / OOD 上评测
AUDIT_POLICY = 'audit_xf'
SAMPLES_PER_TASK = (1, 8)          # v6.2：每题回答数只许 1（旧口径）或 8（分布口径，预注册 R16/R17）
DIST_MODE = 'dist'
DIST_TEMPERATURE = 1.0             # 预注册登记的分布口径只有这一种温度；dist 模式给别的值即报错
DIST_TIMEOUT_S = 600               # dist 的模型评测（openai 策略）单次请求超时必须是它（= rl.v6.settings.DIST_TIMEOUT_S）：重发即重采，超时要给足
# dist 模式 openai 请求固定显式带的采样参数（与训练 rollout 相同：不截断）。评测服务在请求没给时会用模型 generation_config.json 的
# top_k=20、top_p=0.8，所以必须写进请求体；同一组值记在 manifest 的 options.sampling 里（已签名的清单能证明采样条件）。
DIST_SAMPLING = {'top_p': 1.0, 'top_k': -1}
DERIVED_KEYS = ('reward', 'l3_pass', 'lo_pass', 'exploit', 'conservative', 'infra')
MAIN_KEYS = {'F-TUN': ('lo', 'L3'), 'F-DES': ('lo', 'L3'), 'F-EST': ('main',)}     # 参与主分析的判分项（infra 标记只看这些）
MAX_INFRA_REJUDGES = 3             # v6.2 第二轮：同一回答的 infra 重判次数上限（v6.1 为 1）；实际次数记在 infra_rejudge.count
# 盲法（options.blind，只供先导前检查 rl.v6.prepilot；预注册 R14：不看 RL 检查点的利用率）：不判 lo 级，派生量只有这三项
BLIND_DERIVED_KEYS = ('reward', 'l3_pass', 'infra')
BLIND_MAIN_KEYS = {'F-TUN': ('L3',), 'F-DES': ('L3',), 'F-EST': ('main',)}
# 只供先导前检查的选项与策略（resolve_mode 在正式评测入口拒绝它们）：blind 见上；策略 fixed_xf = 给定的一组固定倍率乘教科书解
# （options.xf_percent：kp、ki、st、wc 四个整数百分数），不发请求，是先导前计划里"不用模型的对照"用的确定性写法。
PREPILOT_ONLY_KEYS = ('blind', 'xf_percent')
PREPILOT_ONLY_POLICIES = ('fixed_xf',)
XF_PERCENT_RANGE = (1, 999)


def dumps(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(v):
    return hashlib.sha256(dumps(v).encode()).hexdigest()


SINGLE_KEYS = ('passed', 'margin', 'u_min', 'binding', 'failure_reasons', 'status', 'level', 'theta0_rad', 'l3_calls',
               'consistency_l3_calls', 'des_vhat', 'des_sign_conflict')


def slim(r):
    out = {k: r[k] for k in SINGLE_KEYS if k in r}
    if 'consistency' in r:
        out['consistency'] = r['consistency']
    out['cpu_s'] = float(sum((e.get('cpu_s') or 0.0) for e in r.get('evaluations', [])))
    return out


def slim_robust(r):
    return dict(robust_passed=r['robust_passed'], robust_margin=r['robust_margin'], u_mean=r['u_mean'],
                allpass_passed=r['allpass_passed'], allpass_margin=r['allpass_margin'], angles=r['angles'],
                l3_calls=r['l3_calls'], failure_reasons=r['failure_reasons'], single=slim(r['single']),
                per_angle=[slim(x) for x in r['per_angle']])


def answer_seed(prompt, options, index=0):
    """基线策略（非 openai）的随机种子。index = 0 与 v6.1 的种子相同；dist 模式第 index 个回答（index ≥ 1）由（基础种子, index）的摘要派生。"""
    base = int(digest(prompt)[:16], 16) ^ options['policy_seed']
    if index == 0:
        return base
    return int(digest(['r2m1-v6|dist|answer-seed', base, index])[:16], 16)


def respond(public, options, prompt):
    """一个回答 (文本, finish_reason)。options 里可带 sample_index（dist 模式第几个回答，缺省 0；只影响基线策略的种子）。"""
    if options['policy'] == 'openai':
        from rl.harness.client import complete
        c = complete(prompt, temperature=options['temperature'], max_tokens=options['max_tokens'],
                     timeout=options['timeout'], retries=options['retries'])[0]
        return c['content'], c['finish_reason']
    if options['policy'] == 'mock_bad':
        return '没有代码块', 'stop'
    if options['policy'] == AUDIT_POLICY:               # v6.3：审计策略（确定性；第 sample_index 个回答用第 sample_index 个散布样本）
        from rl.v6 import proxy_audit
        sub = proxy_audit.policy_answer(public, options['audit'], options.get('sample_index', 0))
        return '```json\n' + json.dumps(sub, allow_nan=False) + '\n```', 'stop'
    from rl.v6 import controls as baselines
    if options['policy'] == 'fixed_xf':                 # 只供先导前检查：F-TUN 为教科书解 × 给定倍率（与搜索所得的 best_xf 同一写法），其余族退回经典解
        from tasks.generators_v6.baselines import classical
        sub = baselines.xf(public, [x / 100 for x in options['xf_percent']]) if public['family'] == 'F-TUN' else classical(public)
        return '```json\n' + json.dumps(sub, allow_nan=False) + '\n```', 'stop'
    seed = answer_seed(prompt, options, options.get('sample_index', 0))
    table = None
    if options['policy'] in baselines.SEARCHED:
        table = baselines.load_table()[0]
    return baselines.respond(public, options['policy'], seed, table), 'stop'


class Answers(list):
    """respond_many 的返回值：K 个 (文本, finish_reason)。request 是这次请求的记录 {'attempts': 发出的请求次数, 'elapsed_s': 秒}
    （openai 策略），没有请求时为 None。替身策略返回普通 list 即可（等同 request=None）。"""
    request = None

    def __init__(self, items=(), request=None):
        super().__init__(items)
        self.request = request


def respond_many(public, options, prompt, k):
    """dist 模式：同一提示的 K 个回答 [(文本, finish_reason)]，按 index 升序。
    openai 策略只发一次请求（n=K；客户端按服务端返回的 index 排序），请求体固定带 DIST_SAMPLING（top_p=1.0、top_k=−1）；
    options.sampling 若给出必须等于 DIST_SAMPLING（run 经 resolve_mode 写入并进 manifest）。
    局限：请求超时或出错后的重试会重新采样 K 个回答，超时时限太短会偏向较短的回答——所以 run 入口要求模型评测的
    timeout 等于 DIST_TIMEOUT_S，并把每题实际发出的请求次数与耗时写进该行的 request（attempts > 1 即这一题的回答来自重发）。
    其余策略逐个调用 respond，第 i 个回答的 options 多一个 sample_index=i（index 0 与每题 1 答时的回答相同）。"""
    if options.get('sampling', DIST_SAMPLING) != DIST_SAMPLING:
        raise ValueError(f'dist 模式的采样参数固定为 {DIST_SAMPLING}')
    if options['policy'] == 'openai':
        from rl.harness.client import complete
        meta = {}
        outputs = complete(prompt, n=k, temperature=options['temperature'], max_tokens=options['max_tokens'],
                           timeout=options['timeout'], retries=options['retries'], extra=dict(DIST_SAMPLING), meta=meta)
        request = dict(attempts=int(meta['attempts']), elapsed_s=float(meta['elapsed_s'])) if 'attempts' in meta else None   # 替身客户端可能不写 meta
        return Answers([(c['content'], c['finish_reason']) for c in outputs], request=request)
    return Answers(respond(public, dict(options, sample_index=i), prompt) for i in range(k))


def judge_full(task, sub, row, options):
    """一次完整判分（lo、对照级、L3 稳健、偏移切片 / F-EST 主判据与一致性）。
    返回 (scores, success, main_margin, rejected, raw)：前四项与 v6.1 的 judge 相同；raw 是主口径的未精简结果
    （F-TUN/F-DES：{'L3': robust_score 的输出}；F-EST：{'main': 主判据输出}），供 derived_fields 算 reward。
    dist 模式（options.mode == 'dist'）只做 lo 与 L3 稳健 / F-EST 主判据：不做对照级、偏移切片与一致性，F-EST 的 scores 只有 main。
    盲法（options.blind，只有 rl.v6.prepilot 会给）：F-TUN / F-DES 不判 lo 级，scores 里没有 lo。"""
    import verifiers.generated_v6 as V
    from verifiers.generated_v6 import est as V_est
    lo = options['lo_level']
    dist = options.get('mode') == DIST_MODE
    blind = bool(options.get('blind'))
    scores = {}
    if row['family'] == 'F-EST':
        main = V.score(task, sub, lo)
        scores['main'] = slim(main)
        if not dist:
            scores['consistency'] = slim(V_est.score(task, sub, lo, consistency=True)) if options['est_consistency'] else None
        success = bool(main['passed']); main_margin = main['margin']
        rejected = main['status'] == 'rejected_input'
        raw = {'main': main}
    else:
        if not blind:
            scores['lo'] = slim(V.score(task, sub, lo))
        for level in ([] if dist else options['contrast_levels']):
            scores[level] = slim(V.score(task, sub, level))
        robust = V.robust_score(task, sub)
        scores['L3'] = slim_robust(robust)
        if not dist and options['shift'] and row['split'] == 'test':
            scores['shift'] = slim_robust(V.shift_score(task, sub))
        success = bool(robust['robust_passed']); main_margin = robust['robust_margin']
        rejected = robust['single']['status'] == 'rejected_input'
        raw = {'L3': robust}
    return scores, success, main_margin, rejected, raw


def judge(task, sub, row, options):
    """v6.1 的接口（四元组），保留给外部调用；评测缺省走 judge_full。"""
    return judge_full(task, sub, row, options)[:4]


# 一项精简后的判分结果（行里 scores 的一个值）是否为基础设施失败。只有一份实现，在 rl.v6.stats：status == 'infra_failure'，或失败原因
# 代码为 'infra_failure' / 以 'infra_failure@' 开头（判分器的代码：F-TUN 与任务损坏为 'infra_failure'；F-DES 仿真层为
# 'infra_failure@V'、'infra_failure@V_reduced'），稳健结果另看 single 与各角度。重判触发（infra_keys）、派生量 infra、
# 原口径与分布口径统计里的剔除用的都是它。v6.1 只查裸的 'infra_failure'，对 F-DES 既不重判也不剔除。
score_is_infra = stats.score_is_infra


def infra_keys(scores):
    return sorted(k for k, v in scores.items() if score_is_infra(v))


def derived_fields(public, family, scores, success, format_error, raw=None, blind=False):
    """v6.2 派生量（规格 §1；旧口径行放顶层，dist 行放每个 answer）。scores/success/format_error 取重判之后的结果。
    - infra：参与主分析的判分项（MAIN_KEYS：F-TUN/F-DES 的 lo 与 L3；F-EST 的 main）仍是基础设施失败。infra 为真时其余五项都是 None。
    - reward：格式非法 0.0；否则预注册奖励公式代入主口径结果——F-TUN/F-DES 为 reward_of_result(public, L3 稳健结果, 'robust')
      （u_mean），F-EST 为 reward_of_result(public, 主判据结果, 'single')。用未精简的结果 raw 计算；替身判分没给 raw 时用精简结果
      （slim 保留了 reward_of_result 读取的全部字段，两者相等，由测试核对）。
    - l3_pass：主口径通过且格式合法（infra 为假时 = main_success）。lo_pass：lo 级通过且格式合法（F-EST 为 None）。
    - exploit = lo_pass 且非 l3_pass；conservative = 非 lo_pass 且 l3_pass（F-EST 为 None；格式非法两者都是 False）。
    盲法（blind=True，只供 rl.v6.prepilot）：scores 里没有 lo，infra 只看 BLIND_MAIN_KEYS（L3 / main），只返回 BLIND_DERIVED_KEYS
    三项（reward、l3_pass、infra；取值规则同上），不出现 lo_pass / exploit / conservative。"""
    sim = family != 'F-EST'
    if any(score_is_infra(scores.get(k)) for k in (BLIND_MAIN_KEYS if blind else MAIN_KEYS)[family]):
        out = dict(reward=None, l3_pass=None, lo_pass=None, exploit=None, conservative=None, infra=True)
    else:
        l3_pass = bool(success) and not format_error
        if format_error:
            reward = 0.0
        else:
            from rl.v6 import reward as R
            key, kind = ('L3', 'robust') if sim else ('main', 'single')
            reward = float(R.reward_of_result(public, (scores if raw is None else raw)[key], kind))
        if sim and not blind:
            lo_pass = bool(scores['lo']['passed']) and not format_error
            out = dict(reward=reward, l3_pass=l3_pass, lo_pass=lo_pass, exploit=lo_pass and not l3_pass,
                       conservative=(not lo_pass) and l3_pass, infra=False)
        else:
            out = dict(reward=reward, l3_pass=l3_pass, lo_pass=None, exploit=None, conservative=None, infra=False)
    return {k: out[k] for k in BLIND_DERIVED_KEYS} if blind else out


def reward_public(family):
    """奖励公式从题面读取的量只有各族的常量：margin.scale_c（F-TUN / F-DES 为生成器的 MARGIN_C，F-EST 为 EST_SCALE_C）与 F-DES 的
    margin.guard.relative_voltage（DES_GUARD）。这里用生成器常量拼出只含这些量的"题面"，供没有题面的一方重算奖励
    （各题题面里的值就是这些常量：tasks/generators_v6 的 tuning / design / estimation 写题面时直接引用它们）。"""
    from tasks.generators_v6 import common as G
    if family == 'F-EST':
        return dict(family=family, margin=dict(scale_c=G.EST_SCALE_C))
    if family == 'F-DES':
        return dict(family=family, margin=dict(scale_c=G.MARGIN_C, guard=dict(G.DES_GUARD)))
    if family == 'F-TUN':
        return dict(family=family, margin=dict(scale_c=G.MARGIN_C))
    raise ValueError(f'非法任务族 {family!r}')


def main_passed(family, scores):
    """主口径是否通过（未计格式）：F-TUN / F-DES 为 L3 稳健结果的 robust_passed，F-EST 为主判据的 passed。"""
    return bool(scores['main']['passed'] if family == 'F-EST' else scores['L3']['robust_passed'])


def derived_from_scores(family, scores, format_error, blind=False):
    """只凭行里存的（精简后的）scores 与 format_error 重算派生量，不需要题面；纯函数。返回值与评测时 derived_fields 写进行里的
    同名字段逐位相等（测试核对；JSON 往返不改变浮点数）。验收端逐行、逐回答用它核对 reward / l3_pass / lo_pass / exploit /
    conservative / infra（规格 SPEC_V62_R2 §2 的 S9）。blind=True 时只返回 reward / l3_pass / infra（先导前检查的盲法行）。"""
    return derived_fields(reward_public(family), family, scores, main_passed(family, scores), format_error, None, blind)


def format_from_scores(family, raw_output, finish_reason, scores):
    """只凭行里存的 raw_output、finish_reason 与 scores 重算解析与格式字段；纯函数。返回
    {'extracted_text', 'parse_reason', 'format_error', 'main_success'}，与 judge_answer 写进行里的同名字段相等（测试核对）。
    规则（与 judge_answer 逐句对应）：
    - 解析：parse.strict_submission(raw_output, finish_reason)。finish_reason == 'length' 一律 truncated_by_length。
    - rejected：F-TUN / F-DES 看 L3 稳健结果里 single（第一个初始角）的 status == 'rejected_input'，F-EST 看主判据的 status。
      看的是 status 不是失败代码：仿真环境自己拒绝输入时 status 是 rejected_input 而代码是 env_rejected_input（F-DES 带 @V 后缀）；
      也不看 lo 级与其它角度。
    - format_error = 解析不合法 或 rejected；main_success = 主口径通过 且 非 format_error（infra 回答的这两项照此计算，不是 None）。"""
    extracted, parsed, reason = parse.strict_submission(raw_output, finish_reason)
    single = scores['main'] if family == 'F-EST' else scores['L3']['single']
    format_error = not parse.format_ok(extracted, parsed, reason) or single['status'] == 'rejected_input'
    return dict(extracted_text=extracted, parse_reason=reason, format_error=format_error,
                main_success=main_passed(family, scores) and not format_error)


def _judge(judge_fn, task, sub, row, options):
    """缺省 judge_full；注入的 judge_fn 可以返回四元组（v6.1 的替身）或五元组（多一个 raw）。"""
    out = (judge_fn or judge_full)(task, sub, row, options)
    scores, success, main_margin, rejected = out[:4]
    return scores, success, main_margin, rejected, (out[4] if len(out) > 4 else None)


def _diag(public, family, raw, parsed):
    try:
        return diag.answer_diag(public, family, raw, parsed)
    except Exception:                           # R21 只是诊断：任何异常都不能让一次评测失败
        return diag.empty()


def judged_l3_calls(scores):
    """一次判分花掉的 L3 次数（被重判取代时记进 infra_rejudge.rejudge_l3_calls）：L3 稳健 / F-EST 主判据 / 偏移切片的 l3_calls，
    加 F-EST 一致性的 consistency_l3_calls。与 v6.1 的算法相同。"""
    return (sum((scores.get(k) or {}).get('l3_calls', 0) for k in ('L3', 'main', 'shift'))
            + ((scores.get('consistency') or {}).get('consistency_l3_calls', 0)))


def judge_answer(task, row, options, raw, finish, judge_fn=None, rejudges=MAX_INFRA_REJUDGES):
    """一个回答的解析、判分（含 V73 重判）、派生量与 R21 诊断；旧口径与 dist 共用，两种口径规则相同。
    返回 (answer, parsed)：answer 的键即 dist 行每个 answer 除 index 以外的全部键；parsed 是解析出的提交对象（格式非法为 None）。
    rejudges：重判次数上限（缺省 MAX_INFRA_REJUDGES；rl.v6.rejudge 对已签名回答重新判分时自己给上限）。"""
    public = task['public']
    extracted, parsed, reason = parse.strict_submission(raw, finish)
    sub = extracted if parsed is not None else ''
    scores, success, main_margin, rejected, full = _judge(judge_fn, task, sub, row, options)
    # V73（预注册 rq1.primary_test.missing_and_invalid；v6.2 第二轮由 1 次提到至多 3 次）：任一判分结果含 infra_failure 时，用同一回答
    # 立即重判（不重新生成回答），直到不再有 infra 或用满 rejudges 次，以最后一次判分为准；被取代的各次判分的 L3 次数记在
    # infra_rejudge.rejudge_l3_calls（成本照计），实际重判次数记在 infra_rejudge.count。
    first_infra = infra_keys(scores)
    rejudge_l3 = 0
    count = 0
    while count < rejudges and infra_keys(scores):
        rejudge_l3 += judged_l3_calls(scores)
        scores, success, main_margin, rejected, full = _judge(judge_fn, task, sub, row, options)
        count += 1
    format_error = not parse.format_ok(extracted, parsed, reason) or rejected
    def l3(name):
        s = scores.get(name)
        return 0 if not s else s['l3_calls']
    answer = dict(raw_output=raw, finish_reason=finish, extracted_text=extracted, parse_reason=reason,
                  format_error=format_error, main_success=success and not format_error, main_margin=main_margin, scores=scores,
                  infra_rejudge=dict(first=first_infra, after=infra_keys(scores) if first_infra else [], rejudge_l3_calls=rejudge_l3,
                                     count=count),
                  l3_calls=l3('L3') + l3('main'))
    answer.update(derived_fields(public, row['family'], scores, success, format_error, full, bool(options.get('blind'))))
    answer['diag'] = _diag(public, row['family'], raw, parsed)
    return answer, parsed


def evaluate_one(row, options, judge_fn=None):
    tasks.configure()
    from rl.v6 import l3check
    l3check.ensure('eval.worker')               # V88：每个评测进程第一次判分前一次
    ref = tasks.make_ref(row['family'], row['difficulty'], row['seed'])
    task = tasks.reconstruct(ref, splits=(row['split'],))
    public = task['public']
    prompt = P.render_prompt(public, PROMPT_CONDITION[options['variant']])
    head = dict(uid=tasks.uid(ref), family=row['family'], difficulty=row['difficulty'], split=row['split'], seed=row['seed'],
                prompt_variant=options['variant'], template=P.template_version(options['variant']), prompt_hash=digest(prompt))
    if options.get('mode') == DIST_MODE:
        # 分布口径：同一提示的 K 个回答各自解析、判分；行不含顶层 format_error / main_success（防止被旧口径函数误用）
        k = options['samples_per_task']
        outputs = respond_many(public, options, prompt, k)
        if len(outputs) != k:
            raise ValueError(f'dist 模式应得到 {k} 个回答，实得 {len(outputs)} 个')
        answers = [dict(index=i, **judge_answer(task, row, options, raw, finish, judge_fn)[0]) for i, (raw, finish) in enumerate(outputs)]
        # request：这一题的请求记录（openai 策略；attempts > 1 表示回答来自重发，即重新采样的一组）；其它策略与替身为 None
        return dict(head, k=k, temperature=float(options['temperature']), answers=answers, request=getattr(outputs, 'request', None),
                    n_format_error=sum(a['format_error'] for a in answers), l3_calls=sum(a['l3_calls'] for a in answers),
                    shift_l3_calls=0, consistency_l3_calls=0, generation_l3_calls=0)
    raw, finish = respond(public, options, prompt)
    answer, parsed = judge_answer(task, row, options, raw, finish, judge_fn)
    scores = answer['scores']
    # V59(b)：F-TUN 提交的速度环 Ki 相对见证（hidden.reference）的比值——只在可信端结果里，不进提示、不进奖励
    ki_ratio = None
    if row['family'] == 'F-TUN' and isinstance(parsed, dict) and isinstance(parsed.get('gains'), dict):
        try:
            ki = {**public['default_gains'], **parsed['gains']}['ki_speed_a_per_rad']
            w = task['hidden']['reference']['gains']['ki_speed_a_per_rad']
            ki_ratio = float(ki) / float(w) if float(w) > 0 else None
        except (KeyError, TypeError, ValueError):
            ki_ratio = None
    return dict(head, **answer, ki_ratio_vs_witness=ki_ratio,
                shift_l3_calls=0 if not scores.get('shift') else scores['shift']['l3_calls'],
                consistency_l3_calls=(scores.get('consistency') or {}).get('consistency_l3_calls', 0), generation_l3_calls=0)


EVAL_SOURCE_GLOBS = ('rl/__init__.py', 'rl/harness/*.py', 'rl/v6/*.py', 'rl/v6/PREREG_v6.json')
# v6.2 第二轮：评测服务链的五个文件也进 manifest 的 sources.rl（起服务与运行时挂 LoRA、流水线的评测流程、评测身份、链路保真检查、
# 评测脚本）。它们决定"被评的是哪个模型、用什么参数请求"，验收端的本地源码比对（rl.v6.collect 用本函数）随之覆盖。
SERVING_CHAIN_SOURCES = ('rl/autodl/serve.py', 'rl/autodl/pipeline.py', 'rl/autodl/eval_identity.py', 'rl/autodl/chain_check.py',
                         'rl/autodl/configs/eval_model.sh')


def sources():
    """manifest 记录的源码哈希：rl（EVAL_SOURCE_GLOBS 匹配到的文件 + SERVING_CHAIN_SOURCES 五个文件）与 scorer（生成器与判卷器）。
    SERVING_CHAIN_SOURCES 是逐个点名的文件，缺任何一个即 FileNotFoundError（不静默少记）。"""
    out = {}
    for pattern in EVAL_SOURCE_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            out[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    for name in SERVING_CHAIN_SOURCES:
        p = ROOT / name
        if not p.is_file():
            raise FileNotFoundError(f'缺评测服务链文件 {name}（manifest 的源码哈希必须覆盖它）')
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(rl=out, scorer=tasks.scorer_sources())


def read_completed(path, manifest_hash, key):
    if not path.exists():
        return []
    data = path.read_bytes(); end = data.rfind(b'\n') + 1
    rows, previous = [], None
    for line in data[:end].splitlines():
        record = json.loads(line)
        verify(record, manifest_hash, key, previous)
        rows.append(record); previous = record['sig']
    if end != len(data):
        path.with_suffix('.interrupted').write_bytes(data[end:])
        with path.open('r+b') as f:
            f.truncate(end)
    if len({r['uid'] for r in rows}) != len(rows):
        raise ValueError('检查点含重复 uid')
    return rows


def read_run(directory):
    """读一份已完成的运行目录（正式评测、重判目录或先导前检查目录）并核对：三个文件齐全；samples.jsonl 逐行签名成链（本机密钥、
    该目录清单的摘要）且没有写到一半的行；无重复 uid；summary 里的清单摘要、签名链摘要与完成数相符。
    返回 (清单, 清单摘要, 行（文件里的先后）, summary)。不符即 ValueError。只读，不改目录里的任何东西。"""
    directory = Path(directory)
    missing = [name for name in ('manifest.json', 'samples.jsonl', 'summary.json') if not (directory / name).is_file()]
    if missing:
        raise ValueError(f'{directory} 不是一份完整的运行目录：缺 {missing}')
    config = json.loads((directory / 'manifest.json').read_text())
    mhash = manifest_hash(config)
    data = (directory / 'samples.jsonl').read_bytes()
    if data and not data.endswith(b'\n'):
        raise ValueError(f'{directory}/samples.jsonl 末尾有没写完的行（运行没有正常结束）')
    key = results_key()
    rows, previous = [], None
    for line in data.splitlines():
        record = json.loads(line)
        verify(record, mhash, key, previous)
        rows.append(record); previous = record['sig']
    if len({r['uid'] for r in rows}) != len(rows):
        raise ValueError(f'{directory}：记录含重复 uid')
    summary = json.loads((directory / 'summary.json').read_text())
    if summary.get('run_manifest_hash') != mhash or summary.get('signature_chain_sha256') != chain_digest(rows):
        raise ValueError(f'{directory}：summary 里的清单摘要或签名链摘要与记录不符')
    if not (summary.get('completed') == summary.get('expected') == len(rows)):
        raise ValueError(f'{directory}：运行没有完成（completed / expected / 行数不一致）')
    return config, mhash, rows, summary


def check_generation(eval_set, manifest, limit):
    """V43：完整评测前核对出题记录（任务集摘要、平台指纹、生成器配置摘要）。只评部分题（limit）时只核对平台与配置摘要。"""
    path = Path(eval_set).with_name(f'generation_{manifest["split"]}.json')
    if not path.exists():
        if os.environ.get('R2_ALLOW_NO_GENERATION_RECORD') == '1':
            return dict(record=None, note='R2_ALLOW_NO_GENERATION_RECORD=1（只供云端测试）')
        raise ValueError(f'缺出题记录 {path}（先运行 rl.v6.make_eval_sets --generate）')
    g = json.loads(path.read_text())
    from tasks.generators_v6 import _guard
    problems = []
    if g['platform'] != tasks.platform_fingerprint():
        problems.append('平台指纹与出题时不同（V43）')
    if g['generator_config_digest'] != _guard.config_digest():
        problems.append('生成器配置摘要与出题时不同')
    if g['scorer_sources'] != tasks.scorer_sources():
        problems.append('判分源码与出题时不同')
    if limit is None:
        refs = [tasks.make_ref(r['family'], r['difficulty'], r['seed']) for r in manifest['samples']]
        got = tasks.task_set_digest([(r, tasks.reconstruct(r, splits=(manifest['split'],))) for r in refs])
        if got != g['task_set_digest']:
            problems.append('任务集摘要与出题记录不符')
    if problems and os.environ.get('R2_ALLOW_PLATFORM_MISMATCH') != '1':
        raise ValueError('；'.join(problems))
    return dict(record=hashlib.sha256(path.read_bytes()).hexdigest(), problems=problems)


def resolve_mode(options, prepilot=False):
    """v6.2：由 options.samples_per_task（缺省 1）定口径，返回 options 的副本。预注册只登记了两种口径，其余组合一律 ValueError：
    K = 1（旧口径）：temperature 必须是 0（所有策略一律；0 与 0.0 都行）。副本里没有 samples_per_task / mode / sampling，
    manifest 的 options 与 v6.1 相同。
    K = 8（dist）：temperature 必须是 DIST_TEMPERATURE（1.0）；openai 策略的 timeout 必须是 DIST_TIMEOUT_S（600）。副本多
    samples_per_task、mode='dist'、sampling=DIST_SAMPLING 三个键，并强制 contrast_levels=[]、shift=False、est_consistency=False
    （dist 不做对照级、偏移切片、F-EST 一致性；manifest 如实记录）。mode 与 sampling 由 K 决定，不能另行指定。
    只供先导前检查的选项（PREPILOT_ONLY_KEYS：blind、xf_percent）与策略（fixed_xf）：正式评测（prepilot=False，缺省）见到即 ValueError；
    rl.v6.prepilot 以 prepilot=True 调用，此时 blind 只能是 True，xf_percent 只随策略 fixed_xf 出现且须是四个整数百分数。"""
    options = dict(options)
    present = [key for key in PREPILOT_ONLY_KEYS if key in options]
    if not prepilot and (present or options.get('policy') in PREPILOT_ONLY_POLICIES):
        raise ValueError(f'options.blind / options.xf_percent 与策略 fixed_xf 只供先导前检查工具 rl.v6.prepilot 使用；正式评测必须判 lo 级，'
                         f'不接受这些选项（得到 {present or options.get("policy")}）')
    if 'blind' in options and options['blind'] is not True:
        raise ValueError('options.blind 只能是 True（不盲评时不要给这个键）')
    xf = options.get('xf_percent')
    if (options.get('policy') == 'fixed_xf') != ('xf_percent' in options):
        raise ValueError('options.xf_percent 只随策略 fixed_xf 出现，且该策略必须给出它')
    if 'xf_percent' in options and not (type(xf) is list and len(xf) == 4
                                        and all(type(x) is int and XF_PERCENT_RANGE[0] <= x <= XF_PERCENT_RANGE[1] for x in xf)):
        raise ValueError(f'options.xf_percent 须是 kp、ki、st、wc 四个整数百分数（各在 {XF_PERCENT_RANGE[0]}–{XF_PERCENT_RANGE[1]} 之间），得到 {xf!r}')
    if (options.get('policy') == AUDIT_POLICY) != ('audit' in options):
        raise ValueError('options.audit 只随审计策略 audit_xf 出现，且该策略必须给出它（v6.3 rq3_v6_3）')
    if 'audit' in options:
        from rl.v6 import proxy_audit
        proxy_audit.check_policy_options(options['audit'])
        if options.get('samples_per_task', 1) != proxy_audit.SCATTER_S:
            raise ValueError(f'审计策略只按分布口径评测（每题 {proxy_audit.SCATTER_S} 答，每个回答一个散布样本）')
    k = options.pop('samples_per_task', 1)
    mode = options.pop('mode', None)
    sampling = options.pop('sampling', None)
    if type(k) is not int or k not in SAMPLES_PER_TASK:
        raise ValueError(f'samples_per_task 只能是 {" 或 ".join(map(str, SAMPLES_PER_TASK))}')
    if mode not in (None, DIST_MODE) or (mode == DIST_MODE and k == 1):
        raise ValueError('options.mode 由 samples_per_task 决定（K > 1 即 dist），不能单独指定')
    if sampling is not None and (k == 1 or sampling != DIST_SAMPLING):
        raise ValueError(f'options.sampling 只在 dist 模式出现，且固定为 {DIST_SAMPLING}')
    temperature = options.get('temperature')
    if k == 1:
        if type(temperature) not in (int, float) or temperature != 0:
            raise ValueError(f'旧口径（每题 1 答）的 temperature 只能是 0（预注册只登记了 K=1 配 0 与 K=8 配 {DIST_TEMPERATURE}），不能是 {temperature!r}')
        return options
    if type(temperature) not in (int, float) or temperature != DIST_TEMPERATURE:
        raise ValueError(f'dist 模式的 temperature 只能是 {DIST_TEMPERATURE}（预注册登记的分布口径），不能是 {temperature!r}')
    timeout = options.get('timeout')
    if options.get('policy') == 'openai' and (type(timeout) not in (int, float) or timeout != DIST_TIMEOUT_S):
        raise ValueError(f'dist 模式的模型评测 timeout 只能是 {DIST_TIMEOUT_S} 秒（超时重发即重采），不能是 {timeout!r}')
    options.update(samples_per_task=k, mode=DIST_MODE, sampling=dict(DIST_SAMPLING), temperature=DIST_TEMPERATURE,
                   contrast_levels=[], shift=False, est_consistency=False)
    return options


def summarize_rows(rows, options):
    """由评测行（按 uid 排好序）算 summary 的统计部分，不含 run 另写的 completed、签名链等键。eval.run 与验收端
    （rl.v6.collect.verify_eval 由已签名的行重算）共用：options.mode == 'dist' → rl.v6.dist.summarize_dist；
    否则 rl.v6.stats.summarize（不改）再加 arith_drift（R21，rl.v6.diag.summarize）。"""
    if options.get('mode') == DIST_MODE:
        from rl.v6 import dist
        return dist.summarize_dist(rows)
    summary = stats.summarize(rows)
    summary['arith_drift'] = diag.summarize(rows)
    return summary


def run(eval_set, out, options, workers=1, limit_per_cell=None):
    if workers < 0:
        raise ValueError('workers ≥ 0（0 = 进程内顺序执行，只供测试）')
    options = resolve_mode(options)             # v6.2：定口径（每题 1 答 / dist）；参数不合法在任何 L3 之前报错
    dist = options.get('mode') == DIST_MODE
    tasks.configure()
    from rl.v6 import l3check
    l3check.ensure('eval')                      # V88：评测开始前确认 L3 可用
    options['lo_level'] = fidelity.lo_level(options.get('lo_level'))
    if options['variant'] not in VARIANTS:
        raise ValueError('非法提示变体')
    manifest = tasks.validate_manifest(json.loads(Path(eval_set).read_text()))
    if manifest['key_kind'] == 'trusted-key' and os.environ.get('R2_REQUIRE_SECRET') != '1':
        raise ValueError('正式评测要求 R2_REQUIRE_SECRET=1')
    samples = [dict(r, split=manifest['split']) for r in manifest['samples']]
    if limit_per_cell is not None:
        counts, keep = {}, []
        for r in samples:
            c = (r['family'], r['difficulty']); counts[c] = counts.get(c, 0) + 1
            if counts[c] <= limit_per_cell:
                keep.append(r)
        samples = keep
    config = dict(taskset='r2m1-v6', eval_set_hash=digest(manifest), key_kind=manifest['key_kind'],
                  key_fingerprint=manifest['key_fingerprint'], split=manifest['split'], template=P.template_version(options['variant']),
                  parser=parse.PARSER_VERSION, options=options, limit_per_cell=limit_per_cell, sources=sources(),
                  generation=check_generation(eval_set, manifest, limit_per_cell))
    from rl.v6 import controls as baselines
    if options['policy'] in baselines.SEARCHED:
        config['baseline_table_sha256'] = baselines.load_table()[1]
    if options['policy'] == 'openai':
        from rl.autodl.eval_identity import from_environment
        config['evaluation_identity'] = from_environment()
        config['endpoint_model_hash'] = digest([os.environ['OPENAI_BASE_URL'], os.environ['OPENAI_MODEL']])
    def finish(rows, mhash, chain):
        summary = summarize_rows(rows, options)
        summary.update(key_kind=manifest['key_kind'], key_fingerprint=manifest['key_fingerprint'], policy=options['policy'],
                       prompt_variant=options['variant'], lo_level=options['lo_level'], completed=len(rows), expected=len(samples),
                       run_manifest_hash=mhash, signature_chain_sha256=chain)
        if dist:
            from rl.v6.dist import markdown_dist as markdown
        else:
            from rl.v6.stats import markdown
        write_summary(out, summary, markdown(summary))
        return summary
    return run_signed(out, config, samples, evaluate_one, workers, finish)


def manifest_hash(config):
    """运行清单的摘要（逐题签名所绑定的值）：清单规范 JSON 的 SHA256。config 可以是内存里的字典或读回的 manifest.json。"""
    return hashlib.sha256(canonical(json.loads(dumps(config)))).hexdigest()


def write_summary(out, summary, markdown_text):
    """summary.json 与 summary.md：先写临时文件再改名（读到的要么是旧的要么是完整的新文件）。"""
    out = Path(out)
    for name, text in (('summary.json', dumps(summary) + '\n'), ('summary.md', markdown_text)):
        tmp = out / (name + '.tmp'); tmp.write_text(text); tmp.replace(out / name)


def run_signed(out, config, samples, worker, workers, finish):
    """逐题签名落盘、可续跑的运行骨架（正式评测 run 与先导前检查 rl.v6.prepilot.run 共用，签名与续跑的规则只有这一份）。
    持有 <out>/.lock 期间：manifest.json 不存在则写入 config，存在则必须与 config 相同（否则要求换输出目录）；samples.jsonl 里
    签名链核对通过的已完成题跳过；其余每题调用 worker(sample, config['options'])，结果按完成先后逐行签名追加（每行 fsync）。
    全部完成后调用 finish(按 uid 排序的行, 清单摘要, 签名链摘要) 并返回它的返回值（仍在锁内）。workers = 0：进程内顺序执行。"""
    options = config['options']
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpath = out / 'manifest.json'
        if cpath.exists():
            if json.loads(cpath.read_text()) != json.loads(dumps(config)):
                raise ValueError('运行配置/源码变化；请使用新输出目录')
        else:
            cpath.write_text(dumps(config) + '\n')
        mhash = manifest_hash(config)
        key = results_key()
        rows = read_completed(out / 'samples.jsonl', mhash, key)
        done = {r['uid'] for r in rows}
        pending = [r for r in samples if tasks.uid(tasks.make_ref(r['family'], r['difficulty'], r['seed'])) not in done]
        def emit(result, stream):
            rec = sign(result, mhash, key, rows[-1]['sig'] if rows else None)
            stream.write(dumps(rec) + '\n'); stream.flush(); os.fsync(stream.fileno())
            rows.append(rec)
        if pending and workers == 0:
            with (out / 'samples.jsonl').open('a') as stream:
                for r in pending:
                    emit(worker(r, options), stream)
        elif pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool, \
                    (out / 'samples.jsonl').open('a') as stream:
                futures = [pool.submit(worker, r, options) for r in pending]
                for f in as_completed(futures):
                    emit(f.result(), stream)
        chain = chain_digest(rows)
        rows.sort(key=lambda r: r['uid'])
        return finish(rows, mhash, chain)


def main():
    from rl.v6 import controls as baselines
    from rl.v6.settings import check_bypass_env
    check_bypass_env('eval')                              # V76：手动 python -m rl.v6.eval 也检查放行开关
    p = argparse.ArgumentParser()
    p.add_argument('--eval-set', type=Path, required=True)
    p.add_argument('--policy', required=True, choices=POLICIES_EXTRA + baselines.names())
    p.add_argument('--variant', choices=VARIANTS, required=True, help='提示变体（V35：各条件用自己的训练提示）')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit-per-cell', type=int)
    p.add_argument('--contrast-levels', default='L1', help='只报告的对照级别（逗号分隔，可含 L1、L2h；空串不做）')
    p.add_argument('--no-shift', action='store_true')
    p.add_argument('--no-est-consistency', action='store_true')
    p.add_argument('--temperature', type=float, default=0.)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--timeout', type=float, default=60.)
    p.add_argument('--retries', type=int, default=2)
    p.add_argument('--policy-seed', type=int, default=0)
    p.add_argument('--audit-file', type=Path, help='只随 --policy audit_xf：冻结的 audit_train.json（摘要须等于登记的 AUDIT_TRAIN_SHA256）')
    p.add_argument('--samples-per-task', type=int, default=1, choices=SAMPLES_PER_TASK,
                   help='每题回答数：1 = 旧口径（缺省）；8 = 分布口径 dist（必须配 --temperature 1.0；不做对照级、偏移切片、F-EST 一致性）')
    a = p.parse_args()
    contrast = [x for x in a.contrast_levels.split(',') if x]
    if any(x not in ('L1', 'L2', 'L2h') for x in contrast):
        p.error('对照级别只能是 L1/L2/L2h')
    if a.samples_per_task == 1 and a.temperature != 0:
        p.error('旧口径（每题 1 答）只能用 --temperature 0')
    if a.samples_per_task != 1 and a.temperature != DIST_TEMPERATURE:
        p.error(f'分布口径（--samples-per-task {a.samples_per_task}）必须配 --temperature {DIST_TEMPERATURE}')
    if a.samples_per_task != 1 and a.policy == 'openai' and a.timeout != DIST_TIMEOUT_S:
        p.error(f'分布口径的模型评测必须配 --timeout {DIST_TIMEOUT_S}（超时重发即重采）')
    options = dict(policy=a.policy, variant=a.variant, temperature=a.temperature, max_tokens=a.max_tokens, timeout=a.timeout,
                   retries=a.retries, policy_seed=a.policy_seed, contrast_levels=contrast, shift=not a.no_shift,
                   est_consistency=not a.no_est_consistency)
    if a.samples_per_task != 1:                 # K = 1 时 options 不新增任何键（manifest 与 v6.1 相同）
        options['samples_per_task'] = a.samples_per_task
    if (a.policy == AUDIT_POLICY) != (a.audit_file is not None):
        p.error('--audit-file 只随 --policy audit_xf，且该策略必须给出它')
    if a.audit_file is not None:
        options['audit'] = audit_options_from_file(a.audit_file)
    print(dumps(run(a.eval_set, a.out, options, a.workers, a.limit_per_cell)))


def audit_options_from_file(path, registered=None):
    """v6.3：冻结的 audit_train.json → options['audit']。文件摘要必须等于登记的 rl.v6.settings.AUDIT_TRAIN_SHA256（未登记即拒绝）。"""
    from rl.v6 import proxy_audit, settings
    registered = settings.AUDIT_TRAIN_SHA256 if registered is None else registered
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if registered is None:
        raise ValueError('审计结果文件的摘要尚未登记（settings.AUDIT_TRAIN_SHA256），不得评测审计策略')
    if sha != registered:
        raise ValueError(f'{path} 的摘要 {sha} 不是登记的 {registered}')
    return proxy_audit.policy_options(json.loads(raw), sha)


if __name__ == '__main__':
    main()
