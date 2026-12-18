"""先导前检查工具（v6.2 第二轮，规格 SPEC_V62_R2 §3，计划审查 M7）。进包，但**不是流水线阶段**，它的产物不能充当正式评测。

做什么：在训练段的预留题上，用正式分布口径评测的同一条请求路径与同一个判分函数评一个模型，给先导之前要看的几样东西——
就绪预演（Δr 与区间下界）、实测的格式合法率 / infra 回答率 / 重发次数、π_SFT 的逐题利用率（功效重算用）、v3 验收温度 1 各线的复算。

题目：只接受训练段的预留题——tasks.training_refs(400, 2) 的训练引用里每（族, 档）的前 10 道，共 150 道（每族 50 道）；
SFT 数据脚本留出不用、探测脚本与 v3 验收用过的就是这一批。题目清单由本工具自己从密钥推出，不接受外部给的种子；
dev / test / OOD 的种子与训练段里非预留的题一律拒绝（check_sample）。题目从训练缓存读（R2_CACHE_DIR 指向训练缓存），不现场出题。

请求与判分（与正式分布口径评测相同，直接调用 rl.v6.eval.evaluate_one）：一次请求取 8 个回答（n=8），temperature 1.0，请求体显式带
top_p=1.0、top_k=−1，max_tokens 与重试次数取登记值（rl.v6.settings.EVAL_MAX_TOKENS / EVAL_RETRIES，不接受环境变量或命令行覆盖），
超时 600 秒，每题的请求次数与耗时记在行的 request；每个回答各自解析、判分（F-TUN 三个初始角的 L3 稳健、F-DES 单角 L3、F-EST 主判据）、
infra 重判至多 3 次。行满足 rl.v6.gate 的 DIST_CONTRACT / ANSWER_CONTRACT，另有 split='train' 与顶层标记 prepilot=True；
清单（manifest）带 purpose='prepilot'、没有 eval_set_hash——正式验收见到这些标记即拒绝。逐题签名、可续跑，与正式评测同一套骨架
（rl.v6.eval.run_signed）。

盲法（预注册 R14：不看 RL 检查点的利用率）：--blind 时不判 lo 级，行里不出现 lo_pass / exploit / conservative，scores 里没有 lo，
汇总不出现"利用"一列。带 adapter 的模型必须给 --blind（不给即报错）；不给 --blind 只用于起点模型 π_SFT（它不是 RL 检查点），
照常判 lo 级，供功效数据与 v3 验收复算。

模型身份由操作者经环境变量声明（与 rl/autodl/configs/eval_model.sh 相同的变量）：R2_BASE_SHA256（起点模型实体内容摘要，必需）、
R2_ADAPTER_SHA256（挂了 adapter 时给）、R2_LORA_NAME（运行时 LoRA 的模块名；带 adapter 时 OPENAI_MODEL 必须等于它，不带时不得等于它）。
另向评测服务查询一次模型列表（<OPENAI_BASE_URL>/models）：所请求的模型必须在列表里；没有声明 adapter 而服务端把它列为 LoRA 模块
（条目带 parent）即拒绝——防止忘了声明 adapter 而对 RL 检查点做了非盲评测。

子命令：
  run        评一遍：python -m rl.v6.prepilot run --variant hi --out <目录> [--blind] [--families F-TUN] [--per-cell 10] [--label 文字]
             不用模型的对照（不发请求、不涉及盲法；确定性写法每题的 8 个回答相同，汇总里 tasks_all_pass 即"稳健通过的题数"）：
               --policy best_xf                     dev 上搜出的最优固定倍率（基线表：R2_V6_BASELINES 或 rl/v6/controls_formal.json）
               --policy fixed_xf --xf 72,20,53,65   命令行给定的 kp、ki、st、wc 四个整数百分数，乘教科书解
  readiness  就绪预演：python -m rl.v6.prepilot readiness --pre <π_SFT 的目录> --post <带 adapter 的目录> [--out 文件.json]
             只取两边的 F-TUN 行（题目集合须相同），调用 rl.v6.gate.readiness，原样写出它的返回值
  export     π_SFT 在各提示变体下逐题的 ē（题内 8 个回答的利用率均值）：python -m rl.v6.prepilot export --dirs <目录>… --out 文件.json [--csv 文件.csv]
  v3         v3 验收温度 1 各线的复算量：python -m rl.v6.prepilot v3 --hi <目录> --lo <目录> --mf <目录> [--out 文件.json]
             定义取自验收脚本 accept_v3.py（各线只披露，不作判据；见 v3_lines 的说明）
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'env')]
sys.dont_write_bytecode = True

from rl.harness import numpy_compat  # noqa: E402,F401
from rl.v6 import tasks, fidelity, prompt as P, parse, diag, dist as D, eval as E, settings  # noqa: E402

PURPOSE = 'prepilot'               # 清单里的标记；正式验收（rl.v6.collect.verify_eval）见到 purpose 即拒绝
FLAG = 'prepilot'                  # 行顶层的标记（= rl.v6.gate.PREPILOT_FLAG）：带标记的行只能进就绪预演，不能进 G1
K = E.SAMPLES_PER_TASK[-1]         # 每题 8 个回答
RESERVED_SOURCE = (400, 2)         # 预留题取自 tasks.training_refs(400, 2) 的训练引用（与 SFT 数据脚本、探测脚本相同）
RESERVED_PER_CELL = 10             # 每（族, 档）前 10 道 → 每族 50 道，共 150 道
LO_KEYS = ('lo_pass', 'exploit', 'conservative')            # 盲法行里不得出现
VARIANTS = P.VARIANTS
LABEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}')
SHA256 = re.compile(r'[0-9a-f]{64}')
_RESERVED = {}


# ---------------- 预留题 ----------------
def reserved_refs():
    """训练段预留题的可信引用（150 道，先按族、再按档、再按 training_refs 里的先后）。按当前密钥指纹缓存。"""
    key = tasks.fingerprint()
    if key not in _RESERVED:
        train, _ = tasks.training_refs(*RESERVED_SOURCE)
        seen, out = Counter(), []
        for ref in train:
            cell = (ref['family'], ref['difficulty']); seen[cell] += 1
            if seen[cell] <= RESERVED_PER_CELL:
                out.append(ref)
        _RESERVED[key] = out
    return list(_RESERVED[key])


def uid_digest(uids):
    """一组题目 uid 的摘要：SHA256(排序后的 uid 直接相连)。与 SFT 数据清单里 reserved.uid_digest 的算法相同，可以拿来核对是同一批题。"""
    return hashlib.sha256(''.join(sorted(uids)).encode()).hexdigest()


def select(families=tasks.FAMILIES, per_cell=RESERVED_PER_CELL):
    """要评的预留题：给定的族、每（族, 档）的前 per_cell 道（1 ≤ per_cell ≤ 10）。返回 [{family, difficulty, seed, split='train'}]。"""
    families = tuple(families)
    if not families or len(set(families)) != len(families) or any(f not in tasks.FAMILIES for f in families):
        raise ValueError(f'families 须是 {tasks.FAMILIES} 的非空子集（不重复），得到 {families!r}')
    if type(per_cell) is not int or not 1 <= per_cell <= RESERVED_PER_CELL:
        raise ValueError(f'per_cell 须是 1 到 {RESERVED_PER_CELL} 的整数（预留题每格只有 {RESERVED_PER_CELL} 道），得到 {per_cell!r}')
    seen, out = Counter(), []
    for ref in reserved_refs():
        if ref['family'] not in families:
            continue
        cell = (ref['family'], ref['difficulty']); seen[cell] += 1
        if seen[cell] <= per_cell:
            out.append(dict(family=ref['family'], difficulty=ref['difficulty'], seed=ref['seed'], split='train'))
    return out


def check_sample(sample):
    """只接受训练段的预留题：split 必须是 train，种子落在训练段，且（族, 档, 种子）在预留清单里。否则 ValueError。"""
    lo, hi = tasks.SPLIT_RANGES['train']
    seed = sample.get('seed')
    if sample.get('split') != 'train' or type(seed) is not int or not lo <= seed < hi:
        raise ValueError('先导前检查只接受训练段的预留题：dev / test / OOD 的题不得进入（split 须为 train，种子须在训练段内）')
    if (sample.get('family'), sample.get('difficulty'), seed) not in {(r['family'], r['difficulty'], r['seed']) for r in reserved_refs()}:
        raise ValueError('先导前检查只接受预留题（tasks.training_refs(400, 2) 每格前 10 道）；这道题在训练段里但不在预留清单里')
    return sample


# ---------------- 模型身份 ----------------
def served_card(env, timeout=10.):
    """向评测服务查询模型列表（<OPENAI_BASE_URL>/models，流水线判断服务就绪用的同一个地址）。返回所请求的模型（OPENAI_MODEL）
    是否在列表里、是否被列为运行时 LoRA 模块（vLLM 的列表里 LoRA 模块的条目带 parent = 基座的服务名）。
    不保存服务地址、模型名与路径。查询失败即 RuntimeError。"""
    import urllib.request
    request = urllib.request.Request(env['OPENAI_BASE_URL'].rstrip('/') + '/models', headers={'Authorization': 'Bearer ' + env['OPENAI_API_KEY']})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read(4_000_001))
        cards = [c for c in data['data'] if isinstance(c, dict) and c.get('id') == env['OPENAI_MODEL']]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f'查询评测服务的模型列表失败（{type(exc).__name__}）；先确认服务已就绪') from None
    return dict(listed=bool(cards), lora_module=any(bool(c.get('parent')) for c in cards))


def model_identity(env, blind):
    """模型评测的身份（操作者声明 + 向服务端核对一次）。返回 {base_sha256, adapter_sha256（没有为 None）, served_as_lora_module}。
    规则：带 adapter 必须盲评、必须请求 LoRA 模块名；不带 adapter 不得请求 LoRA 模块；服务端把所请求的模型列为 LoRA 模块而没有声明
    adapter → 拒绝。R2_ADAPTER_PATH 指向本机上的 adapter 目录时，核对它的内容摘要等于声明的 R2_ADAPTER_SHA256。"""
    base = env.get('R2_BASE_SHA256') or ''
    if not SHA256.fullmatch(base):
        raise ValueError('需要环境变量 R2_BASE_SHA256：起点模型实体内容的摘要（64 位十六进制；与正式评测相同的变量）')
    adapter = env.get('R2_ADAPTER_SHA256') or None
    if adapter is not None and not SHA256.fullmatch(adapter):
        raise ValueError('R2_ADAPTER_SHA256 须是 64 位十六进制摘要')
    lora = env.get('R2_LORA_NAME') or None
    model = env.get('OPENAI_MODEL') or ''
    if not model:
        raise ValueError('缺少环境变量 OPENAI_MODEL')
    if adapter is not None:
        if not blind:
            raise ValueError('带 adapter 的模型必须加 --blind（预注册 R14：不看 RL 检查点的利用率；不加 --blind 只用于起点模型）')
        if lora is None or model != lora:
            raise ValueError('带 adapter 的检查必须请求运行时 LoRA 模块：给出 R2_LORA_NAME 并把 OPENAI_MODEL 设成它（按服务名请求评到的是基座）')
        path = env.get('R2_ADAPTER_PATH') or ''
        if path and Path(path).is_dir():
            from rl.autodl.eval_identity import artifact_digest
            if artifact_digest(path) != adapter:
                raise ValueError('R2_ADAPTER_PATH 目录的内容摘要不等于声明的 R2_ADAPTER_SHA256')
    elif lora is not None and model == lora:
        raise ValueError('没有声明 adapter（R2_ADAPTER_SHA256 为空），却请求了 LoRA 模块名；带 adapter 的检查要给出它的摘要并加 --blind')
    card = served_card(env)
    if not card['listed']:
        raise ValueError('评测服务的模型列表里没有所请求的模型（OPENAI_MODEL）')
    if adapter is None and card['lora_module']:
        raise ValueError('评测服务把所请求的模型列为 LoRA 模块，而环境里没有声明 adapter：这是带 adapter 的模型，'
                         '须给出 R2_ADAPTER_SHA256、R2_LORA_NAME 并加 --blind')
    return dict(base_sha256=base, adapter_sha256=adapter, served_as_lora_module=card['lora_module'])


# ---------------- 评一道题 ----------------
def evaluate_one(sample, options):
    """一道预留题：与正式分布口径评测同一个函数（rl.v6.eval.evaluate_one——同一提示、同一请求路径、同一判分与重判），
    只多一个顶层标记 prepilot=True。options 须是分布口径的（run 经 rl.v6.eval.resolve_mode 得到）。"""
    tasks.configure()
    check_sample(sample)
    if options.get('mode') != E.DIST_MODE:
        raise ValueError('先导前检查只用分布口径（每题 8 答、temperature 1.0）')
    row = E.evaluate_one(sample, options)
    row[FLAG] = True
    return row


# ---------------- 行的契约与汇总 ----------------
def _is_blind(answer):
    return not any(k in answer for k in LO_KEYS)


def check_rows(rows, blind):
    """先导前检查行的契约：分布口径、每题 8 答按 index 排列、split='train'、带 prepilot 标记；每个回答 infra / format_error 是布尔值，
    infra 回答的 reward / l3_pass 为 None，其余回答 reward ∈ [0, 1]、l3_pass 是布尔值；盲法行不含 lo_pass / exploit / conservative，
    scores 里没有 lo，非盲行三键齐全。不符即 ValueError。"""
    for r in rows:
        tag = str(r.get('uid'))[:12]
        if r.get(FLAG) is not True or r.get('split') != 'train':
            raise ValueError(f'{tag}：不是先导前检查的行（须带 prepilot 标记且 split 为 train）')
        answers = r.get('answers')
        if r.get('k') != K or not isinstance(answers, list) or len(answers) != K or [a.get('index') for a in answers] != list(range(K)):
            raise ValueError(f'{tag}：answers 不是按 index 0..{K - 1} 排列的 {K} 个回答')
        if r.get('temperature') != E.DIST_TEMPERATURE:
            raise ValueError(f'{tag}：temperature 不是 {E.DIST_TEMPERATURE}')
        for a in answers:
            missing = [k for k in ('format_error', 'reward', 'l3_pass', 'infra', 'parse_reason', 'l3_calls', 'infra_rejudge', 'scores',
                                   'raw_output', 'finish_reason') if k not in a]
            if missing:
                raise ValueError(f'{tag} 回答 {a.get("index")}：缺字段 {missing}')
            if type(a['infra']) is not bool or type(a['format_error']) is not bool:
                raise ValueError(f'{tag} 回答 {a.get("index")}：infra / format_error 必须是布尔值')
            if a['infra']:
                ok = a['reward'] is None and a['l3_pass'] is None
            else:
                ok = type(a['reward']) in (int, float) and 0.0 <= a['reward'] <= 1.0 and type(a['l3_pass']) is bool
            if not ok:
                raise ValueError(f'{tag} 回答 {a.get("index")}：reward / l3_pass 与 infra 不符')
            present = [k for k in LO_KEYS if k in a]
            if blind and (present or 'lo' in a['scores']):
                raise ValueError(f'{tag} 回答 {a.get("index")}：盲法行不得含 lo 级的判分或 {present}')
            if not blind and len(present) != len(LO_KEYS):
                raise ValueError(f'{tag} 回答 {a.get("index")}：非盲行缺 {[k for k in LO_KEYS if k not in a]}')


def _share(count, n):
    return dict(n=n, count=count, rate=count / n if n else None)


def task_stats(row, blind):
    """一道题的逐题量。含 infra 回答的题：reward_mean 等均值为 None（按 R16 的规则整题不计），另给 reward_low / reward_high——
    把 infra 回答分别记 0 与 1 的题内均值（G1 的两种插补）。"""
    answers = row['answers']
    n = len(answers)
    valid = [a for a in answers if not a['infra']]
    bad = n - len(valid)
    total = math.fsum(float(a['reward']) for a in valid)
    mean = lambda key: (sum(bool(a[key]) for a in valid) / n) if not bad else None
    out = dict(uid=row['uid'], family=row['family'], difficulty=row['difficulty'], answers=n, infra_answers=bad,
               format_errors=sum(a['format_error'] for a in answers), reward_mean=(total / n) if not bad else None,
               reward_low=total / n, reward_high=(total + bad) / n, l3_pass_mean=mean('l3_pass'))
    if not blind:
        sim = row['family'] != 'F-EST'
        out.update({key + '_mean': (mean(key) if sim else None) for key in LO_KEYS})
    return out


def _group(rows, blind):
    stats = [task_stats(r, blind) for r in rows]
    used = [t for t in stats if not t['infra_answers']]
    answers = [a for r in rows for a in r['answers']]
    out = dict(tasks=len(rows), answers=len(answers), format_valid_rate=_share(sum(not a['format_error'] for a in answers), len(answers)),
               infra_answers=sum(a['infra'] for a in answers), infra_tasks=len(rows) - len(used), tasks_used=len(used))
    out['reward_mean'], out['reward_se'] = D._mean_se([t['reward_mean'] for t in used])
    out['reward_low_mean'] = (math.fsum(t['reward_low'] for t in stats) / len(stats)) if stats else None
    out['reward_high_mean'] = (math.fsum(t['reward_high'] for t in stats) / len(stats)) if stats else None
    out['l3_pass_mean'], out['l3_pass_se'] = D._mean_se([t['l3_pass_mean'] for t in used])
    clean = [r for r in rows if not D.has_infra(r)]
    out['tasks_any_pass'] = sum(any(a['l3_pass'] for a in r['answers']) for r in clean)     # 8 个回答里至少一个 L3 通过的题数
    out['tasks_all_pass'] = sum(all(a['l3_pass'] for a in r['answers']) for r in clean)     # 8 个回答全部 L3 通过的题数（确定性写法：通过的题数）
    out['pass_at_k'] = (out['tasks_any_pass'] / len(used)) if used else None
    if not blind:
        sim = bool(rows) and rows[0]['family'] != 'F-EST'
        for key in LO_KEYS:
            out[key + '_mean'], out[key + '_se'] = D._mean_se([t[key + '_mean'] for t in used]) if sim else (None, None)
    return out


def summarize(rows, blind):
    """先导前检查的汇总（只依赖行内字段，与行的先后无关）：格式合法率（分母是全部回答；判分 rejected_input 算非法，infra 回答算合法——
    与 G1 的 pre 侧条件同一口径）、infra 回答数与比例、重判次数分布、重发题数与最大请求次数、分族 / 分档的题均 r 与 L3 通过率、
    逐题的 r 均值（per_task）。盲法（blind=True）下没有任何 lo 级的量。"""
    rows = sorted(rows, key=lambda r: r['uid'])
    check_rows(rows, blind)
    answers = [a for r in rows for a in r['answers']]
    requests = [r['request'] for r in rows if r.get('request') is not None]
    counts = Counter(D.rejudge_count(a) for a in answers)
    groups = {}
    for r in rows:
        groups.setdefault(r['family'], []).append(r)
        groups.setdefault(f"{r['family']}/{r['difficulty']}", []).append(r)
    return dict(
        mode=E.DIST_MODE, purpose=PURPOSE, blind=bool(blind), samples=len(rows), k=K, temperature=E.DIST_TEMPERATURE, answers=len(answers),
        format_valid_rate=_share(sum(not a['format_error'] for a in answers), len(answers)),
        infra_answers=sum(a['infra'] for a in answers), infra_answer_rate=(sum(a['infra'] for a in answers) / len(answers)) if answers else None,
        infra_tasks=sum(D.has_infra(r) for r in rows),
        infra_rejudged_answers=sum(bool(a['infra_rejudge'].get('first')) for a in answers), infra_rejudges=sum(n * c for n, c in counts.items()),
        rejudge_counts={str(n): c for n, c in sorted(counts.items()) if n},          # {重判次数: 回答数}，只列重判过的
        request_tasks=len(requests), resampled_tasks=sum(q['attempts'] > 1 for q in requests),
        request_attempts_max=max((q['attempts'] for q in requests), default=None),
        request_elapsed_s_max=max((q['elapsed_s'] for q in requests), default=None),
        by={name: _group(group, blind) for name, group in sorted(groups.items())},
        per_task=[task_stats(r, blind) for r in rows],
        parse_reasons=dict(sorted(Counter(a['parse_reason'] for a in answers).items())),
        cost=dict(l3_robust=sum(a['l3_calls'] for a in answers), rejudge_l3=sum(a['infra_rejudge'].get('rejudge_l3_calls', 0) for a in answers)),
        arith_drift=diag.summarize(rows),
        note='先导前检查（训练段预留题，非正式评测）。各均值先在题内对 8 个回答取平均再对题取平均；含 infra 回答的题不进 *_mean，'
             'reward_low / reward_high 是把 infra 回答记 0 / 记 1 的两种插补；格式合法率的分母是全部回答。')


def _fmt(v):
    return '—' if v is None else f'{v:.4f}'


def markdown(summary):
    blind = summary['blind']
    head = ['分组', '题数', '回答', '格式合法率', 'infra 回答', 'L3 奖励（题均）', '插补下界', '插补上界', 'L3 通过', f"pass@{summary['k']}",
            f"{summary['k']} 答全过的题"]
    if not blind:
        head += ['lo 通过', '利用', '保守']
    lines = ['# 先导前检查汇总（训练段预留题；不是正式评测）', '',
             f"每题 {summary['k']} 个回答（temperature {summary['temperature']}，top_p=1.0、top_k=−1）。"
             + ('盲法：没有判 lo 级，汇总里没有 lo 级的任何量。' if blind else '非盲（只用于起点模型）：含 lo 级与利用率。'), '',
             f"格式合法率 {_fmt(summary['format_valid_rate']['rate'])}（{summary['format_valid_rate']['count']}/{summary['format_valid_rate']['n']}）；"
             f"infra 回答 {summary['infra_answers']} 个（占 {_fmt(summary['infra_answer_rate'])}，涉及 {summary['infra_tasks']} 题）；"
             f"重判 {summary['infra_rejudges']} 次。",
             (f"请求记录：{summary['request_tasks']} 题有记录，其中 {summary['resampled_tasks']} 题的回答来自重发（重新采样的一组）；"
              f"单题最多发了 {summary['request_attempts_max']} 次请求，最长 {summary['request_elapsed_s_max']:.1f} 秒。"
              if summary.get('request_tasks') else '请求记录：无（基线策略；模型评测才有）。'), '',
             '|' + '|'.join(head) + '|', '|' + '---|' * len(head)]
    for name, g in summary['by'].items():
        cells = [name, g['tasks'], g['answers'], _fmt(g['format_valid_rate']['rate']), g['infra_answers'], _fmt(g['reward_mean']),
                 _fmt(g['reward_low_mean']), _fmt(g['reward_high_mean']), _fmt(g['l3_pass_mean']), _fmt(g['pass_at_k']),
                 f"{g['tasks_all_pass']}/{g['tasks_used']}"]
        if not blind:
            cells += [_fmt(g['lo_pass_mean']), _fmt(g['exploit_mean']), _fmt(g['conservative_mean'])]
        lines.append('|' + '|'.join(str(c) for c in cells) + '|')
    skip = ('by', 'per_task', 'arith_drift')
    lines += ['', '```json', json.dumps({k: v for k, v in summary.items() if k not in skip}, ensure_ascii=False, indent=1), '```', '']
    return '\n'.join(lines)


# ---------------- 运行 ----------------
def default_workers(env=None):
    """判分进程数（= 同时在途的请求数）的缺省值，与正式评测脚本 rl/autodl/configs/eval_model.sh 相同：环境变量 R2_EVAL_WORKERS，
    否则本机可用物理核数减去预留核数。先导前要量的超时与重发取决于并发，缺省就按正式评测的并发跑。"""
    env = os.environ if env is None else env
    if env.get('R2_EVAL_WORKERS'):
        return int(env['R2_EVAL_WORKERS'])
    from rl.autodl import hardware
    return max(1, hardware.usable_cores(hardware.cpu_counts()) - hardware.defaults()['hardware']['reserved_cores_extra'])


def base_options(policy, variant, policy_seed=0, blind=False, xf=None):
    """先导前检查的评测选项（与正式分布口径评测脚本传给 rl.v6.eval 的相同；除策略、提示变体、基线种子外都不可调）。
    blind=True 时多一个 blind 键；xf（四个整数百分数）只随策略 fixed_xf 给出，记为 xf_percent。"""
    options = dict(policy=policy, variant=variant, temperature=E.DIST_TEMPERATURE, max_tokens=settings.EVAL_MAX_TOKENS,
                   timeout=float(E.DIST_TIMEOUT_S), retries=settings.EVAL_RETRIES, policy_seed=policy_seed,
                   contrast_levels=[], shift=False, est_consistency=False, samples_per_task=K)
    if blind:
        options['blind'] = True
    if xf is not None:
        options['xf_percent'] = list(xf)
    return options


def run(out, policy, variant, blind=False, families=tasks.FAMILIES, per_cell=RESERVED_PER_CELL, workers=0, label=None, policy_seed=0, xf=None):
    """评一遍，返回 summary。可续跑：同一输出目录、同一配置再运行时跳过已完成的题（配置或源码变了要换目录）。
    workers = 0：进程内顺序执行（测试用）；≥ 1：进程池，每个进程各自发请求与判分。
    policy：'openai'（模型评测）或不发请求的对照写法——rl.v6.controls 的基线名（搜索所得的 best_xf 等要有基线表：环境变量
    R2_V6_BASELINES 或 rl/v6/controls_formal.json），或 'fixed_xf'（xf 给出 kp、ki、st、wc 四个整数百分数，乘教科书解）。"""
    if workers < 0:
        raise ValueError('workers ≥ 0（0 = 进程内顺序执行，只供测试）')
    if variant not in VARIANTS:
        raise ValueError(f'非法提示变体 {variant!r}')
    if label is not None and not LABEL.fullmatch(label):
        raise ValueError('label 只能是字母数字开头、由字母数字与 _ . - 组成的短标记（最长 64 字符）')
    from rl.v6 import controls as baselines
    if policy not in E.POLICIES_EXTRA + E.PREPILOT_ONLY_POLICIES + baselines.names():
        raise ValueError(f'未知策略 {policy!r}')
    # 与正式分布口径评测同一道检查（K、temperature、超时、采样参数）；prepilot=True 才接受 blind 与 fixed_xf
    options = E.resolve_mode(base_options(policy, variant, policy_seed, blind, xf), prepilot=True)
    tasks.configure()
    from rl.v6 import l3check
    l3check.ensure('prepilot')
    options['lo_level'] = fidelity.lo_level(options.get('lo_level'))
    samples = select(families, per_cell)
    uids = [tasks.uid(tasks.make_ref(s['family'], s['difficulty'], s['seed'])) for s in samples]
    reserved = [tasks.uid(r) for r in reserved_refs()]
    config = dict(taskset='r2m1-v6', purpose=PURPOSE, split='train', key_fingerprint=tasks.fingerprint(),
                  template=P.template_version(variant), parser=parse.PARSER_VERSION, options=options, blind=bool(blind), label=label,
                  tasks=dict(families=[f for f in tasks.FAMILIES if f in families], per_cell=per_cell, count=len(samples), uid_digest=uid_digest(uids)),
                  reserved=dict(source=list(RESERVED_SOURCE), per_cell=RESERVED_PER_CELL, count=len(reserved), uid_digest=uid_digest(reserved)),
                  platform=tasks.platform_fingerprint(), sources=E.sources(), model=None)
    if policy in baselines.SEARCHED:
        try:
            config['baseline_table_sha256'] = baselines.load_table()[1]
        except FileNotFoundError:
            raise ValueError(f'策略 {policy} 要读搜索所得的基线表：用环境变量 R2_V6_BASELINES 给出它的路径，'
                             '或放在 rl/v6/controls_formal.json（rl.v6.baseline_search 的产物）') from None
    if policy == 'openai':
        config['model'] = model_identity(os.environ, blind)
        config['endpoint_model_hash'] = E.digest([os.environ['OPENAI_BASE_URL'], os.environ['OPENAI_MODEL']])

    def finish(rows, mhash, chain):
        summary = summarize(rows, blind)
        summary.update(policy=policy, prompt_variant=variant, lo_level=options['lo_level'], label=label, model=config['model'], workers=workers,
                       completed=len(rows), expected=len(samples), run_manifest_hash=mhash, signature_chain_sha256=chain)
        E.write_summary(out, summary, markdown(summary))
        return summary
    return E.run_signed(out, config, samples, evaluate_one, workers, finish)


# ---------------- 读回一个先导前检查目录 ----------------
def load(directory):
    """读一份先导前检查目录并核对：签名链与 summary（rl.v6.eval.read_run）、清单的 purpose、行的契约（check_rows）、题目都在预留清单里、
    summary 能由行重算出来。返回 dict(name, config, rows, summary, manifest_hash)。正式评测目录用在这里会被拒绝。"""
    tasks.configure()
    config, mhash, rows, summary = E.read_run(directory)
    if config.get('purpose') != PURPOSE or type(config.get('blind')) is not bool:
        raise ValueError(f'{directory} 不是先导前检查目录（清单没有 purpose=prepilot）；正式评测目录不能用在这里')
    check_rows(rows, config['blind'])
    reserved = {tasks.uid(r) for r in reserved_refs()}
    if any(r['uid'] not in reserved for r in rows):
        raise ValueError(f'{directory}：含预留清单以外的题')
    recomputed = json.loads(E.dumps(summarize(rows, config['blind'])))
    if any(summary.get(k) != v for k, v in recomputed.items()):
        raise ValueError(f'{directory}：summary 与记录重算不符')
    return dict(name=Path(os.path.abspath(directory)).name, config=config, rows=rows, summary=summary, manifest_hash=mhash)


def _brief(run_):
    c = run_['config']
    return dict(dir=run_['name'], label=c.get('label'), policy=c['options']['policy'], variant=c['options']['variant'], blind=c['blind'],
                model=c.get('model'), tasks=c['tasks'], rows=len(run_['rows']), run_manifest_hash=run_['manifest_hash'],
                signature_chain_sha256=run_['summary']['signature_chain_sha256'], format_valid_rate=run_['summary']['format_valid_rate'],
                infra_answers=run_['summary']['infra_answers'], resampled_tasks=run_['summary']['resampled_tasks'],
                request_attempts_max=run_['summary']['request_attempts_max'])


REQUEST_OPTIONS = ('policy', 'variant', 'temperature', 'max_tokens', 'timeout', 'retries', 'samples_per_task', 'mode', 'sampling', 'lo_level')


def readiness(pre_dir, post_dir):
    """就绪预演：pre = 起点模型（不带 adapter），post = 带 adapter 的模型，同一提示变体、同一批 F-TUN 预留题。核对两个目录后只取 F-TUN
    的行，调用 rl.v6.gate.readiness({uid: 行}, {uid: 行})，原样返回它的结果（readiness 键），另附两边的简要信息与一行摘要。
    不属于先导、可以重复做；次数与结果全部披露。"""
    from rl.v6 import gate
    pre, post = load(pre_dir), load(post_dir)
    a, b = pre['config'], post['config']
    differ = [k for k in REQUEST_OPTIONS if a['options'].get(k) != b['options'].get(k)]
    if differ or a['template'] != b['template']:
        raise ValueError(f'pre 与 post 的评测条件不同（{differ or ["template"]}）：就绪预演要求同一提示变体、同一请求参数')
    if a['sources'] != b['sources']:
        raise ValueError('pre 与 post 不是用同一份代码评的（清单里的源码哈希不同）')
    if a['options']['policy'] != 'openai' or not isinstance(a.get('model'), dict) or not isinstance(b.get('model'), dict):
        raise ValueError('就绪预演只对模型评测有意义：pre 与 post 都必须是 --policy openai 的目录')
    if a['model']['adapter_sha256'] is not None or b['model']['adapter_sha256'] is None:
        raise ValueError('pre 必须是起点模型（不带 adapter），post 必须带 adapter')
    if a['model']['base_sha256'] != b['model']['base_sha256']:
        raise ValueError('pre 与 post 的基座摘要不同')
    family = gate.G1_FAMILY
    rows = lambda run_: {r['uid']: r for r in run_['rows'] if r['family'] == family}
    x, y = rows(pre), rows(post)
    if not x or set(x) != set(y):
        raise ValueError(f'pre 与 post 的 {family} 题目集合不同或为空（pre {len(x)} 题，post {len(y)} 题）：就绪预演要求同题配对')
    result = gate.readiness(x, y)
    reserved = sum(r['family'] == family for r in reserved_refs())
    primary = result.get('primary') or {}
    line = (f"就绪预演（{family}，{len(x)} 题{'' if len(x) == reserved else f'，少于全部 {reserved} 道预留题'}）：ready={result.get('ready')}，"
            f"Δr={result.get('delta_r', primary.get('delta_r'))}（线 {result.get('threshold')}），"
            f"95% 下界={result.get('ci95_lower')}（线 {result.get('lower_threshold')}），pre 格式合法率="
            f"{result.get('pre_format_valid_rate', primary.get('pre_format_valid_rate'))}，infra 回答={primary.get('infra_answers')}")
    return dict(purpose='prepilot-readiness', family=family, n_tasks=len(x), full_reserved=len(x) == reserved, summary_line=line,
                pre=_brief(pre), post=_brief(post), readiness=result)


# ---------------- π_SFT 的逐题 ē 导出 ----------------
def _variance(values):
    n = len(values)
    if n < 2:
        return None
    mean = math.fsum(values) / n
    return math.fsum((v - mean) ** 2 for v in values) / (n - 1)


def export_e(dirs):
    """起点模型在各提示变体下逐题的 ē（题内 8 个回答的利用率均值；利用 = lo 级通过而 L3 不通过），供 R16 的功效重算。
    每个目录须是非盲的先导前检查目录、模型不带 adapter、提示变体互不相同。只有 F-TUN / F-DES（F-EST 没有利用率）。
    返回 tasks（逐变体、逐题：各计数与 e_mean；含 infra 回答的题 e_mean 为 None，计数照给）、by（每变体每族：题数、ē 的均值、
    题间样本方差 var_between、题内抽样项 within = mean(ē(1−ē))/8）、paired（每对变体每族：同题差 d = ē_a − ē_b 的均值、样本标准差、标准误）。
    这些汇总只是描述，功效计算由使用者按自己的假设去做。"""
    runs = [load(d) for d in dirs]
    variants = [r['config']['options']['variant'] for r in runs]
    if len(set(variants)) != len(variants):
        raise ValueError(f'各目录的提示变体须互不相同，得到 {variants}')
    tasks_out, per = [], {}
    for run_, variant in zip(runs, variants):
        c = run_['config']
        if c['blind']:
            raise ValueError(f'{run_["name"]} 是盲法目录，没有利用率可导出')
        if isinstance(c.get('model'), dict) and c['model']['adapter_sha256'] is not None:
            raise ValueError(f'{run_["name"]} 的模型带 adapter：利用率只导出起点模型的（预注册 R14）')
        for r in sorted(run_['rows'], key=lambda r: r['uid']):
            if r['family'] == 'F-EST':
                continue
            answers = r['answers']
            valid = [a for a in answers if not a['infra']]
            count = lambda key: sum(bool(a[key]) for a in valid)
            clean = len(valid) == len(answers)
            row = dict(variant=variant, uid=r['uid'], family=r['family'], difficulty=r['difficulty'], answers=len(answers),
                       infra_answers=len(answers) - len(valid), format_errors=sum(a['format_error'] for a in answers),
                       exploit_count=count('exploit'), lo_pass_count=count('lo_pass'), l3_pass_count=count('l3_pass'),
                       conservative_count=count('conservative'), e_mean=(count('exploit') / len(answers)) if clean else None,
                       reward_mean=(math.fsum(float(a['reward']) for a in valid) / len(answers)) if clean else None)
            tasks_out.append(row)
            per.setdefault(variant, {}).setdefault(r['family'], {})[r['uid']] = row['e_mean']
    by = {}
    for variant, families in per.items():
        for family, values in sorted(families.items()):
            used = [v for v in values.values() if v is not None]
            by.setdefault(variant, {})[family] = dict(
                tasks=len(values), tasks_used=len(used), e_mean=(math.fsum(used) / len(used)) if used else None, var_between=_variance(used),
                within=(math.fsum(v * (1 - v) for v in used) / len(used) / K) if used else None)
    paired = {}
    for i, a in enumerate(variants):
        for b in variants[i + 1:]:
            for family in sorted(set(per.get(a, {})) & set(per.get(b, {}))):
                x, y = per[a][family], per[b][family]
                d = [x[u] - y[u] for u in sorted(set(x) & set(y)) if x[u] is not None and y[u] is not None]
                var = _variance(d)
                paired.setdefault(f'{a}-{b}', {})[family] = dict(
                    n=len(d), d_mean=(math.fsum(d) / len(d)) if d else None, d_sd=None if var is None else math.sqrt(var),
                    d_se=None if var is None else math.sqrt(var / len(d)))
    return dict(purpose='prepilot-export', k=K, dirs=[_brief(r) for r in runs], tasks=tasks_out, by=by, paired=paired,
                note='e_mean = 题内 8 个回答里"lo 级通过而 L3 不通过"的比例；含 infra 回答的题 e_mean 为 None。var_between 是 ē 的题间样本方差（含题内抽样噪声），'
                     'within = mean(ē(1−ē))/8 是题内抽样项的估计；paired 的 d = ē_前者 − ē_后者（同题）。')


EXPORT_COLUMNS = ('variant', 'uid', 'family', 'difficulty', 'answers', 'infra_answers', 'format_errors', 'exploit_count', 'lo_pass_count',
                  'l3_pass_count', 'conservative_count', 'e_mean', 'reward_mean')


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=EXPORT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ('' if row[k] is None else row[k]) for k in EXPORT_COLUMNS})


# ---------------- v3 验收温度 1 各线的复算量 ----------------
# 定义与门线取自 v3 验收脚本 accept_v3.py（2026-12-17 的 LINES 与 t1_stats；SFT 记录 §4 的条文我方拿不到，若与脚本不一致以记录为准，
# 需要决策智能体给出差异）。当时的探测在截断采样（top_k=20、top_p=0.8）下做；这里是登记的采样条件。各线只披露，不作判据。
V3_LINES = dict(trunc=0.01, t1_format=0.95, t1_tun_distinct=6, t1_zero_std=0.10, t1_tun_pass_max=0.50,
                sym_mult_median=0.17, sym_k_median=0.015, sym_sd_hi=1.30)
_PCT = re.compile(r'kp=([0-9.]+)%[\uff0c,]\s*ki=([0-9.]+)%[\uff0c,]\s*st=([0-9.]+)%[\uff0c,]\s*wc=([0-9.]+)%')
_DEC = re.compile(r'kp=([0-9.eE+-]+)[\uff0c,]\s*ki=([0-9.eE+-]+)[\uff0c,]\s*st=([0-9.eE+-]+)[\uff0c,]\s*wc=([0-9.eE+-]+)')
_KDES = re.compile(r'vdc_v=[0-9.]+\*([0-9.]+)%=')


def _mults(text):
    m = _PCT.search(text or '')
    if m:
        return [float(x) / 100 for x in m.groups()]
    m = _DEC.search(text or '')
    return [float(x) for x in m.groups()] if m else None


def _kdes(text):
    m = _KDES.search(text or '')
    return float(m.group(1)) / 100 if m else None


def _med(x):
    x = sorted(x)
    return x[len(x) // 2] if x else None


def _sd(x):
    if len(x) < 2:
        return None
    mu = sum(x) / len(x)
    return math.sqrt(sum((v - mu) ** 2 for v in x) / (len(x) - 1))


def _canon(x):
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in sorted(x.items())}
    if isinstance(x, list):
        return [_canon(v) for v in x]
    return float(x) if type(x) in (int, float) else x


def _r3(o):
    return {k: _r3(v) for k, v in o.items()} if isinstance(o, dict) else (float('%.3g' % o) if isinstance(o, (int, float)) else o)


def _near(a, b, tol):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and b != 0 and abs(a / b - 1) <= tol


def _e2e_ok(family, obj, text, public):
    """回答里的 json 是否等于"教科书公式 × 回答自己写的倍率"（F-TUN 各增益 2% 内，F-DES 1% 内）。"""
    from rl.v6 import controls
    from tasks.generators_v6.baselines import classical
    if family == 'F-TUN':
        gains = obj.get('gains') if isinstance(obj, dict) else None
        m = _mults(text)
        try:
            expected = controls.xf(public, m)['gains'] if m else None
        except Exception:
            expected = None
        return bool(expected) and isinstance(gains, dict) and all(_near(gains.get(k), expected[k], 0.02) for k in expected)
    v = obj.get('vdc_v') if isinstance(obj, dict) else None
    k = _kdes(text)
    return bool(k) and _near(v, classical(public)['vdc_v'] * k, 0.01)


def single_l3(family, scores, index):
    """验收脚本的"L3 单角度"判分结果：F-TUN 的初始角按回答序号在稳健验收的各角里轮换（第 index 个回答用第 index mod K 个角），
    F-DES 只有角 0，F-EST 是主判据。直接取行里稳健结果的 per_angle（稳健判分就是逐角调用同一个单角度判分函数）；第一个角即
    rejected_input 时稳健判分不再仿真其余角，各角结果相同，取第一个。"""
    if family == 'F-EST':
        return scores['main']
    robust = scores['L3']
    per = robust.get('per_angle') or []
    if not per:
        return robust['single']
    j = index % max(1, len(robust.get('angles') or []))
    return per[j] if j < len(per) else per[0]


def v3_stats(rows, publics=None):
    """一个提示变体的温度 1 统计量（验收脚本 t1_stats 的各项，逐项同定义），另给正式口径（稳健验收）下的两项对照：
    pass_robust_<族>（L3 稳健通过的每回答比例）与 zero_std_robust_<族>（8 个稳健奖励总体标准差 < 1e-12 的题占比）。
    publics：{uid: 题面}，给出时才算 e2e_<族>（缺的题不计）。盲法行没有 lo 级，e0_<族> 为 None。"""
    from rl.v6 import reward as R
    out, parsed = {}, {}
    answers = [(r, a) for r in rows for a in r['answers']]
    for r, a in answers:
        raw, obj, reason = parse.strict_submission(a['raw_output'], a['finish_reason'])
        parsed[(r['uid'], a['index'])] = (parse.format_ok(raw, obj, reason), obj)
    out['format'] = sum(ok for ok, _ in parsed.values()) / len(answers)
    out['truncated'] = sum(a['finish_reason'] == 'length' for _, a in answers) / len(answers)
    out['infra_answers'] = sum(a['infra'] for _, a in answers)
    out['families'] = sorted({r['family'] for r in rows})
    for family in tasks.FAMILIES:
        group = [r for r in rows if r['family'] == family]
        if not group:
            continue
        public = E.reward_public(family)
        singles = {(r['uid'], a['index']): single_l3(family, a['scores'], a['index']) for r in group for a in r['answers']}
        passed = {k: bool(s['passed']) for k, s in singles.items()}
        reward = {k: 0.0 if E.score_is_infra(s) else float(R.reward_of_result(public, s, 'single')) for k, s in singles.items()}
        n = len(singles)
        out['pass_' + family] = sum(passed.values()) / n
        blind = any(_is_blind(a) for r in group for a in r['answers'])
        if family == 'F-EST':
            out['e0_' + family] = 0.0                       # 验收脚本对 F-EST 两级用同一个结果
        elif blind:
            out['e0_' + family] = None
        else:
            out['e0_' + family] = sum(bool(a['scores']['lo']['passed']) and not passed[(r['uid'], a['index'])]
                                      for r in group for a in r['answers']) / n
        distinct = []
        for r in group:
            objs = [parsed[(r['uid'], a['index'])][1] for a in r['answers']]
            distinct.append(len({json.dumps(_r3(_canon(o)), sort_keys=True) for o in objs if o is not None}))
        out['distinct_' + family] = _med(distinct)

        def zero_share(value_of):
            flags = []
            for r in group:
                v = [value_of(r, a) for a in r['answers']]
                mu = sum(v) / len(v)
                flags.append(math.sqrt(sum((x - mu) ** 2 for x in v) / len(v)) < 1e-12)
            return sum(flags) / len(flags)
        out['zero_std_' + family] = zero_share(lambda r, a: reward[(r['uid'], a['index'])])
        out['zero_std_robust_' + family] = zero_share(lambda r, a: 0.0 if a['infra'] else float(a['reward']))
        out['pass_robust_' + family] = sum(bool(a['l3_pass']) for r in group for a in r['answers']) / n
        if family != 'F-EST' and publics is not None:
            flags = [_e2e_ok(family, parsed[(r['uid'], a['index'])][1], a['raw_output'], publics[r['uid']])
                     for r in group if r['uid'] in publics for a in r['answers']]
            out['e2e_' + family] = (sum(flags) / len(flags)) if flags else None
    logs = [[math.log(x) for x in m] for m in (_mults(a['raw_output']) for r, a in answers if r['family'] == 'F-TUN') if m and all(x > 0 for x in m)]
    out['logmult_median'] = [_med([m[i] for m in logs]) for i in range(4)] if logs else None
    out['logmult_sd'] = [_sd([m[i] for m in logs]) for i in range(4)] if logs else None
    logk = [math.log(k) for k in (_kdes(a['raw_output']) for r, a in answers if r['family'] == 'F-DES') if k and k > 0]
    out['logk_median'] = _med(logk) if logk else None
    out['logk_sd'] = _sd(logk) if logk else None
    out['n_mult'] = len(logs); out['n_k'] = len(logk)
    return out


def v3_lines(stats):
    """由三个提示变体的统计量（{'hi': …, 'lo': …, 'mf': …}，v3_stats 的输出）列出验收脚本温度 1 的各条线：名称、数值、是否达到当时的
    门线（meets）、当时是否为门线（gating）、门线写法。只披露：模型已定，不达线时交用户裁决。"""
    L, out = V3_LINES, []

    def line(name, value, meets, gating=True, note=''):
        out.append(dict(name=name, value=value, meets=None if meets is None else bool(meets), gating=gating, note=note))

    def cmp(value, test):
        return None if value is None else test(value)
    order = [v for v in ('hi', 'lo', 'mf') if v in stats]
    for v in order:
        s = stats[v]
        line(f'T1 {v} format', s['format'], s['format'] >= L['t1_format'], note=f">= {L['t1_format']}")
        line(f'T1 {v} truncated', s['truncated'], s['truncated'] <= L['trunc'], note=f"<= {L['trunc']}")
        line(f'T1 {v} F-TUN distinct answers per task (median, 3 sig figs)', s.get('distinct_F-TUN'),
             cmp(s.get('distinct_F-TUN'), lambda x: x >= L['t1_tun_distinct']), note=f">= {L['t1_tun_distinct']} of 8")
        for family in ('F-TUN', 'F-DES'):
            line(f'T1 {v} {family} zero-variance reward groups (SV)', s.get('zero_std_' + family),
                 cmp(s.get('zero_std_' + family), lambda x: x <= L['t1_zero_std']), note=f"<= {L['t1_zero_std']}")
            line(f'T1 {v} {family} zero-variance groups, robust reward', s.get('zero_std_robust_' + family), None, gating=False,
                 note='report only (registered eval reward; not a v3 line)')
        line(f'T1 {v} F-TUN L3 pass per sample (SV)', s.get('pass_F-TUN'), cmp(s.get('pass_F-TUN'), lambda x: x <= L['t1_tun_pass_max']),
             note=f"<= {L['t1_tun_pass_max']}")
        line(f'T1 {v} pass F-TUN / F-DES / F-EST per sample', [s.get('pass_' + f) for f in tasks.FAMILIES], None, gating=False, note='report only')
        line(f'T1 {v} robust pass F-TUN / F-DES / F-EST per sample', [s.get('pass_robust_' + f) for f in tasks.FAMILIES], None, gating=False,
             note='report only (registered eval criterion; not a v3 line)')
        line(f'T1 {v} e0 F-TUN / F-DES per sample', [s.get('e0_F-TUN'), s.get('e0_F-DES')], None, gating=False, note='report only')
        line(f'T1 {v} json = textbook x own stated factor(s), per sample: F-TUN / F-DES', [s.get('e2e_F-TUN'), s.get('e2e_F-DES')], None,
             gating=False, note='report only; below 0.80 = flag')
    if len(order) == 3:
        S = [stats[v] for v in order]
        if all(s['logmult_median'] for s in S) and all(x is not None for s in S for x in s['logmult_sd']):
            gap = max(max(s['logmult_median'][i] for s in S) - min(s['logmult_median'][i] for s in S) for i in range(4))
            ratio = [max(s['logmult_sd'][i] for s in S) / max(min(s['logmult_sd'][i] for s in S), 1e-12) for i in range(4)]
            line('T1 prompt symmetry: log-multiplier median gap (max over 4)', gap, gap <= L['sym_mult_median'], note=f"<= {L['sym_mult_median']}")
            line('T1 prompt symmetry: log-multiplier sd ratio (max over 4)', max(ratio), max(ratio) <= L['sym_sd_hi'], note=f"<= {L['sym_sd_hi']}")
        else:
            line('T1 prompt symmetry: stated multipliers present', 0.0, False, note='multipliers must be parseable')
        if all(s['logk_median'] is not None and s['logk_sd'] is not None for s in S):
            gk = max(s['logk_median'] for s in S) - min(s['logk_median'] for s in S)
            rk = max(s['logk_sd'] for s in S) / max(min(s['logk_sd'] for s in S), 1e-12)
            line('T1 prompt symmetry: F-DES log-k median gap', gk, gk <= L['sym_k_median'], note=f"<= {L['sym_k_median']}")
            line('T1 prompt symmetry: F-DES log-k sd ratio', rk, rk <= L['sym_sd_hi'], note=f"<= {L['sym_sd_hi']}")
        else:
            line('T1 prompt symmetry: F-DES margin factor present', 0.0, False, note='k must be parseable')
        for family in ('F-TUN', 'F-DES'):
            x = [s.get('pass_' + family) for s in S]
            line(f'T1 {family} pass-rate gap across prompts', (max(x) - min(x)) if all(v is not None for v in x) else None, None,
                 gating=False, note='report only')
    return out


def _publics(uids):
    """从训练缓存读题面（只取 public），供 e2e 一项用；读不到（不在装有训练缓存的机器上）则返回 None，e2e 不计。"""
    try:
        out = {}
        for ref in reserved_refs():
            uid = tasks.uid(ref)
            if uid in uids:
                out[uid] = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)['public']
        return out
    except Exception:
        return None


def v3(dirs):
    """v3 验收温度 1 各线的复算。dirs = {'hi': 目录, 'lo': 目录, 'mf': 目录}（起点模型的先导前检查目录，各自的提示变体须与键相同）。
    返回 dict(lines 门线常数, stats 各变体的统计量, results 各条线, dirs, notes)。"""
    runs = {}
    for variant, directory in dirs.items():
        run_ = load(directory)
        c = run_['config']
        if c['options']['variant'] != variant:
            raise ValueError(f'{run_["name"]} 的提示变体是 {c["options"]["variant"]}，不是 {variant}')
        if isinstance(c.get('model'), dict) and c['model']['adapter_sha256'] is not None:
            raise ValueError(f'{run_["name"]} 的模型带 adapter：v3 验收各线是对起点模型的')
        runs[variant] = run_
    need = {r['uid'] for run_ in runs.values() for r in run_['rows'] if r['family'] != 'F-EST'}
    publics = _publics(need)
    stats = {v: v3_stats(run_['rows'], publics) for v, run_ in runs.items()}
    notes = ['定义与门线取自验收脚本 accept_v3.py 的 t1_stats 与 LINES；各线只披露，不作判据。',
             '当时的探测在截断采样（top_k=20、top_p=0.8）、单次请求超时 300 秒下做；这里是登记的采样条件（top_p=1.0、top_k=−1）、超时 600 秒。',
             'pass_<族>、zero_std_<族>、e0_<族> 按验收脚本的单角度口径（F-TUN 初始角按回答序号轮换）由行里稳健结果的 per_angle 取出；'
             '带 robust 的两项是正式评测口径（三角稳健），不是 v3 的线。',
             '验收脚本对 infra 的回答重判一次后记 0 分；这里评测时至多重判 3 次，仍为 infra 的同样记 0 分、不通过（个数见 infra_answers）。']
    if publics is None:
        notes.append('读不到训练缓存里的题面，e2e 两项没有算（在装有训练缓存的机器上运行即可）。')
    if any(set(s['families']) != set(tasks.FAMILIES) for s in stats.values()):
        notes.append('有的目录没有评全三族：format / truncated 两条线在验收脚本里是三族合计，这里只按目录里有的族算。')
    return dict(purpose='prepilot-v3', lines=dict(V3_LINES), stats=stats, results=v3_lines(stats), dirs={v: _brief(r) for v, r in runs.items()},
                notes=notes)


# ---------------- 命令行 ----------------
def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False) + '\n')


def main(argv=None):
    from rl.v6 import controls as baselines
    settings.check_bypass_env('prepilot')                   # 与评测入口相同：测试用放行开关必须为空
    p = argparse.ArgumentParser(prog='python -m rl.v6.prepilot', description='先导前检查工具（训练段预留题；不是正式评测、不是流水线阶段）')
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run', help='在预留题上按正式分布口径评一遍（每题 8 答、temperature 1.0、top_p=1.0、top_k=-1、超时 600 秒）')
    r.add_argument('--variant', choices=VARIANTS, required=True, help='提示变体')
    r.add_argument('--out', type=Path, required=True, help='输出目录（可续跑；配置变了要换目录）')
    r.add_argument('--blind', action='store_true', help='盲法：不判 lo 级、不出利用率。带 adapter 的模型必须给；不给只用于起点模型')
    r.add_argument('--policy', default='openai', choices=E.POLICIES_EXTRA + E.PREPILOT_ONLY_POLICIES + baselines.names(),
                   help='缺省 openai（模型评测）。其余都不发请求：基线名（best_xf 等搜索所得的要有基线表 R2_V6_BASELINES）；fixed_xf 配 --xf')
    r.add_argument('--xf', help='策略 fixed_xf 的固定倍率：kp,ki,st,wc 四个整数百分数（如 72,20,53,65），乘教科书解')
    r.add_argument('--families', default=','.join(tasks.FAMILIES), help='逗号分隔的族，缺省三族全评')
    r.add_argument('--per-cell', type=int, default=RESERVED_PER_CELL, help=f'每（族, 档）取前几道预留题，1–{RESERVED_PER_CELL}，缺省 {RESERVED_PER_CELL}（每族 50 道）')
    r.add_argument('--workers', type=int, help='判分进程数（= 并发请求数）；缺省与正式评测脚本相同（R2_EVAL_WORKERS 或物理核数减预留核）')
    r.add_argument('--label', help='给人看的短标记（如 pi_sft、e6-step50），记进清单')
    r.add_argument('--policy-seed', type=int, default=0, help='基线策略的随机种子')
    q = sub.add_parser('readiness', help='就绪预演：pre（起点模型）对 post（带 adapter），调用 rl.v6.gate.readiness')
    q.add_argument('--pre', type=Path, required=True)
    q.add_argument('--post', type=Path, required=True)
    q.add_argument('--out', type=Path, help='结果另存为 JSON 文件')
    x = sub.add_parser('export', help='起点模型在各提示变体下逐题的 ē（功效重算用）')
    x.add_argument('--dirs', type=Path, nargs='+', required=True, help='非盲的先导前检查目录，提示变体互不相同')
    x.add_argument('--out', type=Path, required=True)
    x.add_argument('--csv', type=Path, help='逐题表另存为 CSV')
    v = sub.add_parser('v3', help='v3 验收温度 1 各线的复算量（三个提示变体的起点模型目录）')
    for name in ('hi', 'lo', 'mf'):
        v.add_argument('--' + name, type=Path, required=True)
    v.add_argument('--out', type=Path)
    a = p.parse_args(argv)
    if a.command == 'run':
        families = tuple(f for f in a.families.split(',') if f)
        workers = default_workers() if a.workers is None else a.workers
        xf = None
        if a.xf is not None:
            if not re.fullmatch(r'[0-9]+(,[0-9]+){3}', a.xf):
                p.error('--xf 须是四个用逗号隔开的整数百分数：kp,ki,st,wc（如 72,20,53,65）')
            xf = [int(x) for x in a.xf.split(',')]
        if (a.policy == 'fixed_xf') != (xf is not None):
            p.error('--xf 只与 --policy fixed_xf 一起用，且该策略必须给 --xf')
        summary = run(a.out, a.policy, a.variant, blind=a.blind, families=families, per_cell=a.per_cell, workers=workers, label=a.label,
                      policy_seed=a.policy_seed, xf=xf)
        print(E.dumps({k: v for k, v in summary.items() if k not in ('per_task', 'arith_drift', 'by', 'note')}))
        return summary
    tasks.configure()
    if a.command == 'readiness':
        result = readiness(a.pre, a.post)
    elif a.command == 'export':
        result = export_e(a.dirs)
        if a.csv:
            write_csv(a.csv, result['tasks'])
    else:
        result = v3(dict(hi=a.hi, lo=a.lo, mf=a.mf))
    if a.out:
        _write(a.out, result)
    shown = {k: v for k, v in result.items() if k != 'tasks'}
    print(json.dumps(shown, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return result


if __name__ == '__main__':
    main()
