"""链路保真检查（v6.2）：评测服务端（vLLM，运行时挂 LoRA，bf16）的贪心输出，是否就是"基座 + adapter"这个模型的首选 token。

三个子命令（环境同评测：OPENAI_BASE_URL / OPENAI_MODEL / OPENAI_API_KEY；pipeline.evaluate 在 R2_CHAIN_CHECK=1 时于服务就绪后、
评测之前依次调用，也可以手工运行）：

  python -m rl.autodl.chain_check collect   --prompts <提示.jsonl> --out <served.jsonl>
      对固定提示文件里的每条提示（每行 {"id": ..., "messages": [...]}，条数由文件决定）向服务端发一次与评测同形的请求：
      temperature=0、max_tokens 取环境 MAX_RESPONSE_LENGTH（缺省 defaults.json 的 max_response_length）、n=1，另带
      logprobs=true、top_logprobs=1 与 vLLM 的 return_tokens_as_token_ids=true，把每条的输出 token id 序列存成 jsonl。
      只存 token id 与计数，不存回答文本。

  python -m rl.autodl.chain_check reference --base <基座目录> [--adapter <adapter 目录>] --prompts <提示.jsonl>
                                            --served <served.jsonl> --out <reference.json> [--device auto]
                                            [--contrast-base | --no-contrast-base]
      用 transformers + peft 以 fp32 载入基座与 adapter（不给 --adapter = 只测基座），对"提示 token
      （tokenizer.apply_chat_template，add_generation_prompt=True）+ 服务端输出 token"做一次教师强制前向，逐位置比较参考模型的
      argmax 与服务端实际输出的 token。输出 {positions, agree, rate, per_prompt: [...]}，另带诊断量（见 reference_rows）。
      对照前向（给了 --adapter 时缺省就做；--no-contrast-base 关闭，关闭后 check 无法判定）：同一批输入再做一次"停用 adapter"
      的前向，得到只有基座时的首选 token，报告 base_reference（同一份服务端输出对"只有基座"的参考的一致率——即反向对照）与
      adapter_effect（"分歧位置"= 两种参考首选不同的位置；这些位置上服务端输出与哪一个一致）。
      需要 torch / transformers / peft（只在这个子命令里 import），GPU 上才跑得动真实模型。

  python -m rl.autodl.chain_check check     --served <served.jsonl> --reference <reference.json> --min-rate <阈值>
                                            [--effect-min-rate <阈值> --effect-min-positions <个数>] [--out <check.json>]
                                            [--history <history.jsonl>] [--prompts-sha256 <登记的摘要>]
      读两者结果与阈值：先核对 reference 确实是对这份 served 做的（文件摘要、提示 id、位置数），再判定（见下"判定"）。
      不达标退出码 3，并写明"基础设施问题，不计入先导判据"；输入不自洽或无法判定退出码 2。--min-rate 没有默认值；
      reference 带 adapter 时 --effect-min-rate 与 --effect-min-positions 必填、同样没有默认值
      （三个下限都要在服务器上实测后写进预注册）。
      每次运行都往 history.jsonl 追加一行（达标、不达标、输入不自洽都记；缺省路径 = --out 同目录下的 history.jsonl，
      不给 --out 也不给 --history 时不写）：check.json 每次覆盖写，"同一 adapter 重起服务再查"的每一次结果靠这份历史披露。

判定（v6.2 第三轮，R3-1；条文待用户确认）。带 adapter 的检查三条都满足才通过：
  1. 总一致率 agree/positions ≥ --min-rate；
  2. 分歧位置数 ≥ --effect-min-positions（分歧位置 = 带 adapter 的参考与"只有基座"的参考首选 token 不同的位置）；
  3. 分歧位置上服务端输出与带 adapter 的参考一致的比例 ≥ --effect-min-rate。
后两条是为了查出"adapter 没挂上"：那时服务端输出的是起点模型的回答，在这段回答上做教师强制，带 adapter 的参考只在少数
位置与它不同，总一致率仍然很高；而在分歧位置上，服务端输出会与"只有基座"的参考相同。第 2 条保证这份提示上确有足够多的
位置能把两个模型分开。所以带 adapter 的检查必须做对照前向：reference 结果里没有 adapter_effect，或两个下限没给全 → 无法判定
（退出码 2）。只测起点模型（不给 --adapter）的检查只适用第 1 条，五个 effect_* 键都是 null。

check.json 的键（验收端读；只加不改）：kind='r2-chain-check'、version、passed、positions、agree、rate、min_rate（字符串，
原样保存传入的写法）、effect_positions、effect_agree、effect_rate、effect_min_rate（字符串，原样保存）、effect_min_positions（整数）、
message（不达标时写明是哪一条）、warnings、prompts、prompts_sha256、served_sha256、reference_sha256（reference.json 文件字节的摘要）、
base_sha256、adapter_sha256（只测基座时为 null）、served_model，以及只报告的诊断量（含 base_reference、adapter_effect）。
history.jsonl 每行的键见 HISTORY_KEYS。
evidence_problems(check, reference, ...) 是给验收端用的纯函数：只凭 check.json 与 reference.json（不需要 served.jsonl）重算三条
判据、核对两份文件互相对得上、与登记值相符。

关于采样参数：collect 的请求是 temperature 0 的贪心解码。贪心与 top_k / top_p 无关（每个位置取 logit 最大的 token，截断采样的
范围不改变最大者），所以请求里不带、也不需要带这两个参数，服务端从模型 generation_config.json 取的 top_k / top_p 缺省值对它没有
影响。会改变贪心结果的只有惩罚项（如 repetition_penalty）与 logits 处理器；起点模型的 generation_config.json 里没有这类项
（2026-12-17 服务器核对：只有 temperature 0.7、top_k 20、top_p 0.8）。要直接查这一点，用 collect --top-logprobs 2：
vLLM 返回的候选列表把实际输出的 token 排在第一个，缺省的 top_logprobs=1 只拿得到它自己，看不出它是不是首选；取 2 个候选时
若另一个候选的对数概率更高，就记入 served_sampled_not_top1（缺省请求下这一项是 None = 无从判断）。

其余量只报告、不参与判定：服务端提示 token 数与本地渲染是否相同（对话模板/分词是否一致）、服务端实际输出的 token 是否就是
它自己报告的首选 token（不是 → 有惩罚项或 logits 处理器改动了贪心解码；需要 --top-logprobs 2 才判断得出）、
不一致位置上参考模型的 logit 差（很小 → bf16 与 fp32 的并列翻转；很大 → 链路上确有差别）、
base_reference（同一份服务端输出对"只有基座"的参考的总一致率）、分歧位置上服务端输出与"只有基座"相同 / 与两者都不同的个数。

逐位置比较、汇总、阈值判定、请求体构造与响应解析都是不依赖 torch 的纯函数（rl/tests/test_v6_2_serving.py）。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

EXIT_INVALID = 2                 # 输入不自洽（文件对不上、格式不对）
EXIT_BELOW = 3                   # 一致率低于阈值
INFRA_NOTE = '基础设施问题，不计入先导判据'
TOKEN_ID = re.compile(r'token_id:(\d+)')
MARGIN_BINS = (0.01, 0.1, 1.0)   # 不一致位置上参考 logit 差的分档边界（只报告）
KIND = 'r2-chain-check'
VERSION = 3                      # check.json 的版本：2 = v6.2 第二轮（加 kind/version/reference_sha256、对照诊断量、history.jsonl）；
                                 # 3 = 第三轮（分歧位置的两条判据：EFFECT_KEYS 五个键，history 每行也多这五个）
# 分歧位置的判据（R3-1）在 check.json 与 history.jsonl 里的五个键；只测起点模型的检查五个都是 None。
EFFECT_KEYS = ('effect_positions', 'effect_agree', 'effect_rate', 'effect_min_rate', 'effect_min_positions')
# history.jsonl 每行恰好这些键（第二轮的 14 个顺序不变，第三轮的五个追加在最后）。stage：'check'（本模块的 check 子命令写的，
# passed 为 true/false；输入不自洽或无法判定时为 null、exit_code 2）；'collect' / 'reference'（pipeline 在这两步的子进程失败、
# 没走到 check 时写的，passed 为 null，exit_code 是子进程退出码）。
HISTORY_KEYS = ('time', 'stage', 'passed', 'positions', 'agree', 'rate', 'min_rate', 'prompts_sha256', 'adapter_sha256', 'base_sha256',
                'served_sha256', 'reference_sha256', 'exit_code', 'message') + EFFECT_KEYS
HISTORY_STAGES = ('check', 'collect', 'reference')


# ---------------- 纯函数：文件与摘要 ----------------

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def parse_prompts(text):
    """提示文件（jsonl）→ [dict(id, messages)]。每行 {"id": ..., "messages": [{"role": ..., "content": ...}, ...]}；
    id 是非空字符串或整数（统一成字符串），不得重复；messages 非空，每条的 role、content 都是字符串。空行跳过。"""
    rows, seen = [], set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f'提示文件第 {number} 行不是 JSON') from None
        if not isinstance(row, dict):
            raise ValueError(f'提示文件第 {number} 行不是对象')
        identity, messages = row.get('id'), row.get('messages')
        if isinstance(identity, bool) or not isinstance(identity, (str, int)) or identity == '':
            raise ValueError(f'提示文件第 {number} 行缺 id（非空字符串或整数）')
        identity = str(identity)
        if identity in seen:
            raise ValueError(f'提示文件第 {number} 行 id 重复：{identity}')
        seen.add(identity)
        if (not isinstance(messages, list) or not messages
                or not all(isinstance(m, dict) and isinstance(m.get('role'), str) and isinstance(m.get('content'), str) for m in messages)):
            raise ValueError(f'提示文件第 {number} 行的 messages 必须是非空列表，每条含字符串 role 与 content')
        rows.append(dict(id=identity, messages=[dict(role=m['role'], content=m['content']) for m in messages]))
    if not rows:
        raise ValueError('提示文件没有任何提示')
    return rows


def parse_served(text):
    """collect 的输出（jsonl）→ 行列表；检查每行有字符串 id 与非负整数列表 token_ids，id 不重复。"""
    rows, seen = [], set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f'served 文件第 {number} 行不是 JSON') from None
        ids = row.get('token_ids') if isinstance(row, dict) else None
        if (not isinstance(row, dict) or not isinstance(row.get('id'), str) or not isinstance(ids, list)
                or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids)):
            raise ValueError(f'served 文件第 {number} 行格式不对（需要字符串 id 与非负整数列表 token_ids）')
        if row['id'] in seen:
            raise ValueError(f'served 文件第 {number} 行 id 重复：{row["id"]}')
        seen.add(row['id'])
        rows.append(row)
    if not rows:
        raise ValueError('served 文件为空')
    return rows


# ---------------- 纯函数：请求体与响应解析 ----------------

def request_body(model, messages, max_tokens, top_logprobs=1):
    """与评测客户端（rl/harness/client.py）的旧口径请求同形——model、messages、temperature=0、max_tokens、n=1——另加逐 token 的
    输出信息：logprobs=true、top_logprobs=1、return_tokens_as_token_ids=true（vLLM 扩展：token 以 "token_id:<id>" 表示）。
    temperature 0 是贪心解码，与 top_k / top_p 无关，所以不带这两个参数（见模块说明）；也不加别的采样参数——要检查的就是
    评测实际走的那条链路。top_logprobs 只影响返回多少个候选的对数概率，不影响输出的 token。"""
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError('max_tokens 必须是正整数')
    if isinstance(top_logprobs, bool) or not isinstance(top_logprobs, int) or not 1 <= top_logprobs <= 20:
        raise ValueError('top_logprobs 必须是 1–20 的整数')
    return dict(model=model, messages=messages, temperature=0.0, max_tokens=max_tokens, n=1,
                logprobs=True, top_logprobs=top_logprobs, return_tokens_as_token_ids=True)


def token_id(text):
    match = TOKEN_ID.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        raise ValueError('响应里的 token 不是 "token_id:<整数>" 形式（服务端没有按 return_tokens_as_token_ids 返回？）')
    return int(match.group(1))


def parse_response(data):
    """一次 chat/completions 响应 → dict(token_ids, logprobs, alt_ids, alt_logprobs, finish_reason, prompt_tokens, completion_tokens)。
    token_ids：服务端实际输出的 token（按顺序）；logprobs：它们的对数概率；alt_ids / alt_logprobs：同一位置返回的候选里，
    除实际输出的 token 之外对数概率最高的那个（没有别的候选时为 None——vLLM 把实际输出的 token 排在候选列表第一个，
    top_logprobs=1 时列表里只有它自己）。格式不符即报错，不猜。"""
    choices = data.get('choices') if isinstance(data, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError('响应应恰有一个 choice')
    choice = choices[0]
    content = (choice.get('logprobs') or {}).get('content')
    if not isinstance(content, list):
        raise ValueError('响应缺 logprobs.content（请求须带 logprobs=true）')
    number = lambda value: isinstance(value, (int, float)) and not isinstance(value, bool)
    ids, logprobs, alt_ids, alt_logprobs = [], [], [], []
    for item in content:
        if not isinstance(item, dict):
            raise ValueError('响应的 logprobs.content 含非对象元素')
        ids.append(token_id(item.get('token')))
        if not number(item.get('logprob')):
            raise ValueError('响应里的 logprob 不是数')
        logprobs.append(float(item['logprob']))
        others = []
        for alternative in item.get('top_logprobs') or []:
            if not isinstance(alternative, dict) or not number(alternative.get('logprob')):
                raise ValueError('响应里的 top_logprobs 格式不对')
            other = token_id(alternative.get('token'))
            if other != ids[-1]:
                others.append((float(alternative['logprob']), -other))
        best = max(others) if others else None
        alt_ids.append(None if best is None else -best[1])
        alt_logprobs.append(None if best is None else best[0])
    finish = choice.get('finish_reason')
    if finish is not None and not isinstance(finish, str):
        raise ValueError('响应里的 finish_reason 不是字符串')
    usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
    count = lambda key: usage[key] if isinstance(usage.get(key), int) and not isinstance(usage.get(key), bool) else None
    return dict(token_ids=ids, logprobs=logprobs, alt_ids=alt_ids, alt_logprobs=alt_logprobs, finish_reason=finish,
                prompt_tokens=count('prompt_tokens'), completion_tokens=count('completion_tokens'))


def sampled_not_top1(served_row):
    """服务端实际输出的 token 不是它自己的首选 token 的位置数：存在对数概率严格更高的候选。任何位置都没有别的候选
    （top_logprobs=1）或行里没有这些字段时返回 None（无从判断）。"""
    ids, logprobs, others = served_row.get('token_ids'), served_row.get('logprobs'), served_row.get('alt_logprobs')
    if not (isinstance(ids, list) and isinstance(logprobs, list) and isinstance(others, list) and len(ids) == len(logprobs) == len(others)):
        return None
    known = [(own, other) for own, other in zip(logprobs, others) if other is not None]
    return sum(other > own for own, other in known) if known else None


# ---------------- 纯函数：逐位置比较、汇总、阈值判定 ----------------

def compare_positions(reference_top1, served_ids):
    """逐位置比较：参考模型在每个输出位置的首选 token（argmax）与服务端在该位置实际输出的 token。
    返回 dict(positions, agree, first_disagreement, disagreements)；两个序列长度必须相同。"""
    reference_top1, served_ids = list(reference_top1), list(served_ids)
    if len(reference_top1) != len(served_ids):
        raise ValueError(f'参考序列长度 {len(reference_top1)} 与服务端输出长度 {len(served_ids)} 不同')
    disagreements = [i for i, (a, b) in enumerate(zip(reference_top1, served_ids)) if a != b]
    return dict(positions=len(served_ids), agree=len(served_ids) - len(disagreements),
                first_disagreement=disagreements[0] if disagreements else None, disagreements=disagreements)


def margin_histogram(margins):
    """不一致位置上参考模型的 logit 差（首选 token 的 logit − 服务端所选 token 的 logit，≥0）按 MARGIN_BINS 分档计数。"""
    labels = [f'<{edge:g}' for edge in MARGIN_BINS] + [f'>={MARGIN_BINS[-1]:g}']
    counts = dict.fromkeys(labels, 0)
    for value in margins:
        for edge, label in zip(MARGIN_BINS, labels):
            if value < edge:
                counts[label] += 1
                break
        else:
            counts[labels[-1]] += 1
    return counts


def summarize(per_prompt):
    """汇总 → {positions, agree, rate, per_prompt}（规格要求的四个键）加只报告的诊断量。rate 在没有任何位置时为 None。
    诊断量：min_prompt_rate（各提示一致率的最小值）、max_margin_at_disagreement 与 margin_histogram（不一致位置的参考 logit 差）、
    served_sampled_not_top1（服务端所选 token 不是它自己的首选 token 的位置数；各提示都无从判断时为 None，见 sampled_not_top1）、
    prompt_token_mismatches（服务端提示 token 数 ≠ 本地渲染的提示条数；服务端都没给 usage 时为 None）、empty_outputs。"""
    if any(not 0 <= row['agree'] <= row['positions'] for row in per_prompt):
        raise ValueError('per_prompt 的 agree/positions 不合法')
    positions = sum(row['positions'] for row in per_prompt)
    agree = sum(row['agree'] for row in per_prompt)
    rates = [row['agree']/row['positions'] for row in per_prompt if row['positions']]
    margins = [value for row in per_prompt for value in row.get('margins', [])]
    not_top1 = [row['served_sampled_not_top1'] for row in per_prompt if row.get('served_sampled_not_top1') is not None]
    match = [row['prompt_tokens_match'] for row in per_prompt if row.get('prompt_tokens_match') is not None]
    return dict(positions=positions, agree=agree, rate=agree/positions if positions else None, per_prompt=per_prompt,
                prompts=len(per_prompt), empty_outputs=sum(row['positions'] == 0 for row in per_prompt),
                min_prompt_rate=min(rates) if rates else None,
                max_margin_at_disagreement=max(margins) if margins else None, margin_histogram=margin_histogram(margins),
                served_sampled_not_top1=sum(not_top1) if not_top1 else None,
                prompt_token_mismatches=sum(not value for value in match) if match else None,
                **contrast_summary(per_prompt))


def contrast_positions(reference_top1, base_top1, served_ids):
    """一条提示的对照（纯函数）。reference_top1：带 adapter 的参考在各位置的首选；base_top1：停用 adapter（只有基座）时的
    首选；served_ids：服务端实际输出。返回 dict(base_agree, differ, served_adapter, served_base, served_neither)：
    base_agree = 服务端输出与"只有基座"的首选相同的位置数（反向对照的分子）；differ = 两种参考首选不同的位置数；
    后三项把 differ 这些位置按服务端输出与谁相同分开（与带 adapter 的相同 / 与基座的相同 / 都不同）。"""
    reference_top1, base_top1, served_ids = list(reference_top1), list(base_top1), list(served_ids)
    if not len(reference_top1) == len(base_top1) == len(served_ids):
        raise ValueError('对照的三个序列长度不同')
    differ = [(a, b, t) for a, b, t in zip(reference_top1, base_top1, served_ids) if a != b]
    with_adapter = sum(t == a for a, b, t in differ)
    with_base = sum(t == b for a, b, t in differ)
    return dict(base_agree=sum(b == t for b, t in zip(base_top1, served_ids)), differ=len(differ),
                served_adapter=with_adapter, served_base=with_base, served_neither=len(differ) - with_adapter - with_base)


def contrast_summary(per_prompt):
    """对照量的汇总。每条提示都带 contrast 时：
    base_reference = {positions, agree, rate}——同一份服务端输出对"只有基座"的参考的逐位置一致率（反向对照；只报告）；
    adapter_effect = {positions, served_adapter, served_base, served_neither, rate}——分歧位置（两种参考首选不同的位置）的个数，
    以及这些位置上服务端输出与带 adapter 的 / 与基座的 / 与两者都不同的位置数，rate = served_adapter / positions（没有分歧位置时
    为 None）。positions 与 served_adapter 就是判定第 2、3 条用的两个数（check.json 的 effect_positions / effect_agree）。
    任何一条没有 contrast（没做对照、或只测基座）→ 两项都是 None。"""
    rows = [row.get('contrast') for row in per_prompt]
    if not rows or any(not isinstance(row, dict) for row in rows):
        return dict(base_reference=None, adapter_effect=None)
    positions = sum(row['positions'] for row in per_prompt)
    total = lambda key: sum(row[key] for row in rows)
    differ, base_agree = total('differ'), total('base_agree')
    return dict(base_reference=dict(positions=positions, agree=base_agree, rate=base_agree/positions if positions else None),
                adapter_effect=dict(positions=differ, served_adapter=total('served_adapter'), served_base=total('served_base'),
                                    served_neither=total('served_neither'),
                                    rate=total('served_adapter')/differ if differ else None))


def parse_min_rate(text, name='--min-rate'):
    """阈值（字符串）→ 精确有理数。必须是 (0, 1] 内的十进制小数（或分数写法）；没有默认值。name：报错里用的参数名。"""
    try:
        value = Fraction(str(text).strip())
    except (ValueError, ZeroDivisionError):
        raise ValueError(f'{name} 不是数：{text!r}') from None
    if not 0 < value <= 1:
        raise ValueError(f'{name} 必须在 (0, 1] 内：{text!r}')
    return value


def parse_min_positions(value, name='--effect-min-positions'):
    """分歧位置数的下限 → 正整数。接受整数，或十进制整数写法的字符串（环境变量、命令行）；布尔、小数、0、负数都拒绝；没有默认值。"""
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f'{name} 不是正整数：{value!r}')
    if isinstance(value, int):
        number = value
    else:
        text = str(value).strip()
        if not re.fullmatch(r'[0-9]+', text):
            raise ValueError(f'{name} 不是正整数：{value!r}')
        number = int(text)
    if number < 1:
        raise ValueError(f'{name} 必须 ≥ 1：{value!r}')
    return number


def _count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


CONTRAST_COUNTS = ('differ', 'served_adapter', 'served_base', 'served_neither')


def effect_totals(reference):
    """reference 结果里"分歧位置"的两个数（不需要 served 文件）→ (分歧位置数, 其中服务端输出与带 adapter 的参考相同的位置数)。
    由 per_prompt 各行的 contrast 重算，并要求与顶层的 adapter_effect 相符（两处对不上就是文件被改过或不是同一次的结果）。
    没做对照（adapter_effect 为空、各行也没有 contrast）返回 None；不自洽抛 ValueError。"""
    effect, per = reference.get('adapter_effect'), reference.get('per_prompt')
    if not isinstance(per, list) or not all(isinstance(row, dict) for row in per):
        raise ValueError('reference 的 per_prompt 不是对象列表')
    rows = [row.get('contrast') for row in per]
    if effect is None:
        if any(row is not None for row in rows):
            raise ValueError('reference 的 per_prompt 带 contrast 而顶层没有 adapter_effect')
        return None
    if not isinstance(effect, dict) or not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError('reference 的 adapter_effect 与 per_prompt 的 contrast 不成套（对照必须每条提示都做）')
    for row, base in zip(rows, per):
        if (not all(_count(row.get(key)) for key in CONTRAST_COUNTS) or not _count(base.get('positions')) or not _count(base.get('agree'))
                or row['served_adapter'] + row['served_base'] + row['served_neither'] != row['differ']
                or row['served_adapter'] > base['agree']                       # 分歧位置上与带 adapter 的参考相同 → 必是总一致的位置
                or row['served_base'] + row['served_neither'] > base['positions'] - base['agree']):
            raise ValueError(f'提示 {base.get("id")}：contrast 的计数不合法')
    total = {key: sum(row[key] for row in rows) for key in CONTRAST_COUNTS}
    want = dict(positions=total['differ'], served_adapter=total['served_adapter'], served_base=total['served_base'],
                served_neither=total['served_neither'])
    if any(not _count(effect.get(key)) or effect[key] != value for key, value in want.items()):
        raise ValueError('reference 的 adapter_effect 与 per_prompt 的 contrast 合计不符')
    rate = total['served_adapter']/total['differ'] if total['differ'] else None
    got = effect.get('rate')
    if (rate is None) != (got is None) or (rate is not None and not (
            isinstance(got, (int, float)) and not isinstance(got, bool) and math.isclose(got, rate, rel_tol=0, abs_tol=1e-12))):
        raise ValueError('reference 的 adapter_effect.rate 与 served_adapter/positions 不符')
    return total['differ'], total['served_adapter']


def effect_verdict(effect, effect_min_rate, effect_min_positions):
    """分歧位置的两条判据（纯函数，精确有理数比较）。effect = (分歧位置数, 其中与带 adapter 的参考一致的个数)。
    返回 (第 2 条是否满足, 第 3 条是否满足)：分歧位置数 ≥ 下限；有分歧位置 且 一致的比例 ≥ 下限。"""
    positions, agree = effect
    return (positions >= parse_min_positions(effect_min_positions),
            positions > 0 and Fraction(agree, positions) >= parse_min_rate(effect_min_rate, '--effect-min-rate'))


def decide(summary, min_rate, effect_min_rate=None, effect_min_positions=None):
    """判定（精确有理数比较，不受浮点舍入影响）。带 adapter 的检查（summary['adapter_sha256'] 非空）三条都满足才通过：
    1. 有可比位置 且 agree/positions ≥ min_rate；
    2. 分歧位置数 ≥ effect_min_positions；
    3. 分歧位置上服务端输出与带 adapter 的参考一致的比例 ≥ effect_min_rate。
    这时两个下限必填、summary 必须带对照量（adapter_effect），否则抛 ValueError（无法判定，不是"不达标"）。
    只测起点模型的检查只适用第 1 条：五个 effect_* 键为 None，传入的两个下限不使用（记一条 warning）。
    不达标时 message 写明是哪一条。只报告、不参与判定的异常放在 warnings。"""
    threshold = parse_min_rate(min_rate)
    positions, agree = summary['positions'], summary['agree']
    with_adapter = summary.get('adapter_sha256') is not None
    effect = dict.fromkeys(EFFECT_KEYS)
    count_ok = rate_ok = True
    if with_adapter:
        if effect_min_rate is None or effect_min_positions is None:
            raise ValueError('带 adapter 的检查必须给出 --effect-min-rate 与 --effect-min-positions（分歧位置的两个下限，没有默认值）')
        totals = effect_totals(summary)
        if totals is None:
            raise ValueError('带 adapter 的检查必须做对照前向：reference 结果里没有 adapter_effect'
                             '（reference 不要带 --no-contrast-base；流水线里 R2_CHAIN_CHECK_CONTRAST 不得为 0）')
        count_ok, rate_ok = effect_verdict(totals, effect_min_rate, effect_min_positions)
        effect = dict(effect_positions=totals[0], effect_agree=totals[1], effect_rate=totals[1]/totals[0] if totals[0] else None,
                      effect_min_rate=str(effect_min_rate), effect_min_positions=parse_min_positions(effect_min_positions))
    total_ok = positions > 0 and Fraction(agree, positions) >= threshold
    passed = total_ok and count_ok and rate_ok
    warnings = []
    if not with_adapter and (effect_min_rate is not None or effect_min_positions is not None):
        warnings.append('只测起点模型（无 adapter）：分歧位置的两条判据不适用，传入的 --effect-min-rate / --effect-min-positions 未使用')
    if summary.get('prompt_token_mismatches'):
        warnings.append(f'{summary["prompt_token_mismatches"]} 条提示的服务端提示 token 数与本地渲染不同（对话模板或分词不一致）')
    if summary.get('served_sampled_not_top1'):
        warnings.append(f'{summary["served_sampled_not_top1"]} 个位置上服务端实际输出的 token 不是它自己报告的首选 token'
                        '（temperature 0 下不应出现：检查 generation_config 的惩罚项与 logits 处理器）')
    if summary.get('empty_outputs'):
        warnings.append(f'{summary["empty_outputs"]} 条提示的服务端输出为空')
    detail = summary.get('adapter_effect')
    if isinstance(detail, dict):                      # 诊断说明（判定在上面：第 2、3 条）
        if detail.get('positions') == 0:
            warnings.append('带与不带 adapter 的两份参考在所有位置首选相同：这份提示上看不出服务端是否用上了 adapter'
                            '（总一致率对"adapter 没挂上"没有检出力）')
        elif detail.get('served_base', 0) > detail.get('served_adapter', 0):
            warnings.append(f'两份参考首选不同的 {detail["positions"]} 个位置上，服务端输出与"只有基座"相同的有 {detail["served_base"]} 个、'
                            f'与"带 adapter"相同的只有 {detail["served_adapter"]} 个：服务端很可能没有用上 adapter')
    satisfied, failed = [], []
    if positions == 0:
        failed.append('没有任何可比较的位置')
    else:
        text = f'逐位置一致率 {agree}/{positions} = {agree/positions:.6f}'
        (satisfied if total_ok else failed).append(text + (f' ≥ 阈值 {min_rate}' if total_ok else f' < 阈值 {min_rate}'))
    if with_adapter:
        differ, same = effect['effect_positions'], effect['effect_agree']
        if count_ok:
            satisfied.append(f'分歧位置数 {differ} ≥ 下限 {effect["effect_min_positions"]}')
        else:
            failed.append(f'分歧位置数 {differ} < 下限 {effect["effect_min_positions"]}'
                          '（带与不带 adapter 的两份参考首选不同的位置太少，这份提示分辨不出服务端是否用上了 adapter）')
        if differ:
            text = f'分歧位置上与带 adapter 的参考一致 {same}/{differ} = {same/differ:.6f}'
            if rate_ok:
                satisfied.append(text + f' ≥ 下限 {effect_min_rate}')
            else:
                failed.append(text + f' < 下限 {effect_min_rate}（服务端很可能没有用上 adapter）')
        else:
            failed.append('没有分歧位置，分歧位置上的一致率无从计算')
    message = '；'.join(satisfied) + '：通过' if passed else '；'.join(failed) + f'：{INFRA_NOTE}'
    return dict(passed=passed, positions=positions, agree=agree, rate=agree/positions if positions else None,
                min_rate=str(min_rate), **effect, message=message, warnings=warnings)


def reference_totals(reference):
    """reference 结果自身是否自洽（不需要 served 文件）：per_prompt 每行的 positions / agree 是合法计数，合计与顶层的
    positions / agree 相同，rate = agree/positions。返回 (positions, agree)（由 per_prompt 重算）；不自洽抛 ValueError。"""
    if not isinstance(reference, dict):
        raise ValueError('reference 结果不是对象')
    for key in ('positions', 'agree', 'rate', 'per_prompt'):
        if key not in reference:
            raise ValueError(f'reference 结果缺 {key}')
    per = reference['per_prompt']
    if not isinstance(per, list) or not all(isinstance(row, dict) for row in per):
        raise ValueError('reference 的 per_prompt 不是对象列表')
    for row in per:
        if not _count(row.get('positions')) or not _count(row.get('agree')) or row['agree'] > row['positions']:
            raise ValueError(f'提示 {row.get("id")}：positions / agree 不合法')
    positions, agree = sum(row['positions'] for row in per), sum(row['agree'] for row in per)
    if not _count(reference['positions']) or not _count(reference['agree']) or (reference['positions'], reference['agree']) != (positions, agree):
        raise ValueError('reference 的合计与 per_prompt 不符')
    rate = agree/positions if positions else None
    number = isinstance(reference['rate'], (int, float)) and not isinstance(reference['rate'], bool)
    if (rate is None) != (reference['rate'] is None) or (
            rate is not None and not (number and math.isclose(reference['rate'], rate, rel_tol=0, abs_tol=1e-12))):
        raise ValueError('reference 的 rate 与 agree/positions 不符')
    return positions, agree


def check_consistency(served_rows, reference, served_sha256=None, prompts_sha256=None):
    """reference 结果必须确实是对这份 served 输出做的：served 文件摘要、提示 id 及顺序、每条的位置数、合计与 rate 自洽，
    对照量（如有）与各提示的 contrast 合计相符。prompts_sha256（预注册登记的提示文件摘要）给出时一并核对。不自洽即抛 ValueError。"""
    reference_totals(reference)
    effect_totals(reference)
    per = reference['per_prompt']
    if served_sha256 is not None and reference.get('served_sha256') != served_sha256:
        raise ValueError('reference 结果不是对这份 served 文件做的（served_sha256 不符）')
    if prompts_sha256 is not None and reference.get('prompts_sha256') != prompts_sha256:
        raise ValueError('提示文件摘要与指定的 --prompts-sha256 不符（不是登记的那份固定提示）')
    if [row.get('id') for row in per] != [row['id'] for row in served_rows]:
        raise ValueError('reference 与 served 的提示 id（或顺序）不同')
    for row, served in zip(per, served_rows):
        if row.get('positions') != len(served['token_ids']):
            raise ValueError(f'提示 {served["id"]}：reference 的位置数与 served 的 token 数不同')
    return True


_UNSET = object()


def evidence_problems(check, reference, reference_sha256=None, min_rate=None, prompts_sha256=None,
                      adapter_sha256=_UNSET, base_sha256=None, effect_min_rate=None, effect_min_positions=None):
    """验收端用的纯函数：只凭回传包里的 check.json 与 reference.json（served.jsonl 不回传）核对一次链路保真检查的证据。
    返回问题列表（空 = 相符），不抛异常。核对内容：
    1. reference.json 自洽（reference_totals、effect_totals），判定由它重算，须与 check.json 的 passed 及各个计数相同：
       第 1 条 有可比位置 且 agree/positions ≥ check 记录的 min_rate；reference.json 带 adapter 时另有
       第 2 条 分歧位置数 ≥ check 记录的 effect_min_positions、第 3 条 分歧位置上的一致比例 ≥ check 记录的 effect_min_rate
       （都是精确有理数比较），三条都满足才是 passed；这时 check.json 必须有五个 effect_* 键，reference.json 必须带对照量。
       只测起点模型的检查只适用第 1 条，effect_* 键（如有）必须都是 null；
    2. 两份文件互相对得上：served_sha256、prompts_sha256、adapter_sha256、base_sha256 相同；reference_sha256（reference.json 文件字节
       的摘要，由调用方算好传入）给出时须等于 check.json 记录的 reference_sha256；
    3. 与登记值/评测身份相符（给出才比）：min_rate、effect_min_rate（按数值比，'0.98' 与 0.98 相同）、effect_min_positions（整数）、
       prompts_sha256、base_sha256、adapter_sha256（传 None 表示"这次评测不带 adapter"，check 里也必须是 null；不传则不比）。
       两个 effect 下限只在带 adapter 的检查上比（只测起点模型的检查不适用）。
    注意本函数不判断 passed 是否为真——"通过才算数"由调用方决定（它可能还要读 history.jsonl）。"""
    problems = []
    if not isinstance(check, dict):
        return ['check.json 不是对象']
    for key in ('passed', 'positions', 'agree', 'min_rate', 'prompts_sha256', 'served_sha256', 'adapter_sha256', 'base_sha256'):
        if key not in check:
            problems.append(f'check.json 缺 {key}')
    if problems:
        return problems
    if not isinstance(check['passed'], bool):
        problems.append('check.json 的 passed 不是布尔值')
    try:
        threshold = parse_min_rate(check['min_rate'])
    except ValueError as exc:
        return problems + [f'check.json 的 min_rate 不合法：{exc}']
    try:
        positions, agree = reference_totals(reference)
    except ValueError as exc:
        return problems + [f'reference.json 不自洽：{exc}']
    if (check['positions'], check['agree']) != (positions, agree) or isinstance(check['positions'], bool) or isinstance(check['agree'], bool):
        problems.append(f'check.json 的 positions/agree（{check["positions"]}/{check["agree"]}）与 reference.json 重算的（{positions}/{agree}）不同')
    passed = positions > 0 and Fraction(agree, positions) >= threshold
    if isinstance(reference, dict) and reference.get('adapter_sha256') is not None:      # 带 adapter：另有分歧位置的两条判据
        missing = [key for key in EFFECT_KEYS if key not in check]
        if missing:
            return problems + [f'check.json 缺 {"、".join(missing)}（带 adapter 的检查必须有分歧位置的判据）']
        try:
            totals = effect_totals(reference)
        except ValueError as exc:
            return problems + [f'reference.json 不自洽：{exc}']
        if totals is None:
            return problems + ['reference.json 没有对照量（adapter_effect）：带 adapter 的检查必须做对照前向']
        try:
            count_ok, rate_ok = effect_verdict(totals, check['effect_min_rate'], check['effect_min_positions'])
        except ValueError as exc:
            return problems + [f'check.json 的 effect 下限不合法：{exc}']
        if (check['effect_positions'], check['effect_agree']) != totals or isinstance(check['effect_positions'], bool) \
                or isinstance(check['effect_agree'], bool):
            problems.append(f'check.json 的 effect_positions/effect_agree（{check["effect_positions"]}/{check["effect_agree"]}）'
                            f'与 reference.json 重算的（{totals[0]}/{totals[1]}）不同')
        rate, got = (totals[1]/totals[0] if totals[0] else None), check['effect_rate']
        if (rate is None) != (got is None) or (rate is not None and not (
                isinstance(got, (int, float)) and not isinstance(got, bool) and math.isclose(got, rate, rel_tol=0, abs_tol=1e-12))):
            problems.append('check.json 的 effect_rate 与 effect_agree/effect_positions 不符')
        passed = passed and count_ok and rate_ok
        if effect_min_rate is not None:
            try:
                want = parse_min_rate(repr(effect_min_rate) if isinstance(effect_min_rate, float) else effect_min_rate, 'effect_min_rate')
                if want != parse_min_rate(check['effect_min_rate'], 'effect_min_rate'):
                    problems.append(f'check.json 的 effect_min_rate={check["effect_min_rate"]} 不是登记值 {effect_min_rate}')
            except ValueError as exc:
                problems.append(f'登记的 effect_min_rate 不合法：{exc}')
        if effect_min_positions is not None:
            try:
                if parse_min_positions(effect_min_positions, 'effect_min_positions') != parse_min_positions(
                        check['effect_min_positions'], 'effect_min_positions'):
                    problems.append(f'check.json 的 effect_min_positions={check["effect_min_positions"]} 不是登记值 {effect_min_positions}')
            except ValueError as exc:
                problems.append(f'登记的 effect_min_positions 不合法：{exc}')
    else:
        stray = [key for key in EFFECT_KEYS if check.get(key) is not None]
        if stray:
            problems.append(f'只测起点模型的检查不适用分歧位置的判据，check.json 的 {"、".join(stray)} 应为 null')
    if check['passed'] is not passed:
        problems.append(f'check.json 的 passed={check["passed"]} 与按 reference.json 和 check.json 记录的下限重算的 {passed} 不同')
    for key in ('served_sha256', 'prompts_sha256', 'adapter_sha256', 'base_sha256'):
        if check.get(key) != reference.get(key):
            problems.append(f'check.json 与 reference.json 的 {key} 不同')
    if reference_sha256 is not None and check.get('reference_sha256') != reference_sha256:
        problems.append('check.json 记录的 reference_sha256 不是这份 reference.json 的摘要')
    if min_rate is not None:
        try:
            if parse_min_rate(repr(min_rate) if isinstance(min_rate, float) else min_rate) != threshold:
                problems.append(f'check.json 的 min_rate={check["min_rate"]} 不是登记值 {min_rate}')
        except ValueError as exc:
            problems.append(f'登记的 min_rate 不合法：{exc}')
    if prompts_sha256 is not None and check['prompts_sha256'] != prompts_sha256:
        problems.append('check.json 的 prompts_sha256 不是登记的提示文件摘要')
    if base_sha256 is not None and check['base_sha256'] != base_sha256:
        problems.append('check.json 的 base_sha256 与评测身份的基座摘要不同')
    if adapter_sha256 is not _UNSET and check['adapter_sha256'] != adapter_sha256:
        problems.append('check.json 的 adapter_sha256 与评测身份的 adapter 摘要不同')
    return problems


# ---------------- collect：向服务端要贪心输出的 token ----------------

def max_response_length(env=None):
    env = os.environ if env is None else env
    d = json.loads((Path(__file__).resolve().parent/'configs'/'defaults.json').read_text())
    return int(env.get('MAX_RESPONSE_LENGTH') or d['max_response_length'])


def post_chat(body, base_url, key, timeout=600., retries=2):
    """标准库客户端（重试规则同 rl/harness/client.py：429/5xx 与传输错误重试）。不记录、不回显地址与凭据。"""
    request = urllib.request.Request(base_url.rstrip('/') + '/chat/completions', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read(64_000_001))
        except urllib.error.HTTPError as exc:
            if not (exc.code == 429 or exc.code >= 500) or attempt == retries:
                raise RuntimeError(f'chat_http_error（HTTP {exc.code}）') from None
        except (OSError, ValueError):
            if attempt == retries:
                raise RuntimeError('chat_transport_or_response_error') from None
        time.sleep(min(2 ** attempt, 8))


def collect(prompts_path, out_path, workers=1, env=None, post=None, top_logprobs=1):
    """对提示文件里的每条提示发一次请求，按提示文件的顺序写 served.jsonl（原子替换）。post 可注入（单测），缺省 post_chat。"""
    env = os.environ if env is None else env
    post = post_chat if post is None else post
    base_url, model, key = env['OPENAI_BASE_URL'], env['OPENAI_MODEL'], env['OPENAI_API_KEY']
    prompts = parse_prompts(Path(prompts_path).read_text(encoding='utf-8'))
    limit = max_response_length(env)

    def one(prompt):
        parsed = parse_response(post(request_body(model, prompt['messages'], limit, top_logprobs), base_url, key))
        return dict(id=prompt['id'], model=model, max_tokens=limit, **parsed)
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        rows = list(pool.map(one, prompts))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + '.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    temporary.replace(out)
    print(f'链路保真检查 collect：{len(rows)} 条提示、{sum(len(r["token_ids"]) for r in rows)} 个输出 token 写入 {out}', flush=True)
    return rows


# ---------------- reference：PEFT fp32 教师强制前向（重依赖只在 torch_scorer 里 import） ----------------

def reference_rows(prompts, served_rows, scorer):
    """对每条提示调用 scorer(messages, served_token_ids) → dict(prompt_tokens, top1, margins)，与服务端输出逐位置比较。
    scorer 的 top1[i] 是参考模型读完"提示 + 服务端输出的前 i 个 token"后的首选 token；margins[i] 是该位置
    首选 token 的 logit 减去服务端所选 token 的 logit（一致时为 0）。本函数不依赖 torch（scorer 可注入，单测用替身）。
    每条提示一行：id、positions、agree（规格要求），以及 first_disagreement、disagreements（不一致的位置）、
    margins（这些位置的 logit 差）、finish_reason、served_sampled_not_top1、prompt_tokens_reference / _served / _match。
    scorer 另外给出 base_top1（停用 adapter 时的首选，--contrast-base）时，每行多一个 contrast（见 contrast_positions）。"""
    if [p['id'] for p in prompts] != [row['id'] for row in served_rows]:
        raise ValueError('served 文件的提示 id（或顺序）与提示文件不同：不是对这份提示文件 collect 的结果')
    per_prompt = []
    for prompt, served in zip(prompts, served_rows):
        ids = served['token_ids']
        scored = scorer(prompt['messages'], ids)
        result = compare_positions(scored['top1'], ids)
        margins = [float(scored['margins'][i]) for i in result['disagreements']]
        not_top1 = sampled_not_top1(served)
        served_prompt_tokens = served.get('prompt_tokens')
        row = dict(
            id=prompt['id'], positions=result['positions'], agree=result['agree'],
            first_disagreement=result['first_disagreement'], disagreements=result['disagreements'], margins=margins,
            finish_reason=served.get('finish_reason'), served_sampled_not_top1=not_top1,
            prompt_tokens_reference=scored['prompt_tokens'], prompt_tokens_served=served_prompt_tokens,
            prompt_tokens_match=None if served_prompt_tokens is None else served_prompt_tokens == scored['prompt_tokens'])
        if scored.get('base_top1') is not None:          # --contrast-base：停用 adapter 的首选 token（只报告）
            row['contrast'] = contrast_positions(scored['top1'], scored['base_top1'], ids)
        per_prompt.append(row)
    return per_prompt


def choose_device(requested, free_bytes, need_bytes):
    """设备选择（纯函数）。requested 不是 auto → 原样用；auto → 空闲显存最多的那块 GPU（并列取编号小的），前提是它的空闲显存
    不小于 need_bytes；没有 GPU 或都放不下 → cpu。free_bytes：各 GPU 的空闲显存（字节）列表。"""
    if requested and requested != 'auto':
        return requested
    if free_bytes:
        free, negative_index = max((value, -index) for index, value in enumerate(free_bytes))
        if free >= need_bytes:
            return f'cuda:{-negative_index}'
    return 'cpu'


def weight_bytes(base):
    """基座目录里权重文件的总字节数（估算参考模型占用用）。"""
    return sum(f.stat().st_size for f in Path(base).iterdir() if f.is_file() and f.suffix in ('.safetensors', '.bin'))


def pick_device(torch, requested, base):
    """auto：评测服务此时占着一块卡（按 --gpu-memory-utilization 预留显存），参考模型放到空闲显存最多、且放得下的另一块卡上；
    放不下就退到 CPU（慢，但不会因显存不足让检查失败）。fp32 参考模型的占用按"盘上权重大小 × 2 + 8 GB"估（盘上是 bf16）。"""
    free = []
    if (not requested or requested == 'auto') and torch.cuda.is_available():
        free = [torch.cuda.mem_get_info(index)[0] for index in range(torch.cuda.device_count())]
    device = choose_device(requested, free, 2 * weight_bytes(base) + 8 * 2**30)
    if device == 'cpu' and free:
        print(f'链路保真检查 reference：各 GPU 空闲显存 {[round(v / 2**30, 1) for v in free]} GB 都放不下 fp32 参考模型，改用 CPU（慢）',
              flush=True)
    return device


def torch_scorer(base, adapter=None, device='auto', contrast=False):
    """载入参考模型（fp32；有 adapter 时用 peft 挂上，不合并），返回 (scorer, 信息)。torch/transformers/peft 只在这里 import。
    contrast=True 且有 adapter：每条提示另做一次停用 adapter（peft 的 disable_adapter 上下文）的前向，scorer 多返回 base_top1。"""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False, dtype=torch.float32)
    except TypeError:                                    # 旧版 transformers 的参数名
        model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float32)
    versions = dict(torch=torch.__version__, transformers=transformers.__version__)
    if adapter:
        import peft
        model = peft.PeftModel.from_pretrained(model, adapter, local_files_only=True)
        versions['peft'] = peft.__version__
    device = pick_device(torch, device, base)
    model = model.to(device).eval()
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    if dtypes != ['torch.float32']:
        raise ValueError(f'参考模型应全为 fp32，实际参数类型 {dtypes}')
    vocabulary = model.get_input_embeddings().num_embeddings
    with_contrast = bool(contrast and adapter)

    def scorer(messages, served_ids):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(text, add_special_tokens=False)['input_ids']
        if not prompt_ids:
            raise ValueError('提示渲染后没有 token')
        if any(t >= vocabulary for t in served_ids):
            raise ValueError('服务端输出的 token id 超出参考模型词表：基座不是同一个模型')
        if not served_ids:
            return dict(prompt_tokens=len(prompt_ids), top1=[], margins=[], **({'base_top1': []} if with_contrast else {}))
        ids = torch.tensor([prompt_ids + list(served_ids)], device=device)

        def forward():                                   # 位置 len(prompt)-1+i 的 logits 预测服务端输出的第 i 个 token
            with torch.no_grad():
                return model(input_ids=ids).logits[0, len(prompt_ids) - 1:-1].float()
        logits = forward()
        target = torch.tensor(list(served_ids), device=device)
        best = logits.max(-1)
        margins = best.values - logits.gather(-1, target[:, None])[:, 0]
        result = dict(prompt_tokens=len(prompt_ids), top1=best.indices.tolist(), margins=margins.tolist())
        if with_contrast:
            del logits
            with model.disable_adapter():                # 同一个已载入的模型、同一批输入，只是不经过 LoRA 分支 = 只有基座
                result['base_top1'] = forward().argmax(-1).tolist()
        return result
    return scorer, dict(device=str(device), dtype='float32', versions=versions, contrast=with_contrast)


def reference(base, adapter, prompts_path, served_path, out_path, device='auto', scorer_factory=torch_scorer, contrast=False):
    """参考前向并写 reference.json。contrast=True 且给了 adapter：另做停用 adapter 的对照前向（带 adapter 的检查要判定就必须做；
    命令行在给了 --adapter 时缺省就做）。
    base_sha256 取环境里的 R2_BASE_SHA256（pipeline 给出的评测身份）；手工运行、环境里没有时为 None（8 GB 的基座目录不在这里重算）。"""
    from rl.autodl.eval_identity import artifact_digest
    prompts_bytes, served_bytes = Path(prompts_path).read_bytes(), Path(served_path).read_bytes()
    prompts = parse_prompts(prompts_bytes.decode('utf-8'))
    served_rows = parse_served(served_bytes.decode('utf-8'))
    adapter_sha256 = artifact_digest(adapter) if adapter else None
    expected = os.environ.get('R2_ADAPTER_SHA256') or None      # pipeline 给出的评测身份里的 adapter 摘要
    if adapter and expected and expected != adapter_sha256:
        raise ValueError('--adapter 目录的内容摘要与环境里的 R2_ADAPTER_SHA256 不同：参考模型与评测身份不是同一个 adapter')
    if contrast and adapter:
        scorer, info = scorer_factory(base, adapter, device, contrast=True)
    else:
        scorer, info = scorer_factory(base, adapter, device)
    summary = summarize(reference_rows(prompts, served_rows, scorer))
    summary.update(prompts_sha256=sha256_bytes(prompts_bytes), served_sha256=sha256_bytes(served_bytes), base=str(base),
                   base_sha256=os.environ.get('R2_BASE_SHA256') or None, adapter=str(adapter) if adapter else None,
                   adapter_sha256=adapter_sha256, served_model=sorted({str(r.get('model')) for r in served_rows}), **info)
    write_json(out_path, summary)
    rate = '无' if summary['rate'] is None else f'{summary["rate"]:.6f}'
    print(f'链路保真检查 reference：{summary["agree"]}/{summary["positions"]} 个位置一致（rate {rate}），写入 {out_path}', flush=True)
    if summary.get('adapter_effect') is not None:
        effect, reverse = summary['adapter_effect'], summary['base_reference']
        print(f'链路保真检查 reference（对照）：对"只有基座"的参考 {reverse["agree"]}/{reverse["positions"]} 个位置一致；'
              f'分歧位置（两份参考首选不同）{effect["positions"]} 个，其中服务端与带 adapter 的相同 {effect["served_adapter"]} 个、'
              f'与基座的相同 {effect["served_base"]} 个、都不同 {effect["served_neither"]} 个', flush=True)
    return summary


# ---------------- check 与命令行 ----------------

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + '\n')
    temporary.replace(path)


def utc_now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def history_row(stage, exit_code, message, verdict=None, now=None, **known):
    """history.jsonl 的一行（恰好 HISTORY_KEYS）。verdict：check 的判定结果（有判定时）；known：没有判定时已经知道的字段
    （例如 served_sha256、min_rate）。没有的字段一律为 None。"""
    if stage not in HISTORY_STAGES:
        raise ValueError(f'history 的 stage 只能是 {HISTORY_STAGES}')
    unknown = set(known) - set(HISTORY_KEYS)
    if unknown:
        raise ValueError(f'history 不认识的字段：{sorted(unknown)}')
    row = dict.fromkeys(HISTORY_KEYS)
    row.update({key: value for key, value in (verdict or {}).items() if key in HISTORY_KEYS})
    row.update(known)
    row.update(time=now or utc_now(), stage=stage, exit_code=exit_code, message=message)
    if verdict is None:
        row['passed'] = None
    return row


def append_history(path, row):
    """往 history.jsonl 追加一行（只追加、不改已有内容；写完落盘）。"""
    if tuple(row) != HISTORY_KEYS:
        raise ValueError('history 行的键必须恰好是 HISTORY_KEYS（顺序相同）')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return row


def read_history(path):
    """history.jsonl → 行列表（每行的键必须恰好是 HISTORY_KEYS）。文件不存在返回空列表。"""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f'history 第 {number} 行不是 JSON') from None
        if not isinstance(row, dict) or tuple(row) != HISTORY_KEYS or row['stage'] not in HISTORY_STAGES:
            raise ValueError(f'history 第 {number} 行的键或 stage 不对')
        rows.append(row)
    return rows


def _file_digest(path):
    try:
        return sha256_bytes(Path(path).read_bytes())
    except OSError:
        return None


def check(served_path, reference_path, min_rate, out_path=None, prompts_sha256=None, history_path=None,
          effect_min_rate=None, effect_min_positions=None):
    """返回 (判定结果, 退出码)。退出码 0 通过；3 不达标（基础设施问题，不计入先导判据）。输入不自洽或无法判定抛 ValueError
    （命令行退出码 2）。判定见 decide：reference 带 adapter 时三条判据，effect_min_rate / effect_min_positions 必填、reference 必须带
    对照量；只测起点模型时只看总一致率。
    history_path 给出时每次调用都追加一行：有判定（达标或不达标）记判定；没有判定记 passed=None、exit_code=2 后再抛出。
    check.json 只在有判定时写（覆盖上一次的），所以 history 的最后一条 stage='check' 且 passed 非空的行与 check.json 是同一次检查。"""
    known = dict(min_rate=str(min_rate), effect_min_rate=None if effect_min_rate is None else str(effect_min_rate),
                 effect_min_positions=None)
    try:
        if effect_min_positions is not None:            # 先解析它：后面哪一步出错，历史行里都带着已知的下限
            known['effect_min_positions'] = parse_min_positions(effect_min_positions)
        parse_min_rate(min_rate)
        if effect_min_rate is not None:
            parse_min_rate(effect_min_rate, '--effect-min-rate')
        served_bytes = Path(served_path).read_bytes()
        reference_bytes = Path(reference_path).read_bytes()
        try:
            reference_result = json.loads(reference_bytes.decode('utf-8'))
        except ValueError:
            raise ValueError('reference 文件不是 JSON') from None
        check_consistency(parse_served(served_bytes.decode('utf-8')), reference_result, sha256_bytes(served_bytes), prompts_sha256)
        decision = decide(reference_result, min_rate, effect_min_rate, effect_min_positions)
    except (ValueError, OSError) as exc:
        if history_path is not None:
            append_history(history_path, history_row('check', EXIT_INVALID, f'输入不自洽：{exc}', served_sha256=_file_digest(served_path),
                                                     reference_sha256=_file_digest(reference_path), **known))
        if isinstance(exc, OSError):
            raise ValueError(f'读不到输入文件：{exc}') from None
        raise
    verdict = dict(kind=KIND, version=VERSION, **decision)
    verdict.update({key: reference_result.get(key) for key in (
        'prompts', 'prompts_sha256', 'served_sha256', 'base_sha256', 'adapter_sha256', 'served_model', 'min_prompt_rate',
        'max_margin_at_disagreement', 'margin_histogram', 'served_sampled_not_top1', 'prompt_token_mismatches', 'empty_outputs',
        'base_reference', 'adapter_effect')})
    verdict['reference_sha256'] = sha256_bytes(reference_bytes)
    code = 0 if verdict['passed'] else EXIT_BELOW
    if history_path is not None:                     # 先记历史再写 check.json：两者之间崩溃时宁可多一行历史，不丢一次结果
        append_history(history_path, history_row('check', code, verdict['message'], verdict))
    if out_path is not None:
        write_json(out_path, verdict)
    return verdict, code


def main(argv=None):
    p = argparse.ArgumentParser(description='链路保真检查：服务端贪心输出 vs PEFT fp32 参考前向（逐位置首选 token）')
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('collect', help='向服务端要每条提示的贪心输出 token')
    c.add_argument('--prompts', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--workers', type=int, default=1, help='并发请求数（缺省 1：逐条发，结果不受批内组合影响）')
    c.add_argument('--top-logprobs', type=int, default=1,
                   help='每个位置返回的候选数（缺省 1）；取 2 才能判断服务端输出的 token 是不是它自己的首选（不影响输出本身）')
    r = sub.add_parser('reference', help='PEFT fp32 教师强制前向并逐位置比较（需要 torch/transformers/peft）')
    r.add_argument('--base', type=Path, required=True)
    r.add_argument('--adapter', type=Path, help='不给 = 只测基座')
    r.add_argument('--prompts', type=Path, required=True)
    r.add_argument('--served', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--device', default='auto', help='auto（缺省：空闲显存最多的 GPU，否则 CPU）、cuda:N 或 cpu')
    contrast = r.add_mutually_exclusive_group()
    contrast.add_argument('--contrast-base', action='store_true',
                          help='另做一次停用 adapter 的前向：得到分歧位置，check 的第 2、3 条判据要用。给了 --adapter 时缺省就做'
                               '（这个开关可以不写）；不给 --adapter 时没有可对照的 adapter，不起作用')
    contrast.add_argument('--no-contrast-base', action='store_true',
                          help='不做对照前向（只用于排查；这样的 reference 结果 check 无法判定）')
    k = sub.add_parser('check', help='按阈值判定；不达标退出码 3，无法判定退出码 2')
    k.add_argument('--served', type=Path, required=True)
    k.add_argument('--reference', type=Path, required=True)
    k.add_argument('--min-rate', required=True, help='逐位置一致率下限，(0, 1]；没有默认值')
    k.add_argument('--effect-min-rate', help='分歧位置上服务端输出与带 adapter 的参考一致的比例下限，(0, 1]；'
                                             'reference 带 adapter 时必填，没有默认值')
    k.add_argument('--effect-min-positions', help='分歧位置数的下限，正整数；reference 带 adapter 时必填，没有默认值')
    k.add_argument('--prompts-sha256', help='预注册登记的提示文件摘要；给出时核对')
    k.add_argument('--out', type=Path)
    k.add_argument('--history', type=Path, help='每次检查追加一行的历史文件；缺省 = --out 同目录下的 history.jsonl（没有 --out 则不写）')
    a = p.parse_args(argv)
    if a.command == 'collect':
        collect(a.prompts, a.out, a.workers, top_logprobs=a.top_logprobs)
        return 0
    if a.command == 'reference':
        reference(a.base, a.adapter, a.prompts, a.served, a.out, a.device, contrast=bool(a.adapter) and not a.no_contrast_base)
        return 0
    history = a.history if a.history is not None else (a.out.with_name('history.jsonl') if a.out is not None else None)
    try:
        verdict, code = check(a.served, a.reference, a.min_rate, a.out, a.prompts_sha256, history,
                              effect_min_rate=a.effect_min_rate, effect_min_positions=a.effect_min_positions)
    except ValueError as exc:
        print(f'链路保真检查输入不自洽或无法判定：{exc}', file=sys.stderr, flush=True)
        return EXIT_INVALID
    print(json.dumps(verdict, ensure_ascii=False), flush=True)
    if code:
        print(f'链路保真检查未达标：{verdict["message"]}', file=sys.stderr, flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
