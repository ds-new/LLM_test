#!/usr/bin/env python3
"""只读的事实核对（v6.2 M8，不进训练包）：训练 rollout 采到的 token 有没有落在"前 20 名之外或累计概率 0.8 之外"。

背景：分布口径评测（R16）要求"其余采样参数同训练"。训练侧（verl 0.6.1）把 SamplingParams(temperature=1.0, top_k=-1, top_p=1)
直接传给 vLLM 引擎，模型目录 generation_config.json 里的缺省值（Qwen3：top_k 20、top_p 0.8、temperature 0.7）按源码不参与。
这个脚本用落盘的数据直接验证这一点：如果训练 rollout 实际被截断在 top_k=20 / top_p=0.8 之内，那么被采到的 token 永远在
"前 20 名且累计概率 0.8 之内"；不截断时，被采到的 token 会按概率质量落到这个集合之外。

两种用法（都只读实验目录；--out 写到别处）：

1. 只看落盘（不需要模型、不需要 torch）：
     python rollout_truncation_check.py --dump <运行目录>/rollouts/1.jsonl
   检查落盘里有没有逐 token 的概率信息。verl 0.6.1 的落盘（ray_trainer.py:428-486 的 _dump_generations / _log_rollout_data）每行只有
   input / output（都是 skip_special_tokens=True 解码后的文本）/ gts / score / step 与奖励附带的字段，没有 token id，更没有逐 token 概率；批里的 rollout_log_probs 只有"被采到的那个 token"的
   对数概率，而且 vLLM 0.11.0 缺省的 logprobs_mode 是 raw_logprobs——取自温度与截断之前的原始 logits
   （vllm/v1/sample/sampler.py），所以即便把它落盘、或者去看 training/rollout_probs_diff_* 指标，也看不出有没有截断。
   这种情况下脚本如实报告"只凭落盘做不了"（退出码 4），并提示第 2 种用法。

2. 用模型重算（需要 torch + transformers，GPU 上几分钟；CPU 也能跑少量行）：
     python rollout_truncation_check.py --dump <运行目录>/rollouts/1.jsonl --model <起点模型目录> [--adapter <adapter>]
                                        [--limit 64] [--device auto] [--dtype bfloat16] [--out report.json]
   对每一行，用与训练相同的方式重建提示（rl.autodl.sync_check.prompt_builder：由 gts 里的可信引用重建 public，再渲染成消息；
   所以要在 trusted 根目录、带训练时的环境运行：R2_TASKSET、R2_SECRET_PATH、R2_CACHE_DIR、R2_RUNTIME_DIR，
   以及 R2_EVAL_VARIANT = 该运行的提示变体，C-hi 为 hi），把"提示 + 落盘的回答"做一次教师强制前向，得到每个回答位置上模型的
   完整分布，统计落盘回答的每个 token 在该分布里的名次与"比它更可能的 token 的累计概率"。
   第 1 步的 rollout 是在任何更新之前采的（LoRA 的 B 初值为 0），策略就是起点模型，所以第 1 步不需要 --adapter；
   其它步需要给出当时的 adapter（只有每 SAVE_FREQ 步才有快照）。
   报告：观测到的"集合之外"的 token 数；在"按模型分布不截断地采样"之下这个数的期望（各位置集合外概率质量之和）与标准差；
   以及结论。两点局限写在报告里：(a) 落盘的是解码后的文本，重新分词得到的是规范切分，个别位置可能与当时采到的 token 切分
   不同（会造成少量假的"集合之外"）；(b) 重算用的数值精度（bf16/fp32、是否同一 GPU 内核）与采样时不完全相同，名次恰在
   边界上的 token 可能被算到另一边。两者都只影响个位数的计数，不影响"期望几百个、观测到几百个 / 观测到接近 0 个"的区分。

集合的定义（与 vLLM 的实现一致：先 top-k，再在 top-k 之内按重新归一化的概率做 top-p；对照的是 vLLM v0.11.1 文档页上
vllm/v1/sample/ops/topk_topp_sampler.py 的 apply_top_k_top_p——升序累计概率 ≤ 1 − p 的 token 被去掉、最大的那个总是保留；
v0.11.0 的同一页没有查到，相邻补丁版本）：
  名次 rank = 1 + 概率严格更大的 token 数；mass_above = 这些 token 的概率之和；top20_mass = 前 20 名的概率之和。
  "集合之外" = rank > 20 或 mass_above / top20_mass ≥ 0.8。另按字面口径各报一个数：rank > 20；mass_above ≥ 0.8。
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

EXIT_OK = 0                 # 做了统计，且结论是"与不截断的采样一致"
EXIT_TRUNCATED = 3          # 做了统计，观测与"截断在 top-k/top-p 之内"一致（需要人看）
EXIT_CANNOT = 4             # 只凭落盘做不了（没有逐 token 概率，也没给 --model）
EXIT_INCONCLUSIVE = 5       # 做了统计，但期望的集合外 token 数太少，下不了结论（加大 --limit）
TOP_K, TOP_P = 20, 0.8
PER_TOKEN_HINTS = ('logprob', 'log_prob', 'prob', 'token_id', 'tokens', 'logits')
VERL_DUMP_KEYS = ('input', 'output', 'gts', 'score', 'step')


# ---------------- 纯函数 ----------------

def read_rows(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f'{path} 第 {number} 行不是 JSON') from None
        if not isinstance(row, dict):
            raise ValueError(f'{path} 第 {number} 行不是对象')
        rows.append(row)
    if not rows:
        raise ValueError(f'{path} 没有任何行')
    return rows


def inspect_dump(rows):
    """落盘里有什么（不看内容，只看键与取值类型）。返回 dict(rows, keys, per_token_fields, looks_like_verl_dump, has_distribution)。
    per_token_fields：名字像逐 token 信息、且取值是列表的键；has_distribution：其中有没有"每个位置给出多个候选及其概率"的字段
    （只有这种才够统计名次与累计概率；只有被采到的那个 token 的对数概率不够）。"""
    keys = sorted({key for row in rows for key in row})
    per_token, distribution = [], False
    for key in keys:
        values = [row[key] for row in rows if key in row]
        if not any(hint in key.lower() for hint in PER_TOKEN_HINTS) or not all(isinstance(v, list) for v in values):
            continue
        per_token.append(key)
        first = next((v[0] for v in values if v), None)
        if isinstance(first, (dict, list)) and len(first) >= TOP_K:      # 每个位置至少 20 个候选
            distribution = True
    return dict(rows=len(rows), keys=keys, per_token_fields=per_token, has_distribution=distribution,
                looks_like_verl_dump=all(key in keys for key in VERL_DUMP_KEYS))


def cannot_message(info):
    lines = [f'落盘共 {info["rows"]} 行，键：{", ".join(info["keys"])}。']
    if not info['per_token_fields']:
        lines.append('其中没有任何逐 token 的字段（没有 token id，没有对数概率）。')
    else:
        lines.append(f'逐 token 的字段只有：{", ".join(info["per_token_fields"])}；没有"每个位置的多个候选及其概率"，'
                     '只凭被采到的那个 token 的概率算不出它的名次与累计概率。')
    lines.append('结论：只凭这份落盘，"被采到的 token 是否落在前 20 名之外或累计概率 0.8 之外"做不了。')
    lines.append('可行的替代：加 --model <起点模型目录>，由模型重算每个位置的完整分布后统计（见脚本开头的说明）。')
    return '\n'.join(lines)


def position_stats(probabilities, token):
    """一个位置：probabilities 是模型在该位置的完整分布（长度 = 词表），token 是落盘回答在该位置的 token。
    返回 dict(p, rank, mass_above, top_mass, outside_set_mass)：
    p = 该 token 的概率；rank = 1 + 概率严格更大的 token 数；mass_above = 那些 token 的概率和；top_mass = 前 TOP_K 名的概率和；
    outside_set_mass = 截断集合（先 top-k 再 top-p）之外的概率质量，即不截断采样时"这个位置采到集合外 token"的概率。"""
    p = probabilities[token]
    above = [q for q in probabilities if q > p]
    ordered = sorted(probabilities, reverse=True)
    top = ordered[:TOP_K]
    top_mass = sum(top)
    kept, cumulative = 0.0, 0.0
    for q in top:                                   # top-p 在 top-k 之内按重新归一化的概率做：保留"前面累计 < p"的 token
        if cumulative / top_mass >= TOP_P:
            break
        kept += q
        cumulative += q
    return dict(p=p, rank=1 + len(above), mass_above=sum(above), top_mass=top_mass, outside_set_mass=max(0.0, 1.0 - kept))


def classify(stat):
    """这个位置落盘的 token 在不在截断集合之外。返回 dict(outside_topk, outside_topp_literal, outside_set)。"""
    outside_topk = stat['rank'] > TOP_K
    outside_literal = stat['mass_above'] >= TOP_P
    outside_set = outside_topk or (stat['top_mass'] > 0 and stat['mass_above'] / stat['top_mass'] >= TOP_P)
    return dict(outside_topk=outside_topk, outside_topp_literal=outside_literal, outside_set=outside_set)


def summarize(stats, min_expected=30.0):
    """stats：各位置的 position_stats。返回汇总与结论。
    expected = 不截断采样时集合外 token 数的期望（各位置 outside_set_mass 之和）；sd = 其标准差（各位置独立的伯努利之和）。
    容差 slack = max(3, 0.05·expected)（重新分词与数值精度造成的个位数误差）。结论：
      expected < min_expected                      → inconclusive（信息量不够；缺省 30，保证下面两个区间不重叠）
      observed ≤ slack                             → truncated（与"截断在集合之内"一致）
      |observed − expected| ≤ 4·sd + slack         → untruncated（与不截断一致）
      其它                                         → neither（别的温度或别的截断参数；需要人看）"""
    flags = [classify(s) for s in stats]
    observed = sum(f['outside_set'] for f in flags)
    expected = sum(s['outside_set_mass'] for s in stats)
    sd = math.sqrt(sum(s['outside_set_mass'] * (1 - s['outside_set_mass']) for s in stats))
    slack = max(3.0, 0.05 * expected)
    result = dict(positions=len(stats), observed_outside_set=observed, observed_outside_top20=sum(f['outside_topk'] for f in flags),
                  observed_cumulative_ge_0_8=sum(f['outside_topp_literal'] for f in flags),
                  expected_outside_if_untruncated=expected, sd_if_untruncated=sd, expected_outside_if_truncated=0.0,
                  top_k=TOP_K, top_p=TOP_P)
    if expected < min_expected:
        result.update(verdict='inconclusive', exit_code=EXIT_INCONCLUSIVE,
                      text=f'不截断时期望的集合外 token 数只有 {expected:.1f}（< {min_expected:g}），下不了结论：加大 --limit')
    elif observed <= slack:
        result.update(verdict='truncated', exit_code=EXIT_TRUNCATED,
                      text=f'只观测到 {observed} 个集合外的 token，而不截断采样的期望是 {expected:.1f} ± {sd:.1f}：'
                           '与"采样被截断在 top_k=20 / top_p=0.8 之内"一致——训练 rollout 的采样参数与登记值不符，需要人核对')
    elif abs(observed - expected) <= 4 * sd + slack:
        result.update(verdict='untruncated', exit_code=EXIT_OK,
                      text=f'观测到 {observed} 个集合外的 token；不截断采样的期望是 {expected:.1f} ± {sd:.1f}，'
                           '截断在 top_k=20 / top_p=0.8 之内时应为 0：与"不截断（top_k=-1、top_p=1）"一致')
    else:
        result.update(verdict='neither', exit_code=EXIT_TRUNCATED,
                      text=f'观测到 {observed} 个集合外的 token，不截断采样的期望是 {expected:.1f} ± {sd:.1f}：'
                           '既不像不截断、也不像截断在 top_k=20 / top_p=0.8 之内（可能是别的温度或别的截断参数），需要人核对')
    return result


def pick_rows(rows, limit):
    """均匀取 limit 行（覆盖各族各题，而不是只取文件开头）。limit ≤ 0 或 ≥ 行数 → 全部。"""
    if limit <= 0 or limit >= len(rows):
        return list(range(len(rows)))
    return sorted({(i * len(rows)) // limit for i in range(limit)})


# ---------------- 用模型重算（torch / transformers 只在这里 import） ----------------

def load_model(model_dir, adapter=None, device='auto', dtype='bfloat16'):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    kind = dict(bfloat16=torch.bfloat16, float32=torch.float32)[dtype]
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, dtype=kind)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, torch_dtype=kind)
    if adapter:
        import peft
        model = peft.PeftModel.from_pretrained(model, adapter, local_files_only=True)
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch, tokenizer, model.to(device).eval(), device


def sequence_stats(torch, model, device, prompt_ids, output_ids):
    """教师强制前向：位置 len(prompt)-1+i 的 logits 是回答第 i 个 token 的分布。返回各位置的 position_stats（在 torch 里算）。"""
    if not output_ids:
        return []
    ids = torch.tensor([list(prompt_ids) + list(output_ids)], device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, len(prompt_ids) - 1:-1].float()
    probabilities = torch.softmax(logits, dim=-1)
    target = torch.tensor(list(output_ids), device=device)
    p = probabilities.gather(-1, target[:, None])[:, 0]
    above = probabilities > p[:, None]
    rank = 1 + above.sum(-1)
    mass_above = (probabilities * above).sum(-1)
    top = probabilities.topk(TOP_K, dim=-1).values                       # 已按降序
    top_mass = top.sum(-1)
    before = top.cumsum(-1) - top                                        # 每个 top-k token 之前的累计概率
    kept = (top * (before / top_mass[:, None] < TOP_P)).sum(-1)
    outside = (1.0 - kept).clamp(min=0.0)
    return [dict(p=float(a), rank=int(b), mass_above=float(c), top_mass=float(d), outside_set_mass=float(e))
            for a, b, c, d, e in zip(p.tolist(), rank.tolist(), mass_above.tolist(), top_mass.tolist(), outside.tolist())]


def analyse(rows, indices, torch, tokenizer, model, device, messages_of, min_expected=30.0, examples=10):
    """对选中的行逐条重算。messages_of(gts) → 消息列表（与训练相同的渲染）。返回报告 dict。"""
    stats, per_row, roundtrip_bad, shown = [], [], 0, []
    for index in indices:
        row = rows[index]
        text = tokenizer.apply_chat_template(messages_of(row['gts']), tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(text, add_special_tokens=False)['input_ids']
        output_ids = tokenizer(row['output'], add_special_tokens=False)['input_ids']
        roundtrip = tokenizer.decode(output_ids, skip_special_tokens=True) == row['output']
        roundtrip_bad += not roundtrip
        row_stats = sequence_stats(torch, model, device, prompt_ids, output_ids)
        flags = [classify(s) for s in row_stats]
        per_row.append(dict(row=index, prompt_tokens=len(prompt_ids), output_tokens=len(output_ids), roundtrip_ok=roundtrip,
                            outside_set=sum(f['outside_set'] for f in flags),
                            expected_outside=sum(s['outside_set_mass'] for s in row_stats)))
        for position, (s, f) in enumerate(zip(row_stats, flags)):
            if f['outside_set']:
                shown.append(dict(row=index, position=position, rank=s['rank'], p=s['p'], mass_above=s['mass_above'],
                                  token=tokenizer.decode(output_ids[position:position + 1])))
        stats += row_stats
    report = summarize(stats, min_expected)
    shown.sort(key=lambda item: item['p'])
    report.update(rows_used=len(indices), rows_total=len(rows), retokenization_roundtrip_failures=roundtrip_bad, per_row=per_row,
                  lowest_probability_examples=shown[:examples],
                  caveats=['落盘的是解码后的文本：重新分词是规范切分，个别位置可能与当时采到的 token 切分不同',
                           '重算的数值精度与采样时不完全相同：名次恰在边界上的 token 可能被算到另一边',
                           '回答末尾的结束符没有落盘，不在统计之内'])
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description='训练 rollout 采到的 token 是否落在 top-20 之外或累计概率 0.8 之外（只读）')
    p.add_argument('--dump', type=Path, required=True, help='verl 的 rollout 落盘，例如 <运行目录>/rollouts/1.jsonl')
    p.add_argument('--model', type=Path, help='采样时的模型目录（第 1 步 = 起点模型）；不给则只检查落盘里有没有逐 token 概率')
    p.add_argument('--adapter', type=Path, help='采样时的 LoRA adapter（第 1 步不需要）')
    p.add_argument('--limit', type=int, default=64, help='均匀取多少行重算（缺省 64；0 = 全部）')
    p.add_argument('--device', default='auto')
    p.add_argument('--dtype', choices=('bfloat16', 'float32'), default='bfloat16', help='重算用的精度（缺省 bf16，与 vLLM 引擎相同）')
    p.add_argument('--min-expected', type=float, default=30.0, help='期望的集合外 token 数低于它就不下结论（缺省 30）')
    p.add_argument('--out', type=Path, help='报告写到这里（不要写进实验目录）')
    a = p.parse_args(argv)
    rows = read_rows(a.dump)
    info = inspect_dump(rows)
    print(f'落盘 {a.dump}：{info["rows"]} 行；键 {info["keys"]}')
    if a.model is None:
        if info['has_distribution']:
            print('落盘里有逐位置的候选概率字段：' + ', '.join(info['per_token_fields'])
                  + '。本脚本没有为这种（verl 0.6.1 不会产生的）格式写直接统计，请把字段样例发给框架智能体。')
        else:
            print(cannot_message(info))
        return EXIT_CANNOT
    if not all('gts' in row and 'output' in row for row in rows):
        print('落盘缺 gts 或 output：不是 verl 的 rollout 落盘，无法重建提示', file=sys.stderr)
        return 2
    from rl.autodl.sync_check import prompt_builder      # 与训练相同的提示渲染（需要 trusted 根目录与训练时的环境）
    from rl.harness.runtime import configure
    configure()
    torch, tokenizer, model, device = load_model(a.model, a.adapter, a.device, a.dtype)
    report = analyse(rows, pick_rows(rows, a.limit), torch, tokenizer, model, device, prompt_builder(), a.min_expected)
    report.update(dump=str(a.dump), model=str(a.model), adapter=str(a.adapter) if a.adapter else None, dtype=a.dtype, device=str(device),
                  step=sorted({row.get('step') for row in rows if 'step' in row}),
                  variant=os.environ.get('R2_EVAL_VARIANT') or 'hi')
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('per_row', 'lowest_probability_examples')}, ensure_ascii=False, indent=1))
    print('结论：' + report['text'])
    return report['exit_code']


if __name__ == '__main__':
    sys.exit(main())
