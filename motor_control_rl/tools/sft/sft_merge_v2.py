"""把 SFT LoRA adapter 合并进基座 → 新模型目录（非权重文件逐字节拷贝）+ MERGE_INFO.json。v2：自检在真实答案位置上做。
用法：
  python sft_merge_v2.py --base <基座> --adapter <adapter> --out <新目录> --check-data <sft.jsonl> [--check-n 8] [--tol-top1 0.98]
  python sft_merge_v2.py --base <基座> --adapter <adapter> --merged <已有合并目录> --check-only --report <结果.json> --check-data <sft.jsonl>
自检（v1 是一条 41 个 token 的人造提示、全部位置都比）：从 --check-data（SFT 数据格式，每行 {"messages": [..., 助手回答]}）里
等间隔取 --check-n 条真实"提示+参考答案"，序列 = 生成提示 + 答案 + <|im_end|>（与 sft_train.py 相同），只在答案位置（含结尾的
<|im_end|>）上比较"合并前（基座+adapter，PEFT，合并精度）"与"合并后（从盘上重新载入，存盘精度）"的首选 token。
通过 = 一致率 ≥ --tol-top1（缺省 0.98）且最大 logit 差 < adapter 效应最大值。每条提示的一致位置数/总位置数、最大 logit 差、
adapter 效应最大值写进 MERGE_INFO.json 的 check.per_prompt；不一致的位置另记合并前首选与次选的 logit 差（很小 = 并列翻转）。
--check-only：不合并、不写合并目录（目录摘要可能已登记），只对已有合并目录做自检，结果写到 --report。
合并本身与 v1 相同、始终在 CPU 上做；--device 只决定自检前向在哪里跑（真实提示几千 token，CPU 上每次前向要几分钟）。
内存：每条自检提示要暂存答案位置的全词表 logits，约 答案 token 数 × 词表 × 4 字节（450 × 15 万 ≈ 0.27 GB）。
退出码：0 自检通过；3 自检未达标（合并目录照常写出）。"""
import argparse, hashlib, json, shutil, sys, time
from fractions import Fraction
from pathlib import Path


def digest(root):   # 与 rl/autodl/eval_identity.artifact_digest 同一算法（分块读，不把几 GB 的分片整个读进内存）
    root, rec = Path(root), []
    for f in sorted(root.rglob('*')):
        if f.is_symlink(): raise ValueError(f'{root} 里有符号链接：{f}')
        if f.is_file():
            h = hashlib.sha256()
            with f.open('rb') as s:
                for chunk in iter(lambda: s.read(1 << 20), b''): h.update(chunk)
            rec.append((f.relative_to(root).as_posix(), h.hexdigest()))
    if not rec: raise ValueError(f'{root} 是空目录')
    return hashlib.sha256(json.dumps(rec, separators=(',', ':')).encode()).hexdigest()


def is_weight_file(name):   # 权重文件不拷贝（由 save_pretrained 写出）；其余（分词器、模板、config、generation_config）逐字节拷贝
    return name.endswith(('.safetensors', '.bin', '.pt', '.index.json'))


def pick_rows(total, n):
    """从 total 行里等间隔取 n 行的下标（含首尾；n ≥ total 时全取）。"""
    if total < 1 or n < 1: raise ValueError('自检数据为空或 --check-n < 1')
    if n >= total: return list(range(total))
    return [0] if n == 1 else sorted({round(i * (total - 1) / (n - 1)) for i in range(n)})


def load_rows(text, n):
    """自检数据（jsonl 文本）→ [(行下标, messages)]。每行的 messages 最后一条必须是助手的参考答案，前面是提示。"""
    lines = [l for l in text.splitlines() if l.strip()]
    rows = []
    for i in pick_rows(len(lines), n):
        m = json.loads(lines[i]).get('messages')
        if (not isinstance(m, list) or len(m) < 2 or m[-1].get('role') != 'assistant' or any(x.get('role') == 'assistant' for x in m[:-1])
                or not all(isinstance(x.get('content'), str) and x['content'] for x in m)):
            raise ValueError(f'自检数据第 {i} 行：messages 应为若干条提示 + 最后一条非空的助手回答')
        rows.append((i, m))
    return rows


def answer_span(prompt_tokens, total_tokens):
    """预测答案 token 的 logits 位置 [起, 止)：位置 p 的 logits 预测第 p+1 个 token，答案占第 prompt_tokens … total_tokens-1 个。"""
    if not 0 < prompt_tokens < total_tokens: raise ValueError('序列里没有答案 token')
    return prompt_tokens - 1, total_tokens - 1


def compare_top1(before, after):
    """逐位置比较合并前后的首选 token → dict(positions, agree, disagreements)。"""
    if len(before) != len(after): raise ValueError('合并前后的位置数不同')
    bad = [i for i, (x, y) in enumerate(zip(before, after)) if x != y]
    return dict(positions=len(before), agree=len(before) - len(bad), disagreements=bad)


def summarize(per_prompt, tol):
    """汇总各条提示 → 一致率、最大 logit 差、adapter 效应最大值与是否通过（一致率用精确有理数与阈值比较）。"""
    pos, agree = sum(r['positions'] for r in per_prompt), sum(r['agree'] for r in per_prompt)
    if pos < 1: raise ValueError('没有可比较的答案位置')
    diff = max(r['max_abs_logit_diff'] for r in per_prompt)
    eff = max(r['adapter_effect_max_abs'] for r in per_prompt)
    ok = Fraction(agree, pos) >= Fraction(str(tol)) and diff < max(eff, 1e-6)
    return dict(kind='答案位置（含结尾 <|im_end|>）上合并前后首选 token 的一致率', prompts=len(per_prompt), positions=pos, agree=agree,
                top1_agreement=agree / pos, tol_top1=tol, max_abs_logit_diff_merged_vs_peft=diff, adapter_effect_max_abs=eff,
                ok=bool(ok), per_prompt=per_prompt)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True); p.add_argument('--adapter', required=True); p.add_argument('--out'); p.add_argument('--merged')
    p.add_argument('--check-only', action='store_true'); p.add_argument('--report')
    p.add_argument('--check-data', required=True); p.add_argument('--check-n', type=int, default=8)
    p.add_argument('--tol-top1', type=float, default=0.98); p.add_argument('--max-len', type=int, default=6400)
    p.add_argument('--merge-dtype', default='float32', choices=['float32', 'bfloat16']); p.add_argument('--save-dtype', default='bfloat16')
    p.add_argument('--device', default='auto'); p.add_argument('--end-token', default='<|im_end|>')
    a = p.parse_args(argv)
    if (not (a.merged and a.report) or a.out) if a.check_only else (not a.out or a.merged or a.report):
        p.error('合并：只给 --out；只自检：给 --check-only --merged --report、不给 --out（两种用法不能混用）')
    base, adp, out = Path(a.base), Path(a.adapter), Path(a.merged if a.check_only else a.out)
    data = Path(a.check_data).read_bytes()
    rows = load_rows(data.decode('utf-8'), a.check_n)
    if a.check_only:
        if not (out / 'config.json').is_file(): sys.exit(f'{out} 不是模型目录')
    else:
        out.mkdir(parents=True, exist_ok=False)
    import torch, transformers, peft
    from transformers import AutoModelForCausalLM, AutoTokenizer
    bd, ad = digest(base), digest(adp)
    md, sd = getattr(torch, a.merge_dtype), getattr(torch, a.save_dtype)
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    end = tok.convert_tokens_to_ids(a.end_token)
    if not isinstance(end, int) or end == tok.unk_token_id: sys.exit('分词器里没有结束 token ' + a.end_token)
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
    seqs = []
    for i, m in rows:   # 序列构造与 sft_train.py 相同：生成提示 + 答案 + 结束 token
        pid = enc(tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True))
        ids = pid + enc(m[-1]['content']) + [end]
        if len(ids) > a.max_len: sys.exit(f'自检数据第 {i} 行 {len(ids)} 个 token，超过 --max-len（不截断）')
        seqs.append((i, len(pid), ids))

    def span_logits(model, n_prompt, ids):
        s, e = answer_span(n_prompt, len(ids))
        with torch.no_grad(): return model(torch.tensor([ids], device=dev)).logits[0, s:e].float().cpu()
    m = AutoModelForCausalLM.from_pretrained(base, dtype=md, local_files_only=True)
    m = peft.PeftModel.from_pretrained(m, adp, local_files_only=True).eval().to(dev)
    ref, eff = [], []
    for _, n_prompt, ids in seqs:
        r = span_logits(m, n_prompt, ids)
        with m.disable_adapter(): b0 = span_logits(m, n_prompt, ids)
        ref.append(r); eff.append((r - b0).abs().max().item())
    if not a.check_only:
        merged = m.to('cpu').merge_and_unload().to(sd)   # 合并始终在 CPU 上做（与 v1 相同）
        merged.save_pretrained(out, safe_serialization=True, max_shard_size='5GB')
        del merged
        for f in base.iterdir():
            if f.is_file() and not is_weight_file(f.name): shutil.copyfile(f, out / f.name)
    del m
    r = AutoModelForCausalLM.from_pretrained(out, dtype=sd, local_files_only=True).eval().to(dev)
    per = []
    for (i, n_prompt, ids), before, e in zip(seqs, ref, eff):
        after = span_logits(r, n_prompt, ids)
        c = compare_top1(before.argmax(-1).tolist(), after.argmax(-1).tolist())
        top2 = before.topk(2, -1).values
        per.append(dict(row=i, prompt_tokens=n_prompt, positions=c['positions'], agree=c['agree'],
                        max_abs_logit_diff=(after - before).abs().max().item(), adapter_effect_max_abs=e,
                        disagreements=[dict(pos=j, top2_margin_before=(top2[j, 0] - top2[j, 1]).item()) for j in c['disagreements'][:20]]))
    check = dict(summarize(per, a.tol_top1), data=str(a.check_data), data_sha256=hashlib.sha256(data).hexdigest(), device=dev)
    info = dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), base=str(base), base_digest=bd, adapter=str(adp), adapter_digest=ad,
                adapter_config=json.loads((adp / 'adapter_config.json').read_text()), merge_dtype=a.merge_dtype, save_dtype=a.save_dtype,
                digest_algo='rl/autodl/eval_identity.artifact_digest', check=check,
                versions=dict(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__))
    if a.check_only:
        Path(a.report).write_text(json.dumps(dict(info, merged=str(out), merged_digest=digest(out), check_only=True), indent=2, ensure_ascii=False))
    else:
        (out / 'MERGE_INFO.json').write_text(json.dumps(info, indent=2, ensure_ascii=False))
    brief = {k: v for k, v in check.items() if k != 'per_prompt'}
    print(json.dumps(brief, ensure_ascii=False), '每条提示 一致/总数：', [f"{x['agree']}/{x['positions']}" for x in per],
          '' if a.check_only else 'merged_digest(含 MERGE_INFO)= ' + digest(out))
    return 0 if check['ok'] else 3


if __name__ == '__main__':
    sys.exit(main())
