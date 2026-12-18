"""F3 LoRA 同步正对照的数据采集：对当前 vLLM 服务（带 adapter 的服务或基座）在 verl 验证落盘的同一批题上贪心生成。
"带 adapter 的服务"：v5 是合并 adapter 后起的服务；v6.2（R2_TASKSET=v6）是运行时挂 LoRA 的服务——请求哪个模型由环境里的
OPENAI_MODEL 决定（pipeline 对带 adapter 的那次给 LoRA 模块名 r2-lora，对基座那次给服务名），本模块不区分。

用法（由 pipeline smoke 阶段在服务就绪后调用；环境同评测：OPENAI_BASE_URL/OPENAI_MODEL/OPENAI_API_KEY）：
  python -m rl.autodl.sync_check collect --validation <运行目录>/validation/<步>.jsonl --out <输出.jsonl>
题目身份取验证落盘的 gts（= 可信引用 ground_truth，ray_trainer.py:_validate 的 sample_gts），在可信端重建题面并用与
训练相同的 render_prompt 生成消息（不使用落盘的 input：verl 以 skip_special_tokens=True 解码，已丢掉对话模板标记）。
vLLM chat 接口按模型自带对话模板 add_generation_prompt 渲染，与 verl RLHFDataset 的 apply_chat_template 相同（未在 GPU 上逐 token 核对）。
贪心（temperature=0）、max_tokens = max_response_length（与 verl val_kwargs do_sample=false 一致，rollout.yaml:123-142）。

v6.1（V93）：R2_TASKSET=v6 时用 v6 的重建与提示——引用按 rl.v6.tasks.reconstruct（只读训练缓存，只许 train/trainval 分区）核对
命名空间与密钥指纹，提示用 rl.v6.prompt.render_prompt(public, 条件)；条件取冒烟训练的提示变体（R2_EVAL_VARIANT，pipeline.evaluate
给出，默认 hi → C-hi，与 pipeline.smoke_stage 训练 C-hi、gen_data 的 hi/val.parquet 相同）。此前这里固定走 v5 的
reward_fn.reconstruct，v6 引用一律报"引用身份不匹配"（2026-12-10 AutoDL 实测，v6 冒烟在此中止）。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from rl.harness import numpy_compat  # noqa: F401  R6：重建 EST 题面前安装 numpy<2 兼容
from rl.harness.client import complete


def max_response_length():
    d = json.loads((Path(__file__).resolve().parent/'configs'/'defaults.json').read_text())
    return int(os.environ.get('MAX_RESPONSE_LENGTH', d['max_response_length']))


def prompt_builder(env=None):
    """返回 gts → 消息列表 的函数。v5：reward_fn.reconstruct + rl.harness.prompt；v6（V93）：rl.v6.tasks + rl.v6.prompt。"""
    env = os.environ if env is None else env
    if env.get('R2_TASKSET', 'v5') == 'v6':
        from rl.v6 import tasks, prompt
        from rl.v6.gen_data import VARIANT_CONDITION
        variant = env.get('R2_EVAL_VARIANT') or 'hi'
        if variant not in VARIANT_CONDITION:
            raise ValueError(f'未知提示变体 {variant}（R2_EVAL_VARIANT）')
        condition = VARIANT_CONDITION[variant]
        tasks.configure()
        return lambda gts: prompt.render_prompt(tasks.reconstruct(gts, splits=tasks.TRAIN_SPLITS)['public'], condition)
    from rl.autodl.reward.reward_fn import reconstruct
    from rl.harness.prompt import render_prompt
    return lambda gts: render_prompt(reconstruct(gts)['public'])


def collect(validation, out, workers=8):
    rows = [json.loads(line) for line in Path(validation).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f'{validation} 没有验证落盘')
    limit = max_response_length()
    messages_of = prompt_builder()

    def one(row):
        output = complete(messages_of(row['gts']), temperature=0., max_tokens=limit, timeout=600.)[0]
        return dict(gts=row['gts'], output=output['content'], finish_reason=output['finish_reason'])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, rows))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + '.tmp')
    temporary.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in results))
    temporary.replace(out)
    print(f'同步正对照：{len(results)} 题写入 {out}', flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--validation', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--workers', type=int, default=8)
    a = p.parse_args(argv)
    from rl.harness.runtime import configure
    configure()
    collect(a.validation, a.out, a.workers)


if __name__ == '__main__':
    main()
