"""启动 vLLM 0.11.0 的 OpenAI 兼容服务（评测用）。

与训练同一推理栈（D1；vLLM 0.11.0 与 sglang 0.5.x 不能同 venv 混用的问题因此消失）。
- 服务名 = OPENAI_MODEL：vLLM 会拒绝 model 名不匹配的请求（SGLang 不校验）。
- 不传 --generation-config：保持默认 auto，停止符与训练 rollout 一致（generation_config 的全部 eos_token_id）；
  评测请求显式 temperature=0（rl/harness/client.py），模型默认采样参数对贪心解码无影响。
  注意（v6.2 的分布口径，temperature 1.0）：auto 下，请求里没有给出的采样参数取模型目录 generation_config.json 里的值，
  不是 vLLM 自身的缺省。起点模型的 generation_config.json 是 temperature 0.7、top_k 20、top_p 0.8（2026-12-17 服务器核对，
  启动日志 "Using default chat sampling params from model: ..."），而训练 rollout 由 verl 直接给 temperature 1.0、top_k -1、top_p 1，
  不经过这一层。处置（决策智能体 2026-12-17）：分布口径的请求由评测端显式带 top_p=1.0、top_k=-1（rl/harness/client.py 与
  rl/v6/eval.py），本文件不加 --generation-config / --override-generation-config。贪心（temperature 0）与 top_k / top_p 无关，
  generation_config 里没有 repetition_penalty，旧口径不受影响。
- 默认单卡（R2_SERVE_TP=1）：4B bf16 单卡可放，评测输出短；需要时 R2_SERVE_DP 开多副本。

v5（R2_TASKSET 不是 v6）：适配器先由外部合并进权重（merge_adapter.py），这里只起合并后的模型；参数与 v6.1 相同。

v6（v6.2 起）：不再合并，adapter 由 vLLM 在运行时挂载。
- 基座 = R2_EVAL_MODEL_PATH（pipeline 给的是 MODEL_PATH，即起点模型）。一律带 `--enable-lora --max-lora-rank <defaults.json 的 lora_rank>`，
  起点模型的评测（不挂 adapter）也带，使带与不带 adapter 的评测用同一套服务参数。
- R2_ADAPTER_PATH 非空时再加 `--lora-modules <R2_LORA_NAME>=<R2_ADAPTER_PATH>`。请求里把 model 写成 R2_LORA_NAME 才用到 adapter，
  写成服务名（OPENAI_MODEL）得到的是基座；所以两个名字不得相同（相同时带 adapter 的评测会不声不响地评到基座上）。
- 参数写法 `--enable-lora --max-lora-rank 64 --lora-modules 名=目录` 于 2026-12-17 在服务器上对 vLLM 0.11.0 手工验证过。
  `名=目录` 按"恰好一个等号、不含逗号"解析（含逗号时 vLLM 改按 JSON 解析），所以目录路径里不得有 `=` 或 `,`。
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

MODULE = 'vllm.entrypoints.openai.api_server'
LORA_NAME_PATTERN = r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}'


def lora_arguments(env, defaults):
    """v6 的运行时 LoRA 参数（字典；值为 None 的键是不带值的开关）。不挂 adapter 时只有前两项。"""
    args = {'--enable-lora': None, '--max-lora-rank': str(int(defaults['lora_rank']))}
    adapter = env.get('R2_ADAPTER_PATH') or ''
    if not adapter:
        return args
    name = env.get('R2_LORA_NAME') or ''
    if not re.fullmatch(LORA_NAME_PATTERN, name):
        raise ValueError('挂载 adapter（R2_ADAPTER_PATH 非空）需要合法的 LoRA 模块名 R2_LORA_NAME（字母数字开头，只含字母数字与 _ . -）')
    if name == env['OPENAI_MODEL']:
        raise ValueError('LoRA 模块名 R2_LORA_NAME 不得与服务名 OPENAI_MODEL 相同：重名时按该名字发的请求得到的是基座，adapter 不会生效')
    if '=' in adapter or ',' in adapter:
        raise ValueError('adapter 目录路径不得含 "=" 或 ","（vLLM 的 --lora-modules 名=目录 写法无法解析）')
    args['--lora-modules'] = name + '=' + adapter
    return args


def arguments(env=os.environ):
    d = json.loads((Path(__file__).resolve().parent/'configs'/'defaults.json').read_text())
    if env.get('R2_TASKSET', 'v5') == 'v6':                       # V38/V67：只许 4096 或 5120
        from rl.v6.settings import max_prompt_length as _v6_limit
        prompt = _v6_limit(env)
    else:
        prompt = int(env.get('MAX_PROMPT_LENGTH', d['max_prompt_length']))
    max_len = prompt + int(env.get('MAX_RESPONSE_LENGTH', d['max_response_length']))
    args = {'--model': env['R2_EVAL_MODEL_PATH'], '--served-model-name': env['OPENAI_MODEL'],
            '--host': env['R2_SERVE_HOST'], '--port': env['R2_SERVE_PORT'], '--api-key': env['OPENAI_API_KEY'],
            '--tensor-parallel-size': env.get('R2_SERVE_TP', '1'), '--data-parallel-size': env.get('R2_SERVE_DP', '1'),
            '--max-model-len': str(max_len), '--gpu-memory-utilization': env.get('R2_SERVE_GMU', '0.85'),
            '--seed': env.get('SEED', '42')}
    if env.get('R2_TASKSET', 'v5') == 'v6':                       # v6.2：运行时 LoRA；v5 不加任何参数
        args.update(lora_arguments(env, d))
    return args


def command_line(args):
    """参数字典 → 命令行片段。值为 None 的键是不带值的开关（如 --enable-lora），只输出键；其余输出"键 值"。
    （v6.1 把字典一律按"键 值"成对展开，放不进无值开关。）"""
    out = []
    for key, value in args.items():
        if value is None:
            out.append(key)
        elif isinstance(value, str):
            out.extend((key, value))
        else:
            raise TypeError(f'服务参数 {key} 的值必须是字符串或 None（无值开关）')
    return out


def check_cli(help_text, args):
    """用安装版本的完整 CLI 帮助核对每个要传的参数都存在（含 v6 的三个 LoRA 参数）；缺任何一个即报错，不带着未知参数启动。"""
    for key in args:
        if key not in help_text:
            raise RuntimeError('vLLM CLI 缺少 '+key)


def main():
    # 不保存端点/密钥；用安装版本的完整 CLI 帮助（vLLM 0.11 默认 --help 只列分组，需 --help=all）核对参数存在。
    help_text=subprocess.check_output([sys.executable,'-m',MODULE,'--help=all'],text=True)
    args=arguments()
    check_cli(help_text,args)
    os.execv(sys.executable,[sys.executable,'-m',MODULE,*command_line(args)])


if __name__=='__main__':
    main()
