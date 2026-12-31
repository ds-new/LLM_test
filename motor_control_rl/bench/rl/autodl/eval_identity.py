"""将评测阶段与模型内容绑定到逐题 HMAC 所覆盖的 manifest。"""
import hashlib
import json
import os
from pathlib import Path
import re


def artifact_digest(root):
    root = Path(root)
    records = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('模型摘要拒绝符号链接；请提供实体模型目录')
        if path.is_file():
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024*1024), b''):
                    h.update(chunk)
            records.append((path.relative_to(root).as_posix(), h.hexdigest()))
    if not records:
        raise ValueError('模型目录为空')
    return hashlib.sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()


# 起点模型（无 adapter）的评测标签。'pre'：v5 的基座评测；'pre-hi'/'pre-lo'/'pre-mf'：v6 的起点模型在三种提示变体下各评一次
# （rl/v6/stages.py：先导 P.evaluate('pre-hi', ...)，主实验三种都评）。四个标签的评测身份相同：阶段 pre、条件 base、无 adapter；
# 提示变体不进评测身份（记在评测清单的 options.variant 与 template 里）。
# v6.2 修 v6.1 的缺陷：此前 'pre-hi' 等在这里抛"非法评测阶段"，正式先导的第一步（模型评测 pre-hi）必然失败。
# configs/eval_model.sh 里"哪些标签不要求 adapter 摘要"的 case 分支与这个元组逐项对应，改一处必须同时改另一处
# （rl/tests/test_v6_2_serving.py 有一致性测试）。
PRE_LABELS = ('pre', 'pre-hi', 'pre-lo', 'pre-mf')
# v6.2 第三轮（R3-3）：原始基座（SFT 之前的 Qwen3-4B-Instruct-2507）在三种提示变体下各评一次，作为必报的背景项。
# 评测身份：阶段 raw、条件 base、无 adapter；基座摘要由调用方给出（pipeline 对 R2_RAW_BASE_PATH 目录算的内容摘要），
# 所以它与 pre-*（基座摘要 = 起点模型 π_SFT）靠阶段与基座摘要两项区分。只在 R2_TASKSET=v6 下可用（from_environment 把关，v5 不变）。
RAW_LABELS = ('raw-hi', 'raw-lo', 'raw-mf')
# 不带 adapter 的评测标签。configs/eval_model.sh 里"哪些标签不要求 adapter 摘要"的 case 分支与这个元组逐项对应。
NO_ADAPTER_LABELS = PRE_LABELS + RAW_LABELS


def expected_identity(label, seed, base_sha256, adapter_sha256=None, run_id=None):
    if not isinstance(run_id,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",run_id):
        raise ValueError("缺少运行身份")
    model_sha256 = base_sha256
    if not re.fullmatch('[0-9a-f]{64}', model_sha256):
        raise ValueError('缺少模型内容摘要')
    # 'smoke'：D11 冒烟链路（v5：merge→serve；v6.2：运行时挂 LoRA 的 serve；→eval dev 每格 1 题）专用标签，
    # 导入端不接受（import_autodl_results.required 不含）。
    condition = ('base' if label in NO_ADAPTER_LABELS else 'C-hi' if label in ('pilot-post', 'smoke')
                 else label.removeprefix('post-').removesuffix('-'+str(seed)))
    if label not in NO_ADAPTER_LABELS + ('pilot-post', 'smoke') and label != 'post-'+condition+'-'+str(seed):
        raise ValueError('非法评测阶段')
    if condition not in ('base', 'C-hi', 'C-lo', 'C-mf-rand', 'C-mf-topk', 'C-lo-KL'):   # v6.4 A1-b
        raise ValueError('非法评测条件')
    if label in PRE_LABELS:
        if adapter_sha256 is not None: raise ValueError('pre 不得有 adapter')
    elif label in RAW_LABELS:
        if adapter_sha256 is not None: raise ValueError('raw（原始基座）不得有 adapter')
    elif not isinstance(adapter_sha256,str) or not re.fullmatch('[0-9a-f]{64}',adapter_sha256):
        raise ValueError('缺少 adapter 摘要')
    stage = ('pre' if label in PRE_LABELS else 'raw' if label in RAW_LABELS
             else {'pilot-post': 'pilot_post', 'smoke': 'smoke'}.get(label, 'post'))
    return dict(run_id=run_id, stage=stage,
                condition=condition, training_seed=int(seed),base_sha256=base_sha256,adapter_sha256=adapter_sha256)


def from_environment():
    label = os.environ['R2_EVAL_STAGE']
    if label in RAW_LABELS and os.environ.get('R2_TASKSET', 'v5') != 'v6':
        raise ValueError('非法评测阶段')        # 原始基座的评测只在 v6（v6.2 第三轮）下有；v5 对这些标签的行为不变（拒绝）
    return expected_identity(label, os.environ['SEED'],
                             os.environ['R2_BASE_SHA256'], os.getenv('R2_ADAPTER_SHA256') or None, os.environ['R2_RUN_ID'])
