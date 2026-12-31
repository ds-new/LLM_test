"""D6 磁盘预算与启动前空间检查（数据盘 50 GB、系统盘约 25 GB 可用）。

数值是按源码/审查估算的上界（未实测，冒烟时用 `du -sh` 校准，见 AUTODL_CHECKLIST.md）。
check(stage) 在每个阶段启动前调用：剩余空间不足即抛错停止，不在中途写满。
另：同一实验目录下只有当前运行目录可以有可恢复检查点（其他运行目录还有 FSDP 分片时拒绝开始新训练，先 prune）。
F1：R2_KEEP_CKPTS=2（同一运行目录两份检查点并存：先写新、核验、再删旧）是否允许由这里的预算决定——train/smoke 预算
多加一份检查点（18.2 GB），剩余空间不足即拒绝并提示改用 1 或扩容（不静默降级）。50 GB 数据盘放不下 2 份（见 peak_estimates）。

v6.2 的正式训练固定 R2_KEEP_CKPTS=2（launch.check_keep_v62：KEEP=1 时保存窗口内崩溃只能从头重训，与训练中断规则冲突），
train 阶段的预检按两份检查点并存算：train_need_gb(2) = 50.4 GB，单个运行自身的峰值 run_peak_gb(2) = 42.4 GB。
v6.2（R2_TASKSET=v6）的评测不再把 adapter 合并成临时模型目录：vLLM 起基座、运行时挂 LoRA（rl/autodl/pipeline.py 的
evaluate_runtime_lora），带不带 adapter 的评测都按 eval_base 预检，评测期不占"合并评测临时模型"那 8.1 GB；
eval_merged 与 MERGED 只给 v5（合并后起服务）用。v6.2 另多出分布口径的评测输出（<名>-t1，每题 8 个回答）与链路保真检查的
小文件（chain-check/），量级见 BUDGET。
"""
import argparse
import json
import os
from pathlib import Path
import shutil

GB = 10**9
DATA_DISK = '/root/autodl-tmp'
SYSTEM_DISK = '/'

# (内容, 位置, 估计 GB, 处理方式) —— README_AUTODL「磁盘预算」表由此生成，改数值只改这里。
BUDGET = [
    ('Qwen3-4B-Instruct-2507 基座（bf16 safetensors + tokenizer）', 'data', 8.1, '常驻'),
    ('训练/验证 parquet + 清单', 'data', 0.1, '常驻'),
    ('EST 题面缓存 R2_CACHE_DIR', 'data', 0.1, '常驻，禁止删除'),
    ('环境记录 r2-env（pins/freeze/pip check）', 'data', 0.05, '常驻，随结果回传'),
    ('L3 编译缓存 $R2_RUNTIME_DIR/cache', 'data', 4.0, '约 72 KB/次 L3，C-hi 150 步约 3.7 GB；每个阶段结束后删除'),
    ('可恢复检查点（fp32 基座分片 + LoRA + Adam + adapter）', 'data', 18.2,
     '每份的大小；同时至多 R2_KEEP_CKPTS 份——v5 缺省 1 份，v6.2 的正式训练固定 2 份（36.4 GB：先写新、核验、再删旧）；条件结束核验后 prune'),
    ('adapter 快照 adapters/step_N（每 50 步，0.53 GB/个）', 'data', 1.6, '每个 150 步条件 3 个（50/100/150）；final_adapter 硬链接不重复占盘'),
    ('rollout/验证落盘 + 指标 + 账本 + 日志（每个运行）', 'data', 0.4, '常驻，随结果回传'),
    ('评测输出（每阶段 1200 题）', 'data', 0.05, '常驻'),
    ('分布口径评测输出 <名>-t1 与链路检查 chain-check/（只有 v6.2：每题 8 个回答，含原始回答）', 'data', 0.6,
     '全部评测合计的估算（未实测）；常驻，随结果回传（chain-check 的 served.jsonl 不回传）'),
    ('合并评测临时模型 r2-eval-*（只有 v5；v6.2 运行时挂 LoRA，不生成）', 'data', 8.1, '只在 v5 评测期间存在（先 prune 再合并）'),
    ('数据盘安全余量（watchdog 低于即停）', 'data', 8.0, '—'),
    ('venv 叠加层 /root/r2-venv（vllm/xformers/cupy/numba 等）', 'system', 3.5, '常驻；--no-cache-dir'),
    ('Ray /tmp/ray 会话日志 + triton/vLLM/torch 编译缓存 ~/.cache', 'system', 3.0, '条件之间可删旧 Ray 会话'),
    ('系统盘安全余量（watchdog 低于即停）', 'system', 3.0, '—'),
]
DATA_MARGIN = 8.0
SYSTEM_MARGIN = 3.0
CHECKPOINT = 18.2
RUNTIME_CACHE = 4.0
ADAPTERS = 1.6
RUN_LOGS = 0.4
MERGED = 8.1                # v5 合并评测的临时模型目录；v6.2 不用
DIST_OUTPUTS = 0.6          # v6.2 分布口径评测输出与链路检查文件（全部评测合计，估算）

# 每个阶段启动前需要的空余（GB）；训练类阶段如在同一运行目录续跑，会扣除该目录已有检查点（轮换时先删）。
STAGE_DATA_GB = {
    'train': CHECKPOINT + RUNTIME_CACHE + ADAPTERS + RUN_LOGS + DATA_MARGIN,   # 32.2
    'smoke': CHECKPOINT + 1.0 + 2*0.53 + RUN_LOGS + DATA_MARGIN,              # 冒烟 4 步编译缓存很小
    'eval_merged': MERGED + 0.1 + DATA_MARGIN,                                # v5：带 adapter 的评测（先合并成临时模型）
    'eval_base': 0.1 + DATA_MARGIN,                                           # v5 的基座评测；v6.2 的全部评测（运行时挂 LoRA，不合并）
    'gen_data': 0.3 + DATA_MARGIN,
}
STAGE_SYSTEM_GB = {stage: SYSTEM_MARGIN + 2.0 for stage in STAGE_DATA_GB}


def train_need_gb(keep=1, stage='train'):
    """训练类阶段启动前需要的数据盘空余（GB，未扣除本运行目录已有检查点）。"""
    return STAGE_DATA_GB[stage] + (keep - 1)*CHECKPOINT


def run_peak_gb(keep=1):
    """单个 150 步训练运行自身在数据盘上的峰值占用（GB，不含安全余量、不含常驻的模型与数据）：keep 份检查点 + L3 编译缓存 +
    adapter 快照 + 落盘/指标/账本/日志。keep=2（v6.2 的正式训练）：2×18.2 + 4.0 + 1.6 + 0.4 = 42.4；启动前要求的空余 =
    它 + 8 GB 余量 = train_need_gb(2) = 50.4。运行结束 prune 之后留下 2.0（adapter 快照 + 日志）。都是估算上界。"""
    return keep*CHECKPOINT + RUNTIME_CACHE + ADAPTERS + RUN_LOGS


def table_markdown():
    rows = ['|内容|位置|估计 GB|处理|', '|---|---|---:|---|']
    for name, where, size, note in BUDGET:
        rows.append(f'|{name}|{"数据盘" if where == "data" else "系统盘"}|{size}|{note}|')
    return '\n'.join(rows)


def peak_estimates(keep=1):
    """数据盘峰值（GB，不含余量）：训练中、评测中。keep=R2_KEEP_CKPTS。
    eval 是 v5（合并评测，多一份 8.1 GB 的临时模型）；eval_runtime_lora 是 v6.2（运行时挂 LoRA，不合并；加上分布口径输出的估算）。"""
    resident = 8.1 + 0.1 + 0.1 + 0.05 + 0.53          # 含冒烟留下的 final_adapter
    previous_runs = 0.53 + 3*(ADAPTERS + RUN_LOGS)   # 最坏时刻 = 第 4 个条件训练中：先导 + 前 3 个条件留下的 adapter 与日志
    return dict(train=round(resident + previous_runs + keep*CHECKPOINT + RUNTIME_CACHE + ADAPTERS + RUN_LOGS, 1),
                eval=round(resident + previous_runs + MERGED + 0.1, 1),
                eval_runtime_lora=round(resident + previous_runs + DIST_OUTPUTS + 0.1, 1))


def checkpoint_bytes(run_dir):
    from rl.autodl.prune import shard_files
    return sum(p.stat().st_size for p in shard_files(run_dir)) if run_dir else 0


def other_resumable(experiment_dir, run_dir=None):
    """实验目录下（不含 run_dir 本身）仍有 FSDP 分片的运行目录。"""
    from rl.autodl.prune import has_resumable
    if not experiment_dir or not Path(experiment_dir).is_dir():
        return []
    current = Path(run_dir).resolve() if run_dir else None
    return sorted(str(p) for p in Path(experiment_dir).iterdir()
                  if p.is_dir() and p.resolve() != current and has_resumable(p))


def check(stage, run_dir=None, experiment_dir=None, data_disk=None, system_disk=None, usage=shutil.disk_usage, keep=None):
    """不足即抛 RuntimeError；返回检查记录。usage 可注入（单测）。keep 默认取 R2_KEEP_CKPTS（只影响 train/smoke）。"""
    if stage not in STAGE_DATA_GB:
        raise ValueError('未知阶段 ' + stage)
    if keep is None:
        from rl.autodl.prune import checkpoint_keep
        keep = checkpoint_keep()
    data_disk = data_disk or os.environ.get('R2_DATA_DISK', DATA_DISK)
    system_disk = system_disk or os.environ.get('R2_SYSTEM_DISK', SYSTEM_DISK)
    need = STAGE_DATA_GB[stage]
    if stage in ('train', 'smoke'):
        others = other_resumable(experiment_dir, run_dir)
        if others:
            raise RuntimeError('D6：同时至多 1 个可恢复检查点，以下运行目录仍有 FSDP 分片，先核验并 prune：' + ', '.join(others))
        need = max(DATA_MARGIN, train_need_gb(keep, stage) - checkpoint_bytes(run_dir)/GB)
    free = usage(data_disk).free/GB
    free_system = usage(system_disk).free/GB
    record = dict(stage=stage, keep=keep if stage in ('train', 'smoke') else None, data_disk=data_disk, data_free_gb=round(free, 2), data_need_gb=round(need, 2),
                  system_disk=system_disk, system_free_gb=round(free_system, 2), system_need_gb=STAGE_SYSTEM_GB[stage])
    problems = []
    if free < need:
        v62 = os.environ.get('R2_TASKSET', 'v5') == 'v6' and stage == 'train'
        advice = ('v6.2 的正式训练固定 2 份，不得改成 1：先清理旧产物或扩容数据盘' if v62 else '改用 R2_KEEP_CKPTS=1 或扩容数据盘')
        problems.append(f'数据盘 {data_disk} 剩余 {free:.1f} GB < 阶段 {stage} 预算 {need:.1f} GB' +
                        (f'（R2_KEEP_CKPTS=2 需多一份检查点 {CHECKPOINT} GB；{advice}）'
                         if keep == 2 and stage in ('train', 'smoke') else ''))
    if free_system < STAGE_SYSTEM_GB[stage]:
        problems.append(f'系统盘 {system_disk} 剩余 {free_system:.1f} GB < {STAGE_SYSTEM_GB[stage]:.1f} GB')
    if problems:
        raise RuntimeError('磁盘预检失败（D6，见 README_AUTODL 磁盘预算表）：' + '；'.join(problems))
    return record


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=sorted(STAGE_DATA_GB))
    p.add_argument('--table', action='store_true')
    a = p.parse_args(argv)
    if a.table:
        print(table_markdown())
        print(json.dumps(dict(peak_gb=peak_estimates(), peak_gb_keep2=peak_estimates(2),
                              run_peak_gb=dict(keep1=round(run_peak_gb(1), 1), keep2=round(run_peak_gb(2), 1)),
                              train_need_gb=dict(keep1=round(train_need_gb(1), 1), keep2=round(train_need_gb(2), 1))), ensure_ascii=False))
    if a.stage:
        print(json.dumps(check(a.stage, os.environ.get('R2_RUN_DIR'), os.environ.get('R2_EXPERIMENT_DIR')), ensure_ascii=False))


if __name__ == '__main__':
    main()
