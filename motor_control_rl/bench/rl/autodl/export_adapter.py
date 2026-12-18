"""仅复制 verl 实际产出的 PEFT 适配器；绝不把 FSDP 分片冒充 adapter。

来源 = latest_checkpointed_iteration 指向的 global_step_N/actor/**/lora_adapter（唯一）；该检查点已被轮换删除时
用 adapters/step_N 快照（rl/autodl/prune.py）。文件以硬链接固定（跨盘时复制），不额外占盘；已有 final_adapter 时
必须逐字节一致（禁止覆盖）。
"""
import json
import os
from pathlib import Path

from rl.autodl import prune


def tensor_count(path):
    """safetensors 头里的张量数（8 字节小端头长 + JSON 头，键 `__metadata__` 不计）；不是合法 safetensors 头时返回 None。"""
    path = Path(path)
    size = path.stat().st_size
    with open(path, 'rb') as f:
        head = f.read(8)
        if len(head) < 8:
            return None
        n = int.from_bytes(head, 'little')
        if n <= 0 or 8 + n > size:
            return None
        try:
            header = json.loads(f.read(n))
        except ValueError:
            return None
    if not isinstance(header, dict):
        return None
    return sum(1 for k in header if k != '__metadata__')


def export(run):
    run = Path(run)
    checkpoints = run/'checkpoints'
    step = int((checkpoints/'latest_checkpointed_iteration.txt').read_text())
    prune.snapshot_adapters(checkpoints, run)
    candidates = list((checkpoints/f'global_step_{step}'/'actor').rglob('adapter_config.json'))
    if len(candidates) > 1:
        raise RuntimeError('安装版本导出了多个 adapter_config.json；需在 AutoDL 核对 LoRA checkpoint 支持，不能继续下一条件')
    source = candidates[0].parent if candidates else run/'adapters'/f'step_{step}'
    if not (source/'adapter_config.json').is_file():
        raise RuntimeError('安装版本未导出唯一 PEFT adapter；需在 AutoDL 核对 LoRA checkpoint 支持，不能继续下一条件')
    if not (source/'adapter_model.safetensors').is_file():
        raise RuntimeError('缺少安全格式 adapter_model.safetensors')
    if tensor_count(source/'adapter_model.safetensors') == 0:
        # v6.1（V95）：peft 与 verl 的 layered_summon 不兼容时导出的是只有空头的 16 字节文件（2026-12-10 AutoDL 实测）
        raise RuntimeError('adapter_model.safetensors 不含任何张量：LoRA 权重没有取出（核对 peft 版本，'
                           'python -m rl.autodl.config_check --probe-lora-collect），不能继续下一条件')
    prune.place_adapter(source, run/'final_adapter')
    print('final adapter verified', step)
    return step


def main():
    export(os.environ['R2_RUN_DIR'])


if __name__ == '__main__':
    main()
