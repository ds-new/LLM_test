"""D6 检查点与 adapter 管理：中间 adapter 快照、至多 1 个可恢复检查点、核验后删除 FSDP 分片。

verl 0.6.1 LoRA 检查点布局（fsdp_checkpoint_manager.py:226-239、fsdp_workers.py:1037-1056、ray_trainer.py:777-835）：
  checkpoints/global_step_N/actor/model_world_size_W_rank_R.pt   含冻结基座的 fp32 分片（合计约 16 GB）
  checkpoints/global_step_N/actor/optim_world_size_W_rank_R.pt   LoRA Adam 状态（约 1 GB）
  checkpoints/global_step_N/actor/extra_state_world_size_W_rank_R.pt
  checkpoints/global_step_N/actor/lora_adapter/{adapter_config.json,adapter_model.safetensors}（约 0.5 GB）
  checkpoints/global_step_N/actor/huggingface/（config/tokenizer）、checkpoints/global_step_N/data.pt
  checkpoints/latest_checkpointed_iteration.txt
大小为审查按源码估算（约 18.2 GB/份，efficiency.md E3），未实测。

- snapshot_adapters：把 latest_checkpointed_iteration.txt 指向的 global_step_N 的 lora_adapter 以硬链接（跨盘时复制）固定到
  <运行目录>/adapters/step_N，写 sha256.json；检查点被删除后 adapter 仍在，且不额外占盘。save_freq=50 → 每 50 步一个中间
  adapter（D6/D12）。只快照被 tracker 指向的目录：verl 最后才写 tracker（ray_trainer.py:832-835），未被指向的目录可能是
  崩溃时半写的（F1），绝不进入 adapters/。
- rotate_before_save / rotate_after_save：verl _save_checkpoint 前后调用（verl_adapter 补丁），由 R2_KEEP_CKPTS 决定：
    1（默认）：保存前快照并删除其他 global_step_*（同时至多 1 份；写新检查点的窗口内崩溃会让 tracker 指向已删目录，
       verl 从头训练——代价与自动恢复见 README_AUTODL「检查点与崩溃窗口」与 rl/autodl/run_state.py）；
    2：保存前只删未被 tracker 指向的残留，保存后核验新检查点（tracker 已指向、分片与 data.pt 在）再删旧的（先写新、核验、
       再删旧，任何时刻崩溃都有一份完整检查点）；是否允许由 rl/autodl/disk.py 的预算检查决定。
- prune_run：训练结束后，final_adapter 与检查点/快照 adapter 哈希一致、账本 final_seal 完整验链通过，才删除分片；
  已 prune 且检查点目录已删（冒烟）时只复核 final_adapter 与 pruned.json（幂等，F11）。
- clear_runtime_cache：条件之间删除 $R2_RUNTIME_DIR/cache（冻结 native.py 按需重建、逐文件验哈希；绝不碰 R2_CACHE_DIR）。
命令行：python -m rl.autodl.prune --run-dir <运行目录> [--runtime-cache <R2_RUNTIME_DIR>]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

SHARD = re.compile(r'^(model|optim|extra_state)_world_size_\d+_rank_\d+\.pt$')
ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors')
STEP_DIR = re.compile(r'^global_step_(\d+)$')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_steps(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(int(m.group(1)) for p in directory.iterdir() if p.is_dir() and (m := STEP_DIR.match(p.name)))


def adapter_source(step_dir):
    """global_step_N/actor 下唯一的 PEFT adapter 目录；没有（尚未写完或非 LoRA）返回 None，多个则报错。"""
    candidates = [p.parent for p in (Path(step_dir)/'actor').rglob('adapter_config.json')]
    if not candidates:
        return None
    if len(candidates) != 1:
        raise RuntimeError(f'{step_dir} 中有多个 adapter_config.json，拒绝猜测')
    source = candidates[0]
    return source if all((source/name).is_file() for name in ADAPTER_FILES) else None


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def place_adapter(source, target):
    """把 adapter 两个文件固定到 target（硬链接优先）；target 已存在时必须逐字节哈希一致。返回哈希表。"""
    source, target = Path(source), Path(target)
    hashes = {name: sha256(source/name) for name in ADAPTER_FILES}
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in hashes.items():
        dst = target/name
        if dst.exists():
            if sha256(dst) != digest:
                raise RuntimeError(f'禁止覆盖已有 adapter：{dst}')
        else:
            link_or_copy(source/name, dst)
    record = target/'sha256.json'
    if record.exists() and json.loads(record.read_text()) != hashes:
        raise RuntimeError(f'adapter 哈希记录不一致：{record}')
    if not record.exists():
        record.write_text(json.dumps(hashes, indent=2))
    return hashes


TRACKER = 'latest_checkpointed_iteration.txt'
KEEP_CHOICES = (1, 2)


def checkpoint_keep(env=None):
    """R2_KEEP_CKPTS：同时保留的可恢复检查点数（1 默认；2 需 disk.py 预算允许）。"""
    env = os.environ if env is None else env
    text = str(env.get('R2_KEEP_CKPTS', '1')).strip()
    if text not in {str(k) for k in KEEP_CHOICES}:
        raise ValueError(f'R2_KEEP_CKPTS 只能是 1 或 2：{text!r}')
    return int(text)


def tracked_step(directory):
    """latest_checkpointed_iteration.txt 中的步数；文件不存在返回 None。"""
    try:
        return int((Path(directory)/TRACKER).read_text().strip())
    except FileNotFoundError:
        return None


def resumable_step(directory):
    """与 verl find_latest_ckpt_path（checkpoint_manager.py:181-194）相同：tracker 缺失或指向的目录不存在 → None（从头训练）。"""
    step = tracked_step(directory)
    if step is None or not (Path(directory)/f'global_step_{step}').exists():
        return None
    return step


def shard_files_in(step_dir):
    step_dir = Path(step_dir)
    if not step_dir.is_dir():
        return []
    return sorted(p for p in step_dir.rglob('*') if p.is_file() and (SHARD.match(p.name) or p.name == 'data.pt'))


def snapshot_adapters(directory, run_dir=None):
    """为 tracker 指向的 global_step_N（若带完整 adapter）建快照 <运行目录>/adapters/step_N。返回步数列表。"""
    directory = Path(directory)
    run_dir = directory.parent if run_dir is None else Path(run_dir)
    step = resumable_step(directory)
    if step is None:
        return []
    source = adapter_source(directory/f'global_step_{step}')
    if source is None:
        return []
    place_adapter(source, run_dir/'adapters'/f'step_{step}')
    return [step]


def _remove(directory, steps, reason):
    for step in steps:
        shutil.rmtree(Path(directory)/f'global_step_{step}')
    if steps:
        print(f'[r2] {reason}：删除检查点 {steps}', flush=True)
    return steps


def rotate_before_save(directory, new_step, keep=None):
    """verl 保存 global_step_<new_step> 之前调用。keep=1：快照 tracker 指向的 adapter 后删除其他全部 global_step_*；
    keep=2：只删除未被 tracker 指向的残留（半写目录），保留当前可恢复检查点。返回删除的步数。"""
    directory = Path(directory)
    keep = checkpoint_keep() if keep is None else keep
    snapshot_adapters(directory)
    tracked = resumable_step(directory)
    keep_steps = {new_step} | ({tracked} if keep == 2 and tracked is not None else set())
    removed = [s for s in checkpoint_steps(directory) if s not in keep_steps]
    return _remove(directory, removed, f'保存 global_step_{new_step} 前（R2_KEEP_CKPTS={keep}，adapter 已快照到 adapters/）')


def rotate_after_save(directory, new_step, keep=None):
    """verl 保存之后调用：核验新检查点完整（tracker 已指向、分片与 data.pt 在），快照其 adapter；keep=2 时再删除旧检查点。"""
    directory = Path(directory)
    keep = checkpoint_keep() if keep is None else keep
    if tracked_step(directory) != new_step or resumable_step(directory) != new_step:
        raise RuntimeError(f'保存 global_step_{new_step} 后 {TRACKER} 未指向它（实际 {tracked_step(directory)}），拒绝删除旧检查点')
    step_dir = directory/f'global_step_{new_step}'
    files = {p.name for p in shard_files_in(step_dir)}
    if 'data.pt' not in files or not any(name.startswith('model_') for name in files):
        raise RuntimeError(f'{step_dir} 缺 model 分片或 data.pt：新检查点不完整，拒绝删除旧检查点')
    snapshot_adapters(directory)
    removed = [s for s in checkpoint_steps(directory) if s != new_step] if keep == 2 else []
    return _remove(directory, removed, f'global_step_{new_step} 已核验（先写新、核验、再删旧）')


def shard_files(run_dir):
    checkpoints = Path(run_dir)/'checkpoints'
    if not checkpoints.is_dir():
        return []
    return sorted(p for p in checkpoints.rglob('*') if p.is_file() and (SHARD.match(p.name) or p.name == 'data.pt'))


def has_resumable(run_dir):
    return any(SHARD.match(p.name) for p in shard_files(run_dir))


def final_adapter_hashes(run_dir):
    final = Path(run_dir)/'final_adapter'
    recorded = json.loads((final/'sha256.json').read_text())
    actual = {name: sha256(final/name) for name in ADAPTER_FILES}
    if recorded != actual:
        raise RuntimeError('final_adapter 与 sha256.json 不符')
    return actual


def verify_final(run_dir, key=None):
    """prune 前置核验：账本 final_seal 完整验链；final_adapter 文件与 sha256.json、与检查点/快照 adapter 一致。"""
    run_dir = Path(run_dir)
    from rl.autodl.reward.ledger_auth import read_ledger
    _, complete = read_ledger(run_dir/'rewards.jsonl', key, allow_incomplete=True)
    if not complete:
        raise RuntimeError(f'{run_dir} 账本缺 final_seal：训练未正常结束，拒绝删除可恢复检查点')
    actual = final_adapter_hashes(run_dir)
    checkpoints = run_dir/'checkpoints'
    marker = run_dir/'pruned.json'
    if not (checkpoints/TRACKER).exists() and marker.exists():
        # 已 prune 且检查点目录已删除（冒烟通过后删除 checkpoints/ 与 adapters/）：只能复核 final_adapter 自身（F11）。
        return json.loads(marker.read_text())['final_step']
    steps = checkpoint_steps(checkpoints)
    latest = int((checkpoints/TRACKER).read_text())
    if steps and steps[-1] != latest:
        raise RuntimeError(f'latest_checkpointed_iteration={latest} 与现存检查点 {steps} 不符')
    snapshot = run_dir/'adapters'/f'step_{latest}'
    source = adapter_source(checkpoints/f'global_step_{latest}') if steps else None
    reference = source if source is not None else snapshot
    if not all((reference/name).is_file() for name in ADAPTER_FILES):
        raise RuntimeError(f'找不到 step {latest} 的 adapter（检查点与 adapters/ 快照都没有）')
    if {name: sha256(reference/name) for name in ADAPTER_FILES} != actual:
        raise RuntimeError('final_adapter 与最终检查点 adapter 不一致')
    return latest


def prune_run(run_dir, key=None):
    """核验通过后删除 FSDP 分片与 data.pt；写 pruned.json。幂等。"""
    run_dir = Path(run_dir)
    step = verify_final(run_dir, key)
    snapshot_adapters(run_dir/'checkpoints', run_dir)
    files = shard_files(run_dir)
    marker = run_dir/'pruned.json'
    if not files and marker.exists():
        return json.loads(marker.read_text())
    freed = 0
    for p in files:
        freed += p.stat().st_size
        p.unlink()
    previous = json.loads(marker.read_text()) if marker.exists() else dict(deleted=[], freed_bytes=0)
    record = dict(final_step=step, deleted=previous['deleted'] + [p.relative_to(run_dir).as_posix() for p in files],
                  freed_bytes=previous['freed_bytes'] + freed)
    marker.write_text(json.dumps(record, indent=2))
    print(f'[r2] prune {run_dir}: 删除 {len(files)} 个分片文件，释放 {freed/1e9:.2f} GB', flush=True)
    return record


def clear_runtime_cache(runtime_dir):
    cache = Path(runtime_dir)/'cache'
    if not cache.is_dir():
        return 0
    freed = sum(p.stat().st_size for p in cache.rglob('*') if p.is_file())
    shutil.rmtree(cache)
    return freed


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--runtime-cache', type=Path, help='删除该目录下的 cache/（R2_RUNTIME_DIR，不是 R2_CACHE_DIR）')
    a = p.parse_args(argv)
    if a.run_dir:
        prune_run(a.run_dir)
    if a.runtime_cache:
        print(f'[r2] 编译缓存释放 {clear_runtime_cache(a.runtime_cache)/1e9:.2f} GB')
    if not (a.run_dir or a.runtime_cache):
        p.error('指定 --run-dir 或 --runtime-cache')


if __name__ == '__main__':
    main()
