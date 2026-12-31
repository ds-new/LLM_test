"""目标机硬件探测：GPU 数/显存、可用物理核 → 判分/生成进程数。

研究设计参数（32 题 × n=8、步数、学习率等）不在这里；这里只决定"用几张卡、开几个进程"。
所有值都可以用环境变量覆盖：GPUS、R2_REWARD_WORKERS、R2_GEN_WORKERS、R2_EVAL_WORKERS。
默认值按 configs/defaults.json 的 hardware 段（4×A800-80GB PCIe、56 物理核/112 线程）。
"""
import json
import os
from pathlib import Path
import subprocess
import sys

DEFAULTS = Path(__file__).resolve().parent/'configs'/'defaults.json'
# 训练批 = 32 题 × 8 回答 = 256 条；verl 按 DP rank 连续切分，必须整除（protocol.py chunk）。
ROLLOUT_BATCH = 256


def defaults():
    return json.loads(DEFAULTS.read_text())


def gpu_memories(env=os.environ):
    """每张可见 GPU 的显存（MiB）；尊重 CUDA_VISIBLE_DEVICES。无 nvidia-smi 时抛错（不猜卡数）。"""
    out = subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True)
    memories = [int(float(x)) for x in out.split() if x.strip()]
    visible = env.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and visible.strip() != '':
        ids = [x.strip() for x in visible.split(',') if x.strip()]
        if all(x.isdigit() for x in ids):
            memories = [memories[int(i)] for i in ids if int(i) < len(memories)]
        else:  # UUID/MIG 形式：只能按数量截断
            memories = memories[:len(ids)]
    if not memories:
        raise RuntimeError('nvidia-smi 未报告任何 GPU')
    return memories


def _cpu_list(text):
    cpus = set()
    for part in text.strip().split(','):
        if '-' in part:
            a, b = part.split('-'); cpus.update(range(int(a), int(b)+1))
        elif part:
            cpus.add(int(part))
    return cpus


def cpu_counts(proc=Path('/proc'), sys_fs=Path('/sys/fs/cgroup')):
    """返回 dict(logical, physical, quota)：亲和性内逻辑核、对应物理核、cgroup CPU 配额（核数，无配额为 None）。"""
    try:
        allowed = set(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = set(range(os.cpu_count() or 1))
    physical = set()
    try:
        block = {}
        for line in (proc/'cpuinfo').read_text().splitlines() + ['']:
            if not line.strip():
                if 'processor' in block and int(block['processor']) in allowed:
                    physical.add((block.get('physical id','0'), block.get('core id', block['processor'])))
                block = {}
                continue
            if ':' in line:
                k, v = line.split(':', 1); block[k.strip()] = v.strip()
    except OSError:
        pass
    quota = None
    try:
        q, period = (sys_fs/'cpu.max').read_text().split()[:2]
        if q != 'max':
            quota = int(q)/int(period)
    except (OSError, ValueError):
        try:
            q = int((sys_fs/'cpu'/'cpu.cfs_quota_us').read_text()); period = int((sys_fs/'cpu'/'cpu.cfs_period_us').read_text())
            if q > 0:
                quota = q/period
        except (OSError, ValueError):
            pass
    return dict(logical=len(allowed), physical=len(physical) or len(allowed), quota=quota)


def usable_cores(cpus):
    cores = cpus['physical']
    if cpus.get('quota'):
        cores = min(cores, max(1, int(cpus['quota'])))
    return cores


def cpu_workers(env=os.environ, cpus=None):
    """不需要 GPU 的 CPU 并行度（数据生成）：可用物理核 −2，R2_GEN_WORKERS 覆盖。"""
    cpus = cpu_counts() if cpus is None else cpus
    return int(env.get('R2_GEN_WORKERS', max(1, usable_cores(cpus) - 2)))


def plan(env=os.environ, memories=None, cpus=None):
    """返回本机运行参数；env 覆盖优先。memories/cpus 可注入（单测）。"""
    d = defaults()
    hw = d['hardware']
    if memories is None:
        memories = gpu_memories(env)
    if cpus is None:
        cpus = cpu_counts()
    detected = len(memories)
    gpus = int(env.get('GPUS', detected))
    if gpus < 1 or gpus > detected:
        raise ValueError(f'GPUS={gpus} 超出本机可见 GPU 数 {detected}')
    if ROLLOUT_BATCH % gpus:
        raise ValueError(f'GPUS={gpus} 不能整除每步 {ROLLOUT_BATCH} 条回答（verl DP 连续切分）')
    cores = usable_cores(cpus)
    # 每卡留 2 核（FSDP worker + vLLM 进程）、另留 4 核给 Ray/TaskRunner/数据加载；判分是单线程 C 仿真，按物理核计。
    reserve = hw.get('reserved_cores_per_gpu', 2)*gpus + hw.get('reserved_cores_extra', 4)
    auto_workers = max(1, cores - reserve)
    reward = int(env.get('R2_REWARD_WORKERS', auto_workers))
    low_memory = min(memories[:gpus]) < 75000 or gpus == 1
    if reward < 1:
        raise ValueError('R2_REWARD_WORKERS 必须 ≥1')
    return dict(gpus=gpus, detected_gpus=detected, gpu_memory_mib=memories[:gpus], low_memory=low_memory,
                physical_cores=cpus['physical'], logical_cpus=cpus['logical'], cpu_quota=cpus.get('quota'),
                reward_workers=reward,
                gen_workers=cpu_workers(env, cpus),
                # 评测时没有训练进程占核（只有 1 张卡的 vLLM 服务）：与 configs/eval_model.sh 同一公式 = 可用物理核 − 4。
                eval_workers=int(env.get('R2_EVAL_WORKERS', max(1, cores - hw.get('reserved_cores_extra', 4)))))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = plan()
    if '--exports' in argv:
        # 只导出未显式设置的变量；run_condition.sh / eval_model.sh 用 eval 读入。
        for key, value in (('GPUS', p['gpus']), ('R2_REWARD_WORKERS', p['reward_workers']),
                           ('R2_GEN_WORKERS', p['gen_workers']), ('R2_EVAL_WORKERS', p['eval_workers'])):
            print(f'export {key}="${{{key}:-{int(value)}}}"')
    else:
        print(json.dumps(p, indent=2))


if __name__ == '__main__':
    main()
