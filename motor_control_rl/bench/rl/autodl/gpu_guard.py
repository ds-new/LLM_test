"""启动 verl / vLLM 服务前确认本机 GPU 与 Ray 归本次运行独占（F7）。

这台实例还有用户别的项目，所以这里**从不**结束别人的进程（不执行 ray stop）：
- 外来 Ray 集群（raylet / gcs_server / ray:: worker / dashboard 等进程，且环境里没有本次运行的标记）→ 拒绝启动，列出 pid 与命令行；
- 任一 GPU 显存占用 > R2_GPU_IDLE_MB（默认 2048 MiB）→ 拒绝启动，附 nvidia-smi 进程表（容器内 nvidia-smi 常看不到 pid，
  所以以显存为准）；
- 本次运行自己的遗留进程（环境里 R2_RUN_DIR=<本运行目录>，例如冒烟第一段被 kill 后尚未退出的 Ray 进程）→ SIGKILL；
  其它一律不碰。等待至多 R2_GPU_GUARD_WAIT_S 秒（默认 120）让刚结束的进程释放显存，仍不干净就拒绝，由操作者决定。
确认干净后 launch 以 RAY_ADDRESS=local（ray.init() 总是新起本地集群，不连已有集群：ray 2.60 worker.py:1686-1693、
services.py:707）和独立的 RAY_TMPDIR（_common/utils.py:328、node.py:768）启动；新集群的 raylet 继承 launch 的环境
（services.py:994 modified_env = os.environ.copy()），TaskRunner 因此拿到本次的 R2_* 变量。
"""
import os
from pathlib import Path
import signal
import subprocess
import time

RAY_NAMES = ('raylet', 'gcs_server', 'plasma_store', 'ray_client_server')
RAY_FRAGMENTS = ('/ray/dashboard/', '/ray/_private/log_monitor.py', '/ray/_private/monitor.py', '/ray/autoscaler/',
                 'ray/_private/runtime_env/agent', 'default_worker.py')


def ancestors(pid=None, proc=Path('/proc')):
    pids, pid = set(), os.getpid() if pid is None else pid
    while pid > 1:
        pids.add(pid)
        try:
            pid = int((proc/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return pids


def _read(path):
    try:
        return path.read_bytes()
    except OSError:
        return None


def processes(proc=Path('/proc')):
    """[(pid, argv 列表, environ 条目集合)]；读不到的进程跳过。"""
    out = []
    for entry in Path(proc).glob('[0-9]*'):
        cmdline, environ = _read(entry/'cmdline'), _read(entry/'environ')
        if cmdline is None:
            continue
        argv = [a.decode(errors='replace') for a in cmdline.split(b'\0') if a]
        out.append((int(entry.name), argv, set((environ or b'').split(b'\0'))))
    return out


def is_ray(argv):
    if not argv:
        return False
    head = argv[0]
    text = ' '.join(argv)
    return head.startswith('ray::') or os.path.basename(head) in RAY_NAMES or any(f in text for f in RAY_FRAGMENTS)


def marker(run_dir):
    return f'R2_RUN_DIR={run_dir}'.encode()


def kill_orphans(run_dir, proc=Path('/proc'), kill=None, log=print):
    """审查 L4：Ray/训练被强杀后判分 spawn 进程会成为孤儿。按环境变量 R2_RUN_DIR=<run_dir> 精确匹配后 SIGKILL（不含自身与祖先）。"""
    kill = kill or (lambda pid: os.kill(pid, signal.SIGKILL))
    keep, killed = ancestors(proc=proc) if Path(proc) == Path('/proc') else set(), []
    mark = marker(run_dir)
    for pid, _, environ in processes(proc):
        if pid in keep or mark not in environ:
            continue
        try:
            kill(pid)
            killed.append(pid)
        except OSError:
            continue
    if killed:
        log(f'[r2] 清理本运行遗留进程 {len(killed)} 个（R2_RUN_DIR={run_dir}）')
    return killed


def gpu_memory(runner=subprocess.run):
    result = runner(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError('nvidia-smi 失败：' + (result.stderr or '')[-500:])
    return [int(float(line.split(',')[1])) for line in result.stdout.splitlines() if line.strip()]


def gpu_apps(runner=subprocess.run):
    try:
        result = runner(['nvidia-smi', '--query-compute-apps=pid,used_memory,process_name', '--format=csv,noheader,nounits'],
                        capture_output=True, text=True, timeout=60)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def ensure_exclusive(run_dir=None, proc=Path('/proc'), runner=subprocess.run, wait_s=None, kill=None, sleep=time.sleep,
                     env=os.environ, log=print, own=None):
    """不独占就抛 RuntimeError（附明确提示）；独占则返回检查记录（写进 launches.jsonl）。
    本次运行的标记：run_dir → 环境里 R2_RUN_DIR=<run_dir>（launch）；own=b'R2_EXPERIMENT_DIR=<实验目录>'（pipeline 启动评测服务前，
    覆盖本实验所有训练遗留的 Ray 进程）。只有带标记的 **Ray 进程** 会被结束；不带标记的一律视为外来。"""
    wait_s = float(env.get('R2_GPU_GUARD_WAIT_S', 120)) if wait_s is None else wait_s
    idle_mb = int(env.get('R2_GPU_IDLE_MB', 2048))
    kill = kill or (lambda pid: os.kill(pid, signal.SIGKILL))
    keep = ancestors(proc=proc) if Path(proc) == Path('/proc') else set()
    mark = own if own is not None else (marker(run_dir) if run_dir else None)
    deadline = time.monotonic() + wait_s
    killed = []
    while True:
        foreign = []
        for pid, argv, environ in processes(proc):
            if pid in keep or not is_ray(argv):
                continue
            if mark is not None and mark in environ:
                if pid not in killed:
                    try:
                        kill(pid); killed.append(pid)
                    except OSError:
                        pass
                continue
            foreign.append((pid, ' '.join(argv)[:200]))
        try:
            memory = gpu_memory(runner)
        except (FileNotFoundError, PermissionError) as error:
            raise RuntimeError(f'找不到/无法运行 nvidia-smi（{error!r}），无法确认 GPU 空闲，拒绝启动') from None
        busy = [(i, m) for i, m in enumerate(memory) if m > idle_mb]
        if not foreign and not busy:
            record = dict(gpu_memory_mb=memory, killed_own_leftovers=killed, foreign_ray=[], idle_threshold_mb=idle_mb)
            if killed:
                log(f'[r2] 已结束本运行遗留进程 {killed}')
            return record
        if time.monotonic() >= deadline:
            lines = []
            if foreign:
                lines.append('本机已有不属于本次运行的 Ray 进程（可能是别的项目，脚本不会结束它们）：' +
                             '; '.join(f'pid {p}: {c}' for p, c in foreign))
            if busy:
                lines.append('GPU 显存已被占用：' + ', '.join(f'GPU{i} {m} MiB' for i, m in busy) +
                             f'（阈值 R2_GPU_IDLE_MB={idle_mb}）；nvidia-smi 进程表：' + (gpu_apps(runner) or '（容器内不可见）'))
            raise RuntimeError('拒绝启动（F7，GPU/Ray 不独占）：' + ' | '.join(lines) +
                               ' —— 请操作者确认这些作业后自行处理（例如等它结束，或确认是本项目遗留后手动 ray stop / kill），再原样重跑同一命令。')
        sleep(min(5.0, max(0.0, deadline - time.monotonic())))
