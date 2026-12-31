"""D14 自动关机（用户偏好）：阶段正常结束或出错时，先 collect 结果，再最多等 10 分钟后关机。

- 存在 HOLD 文件（默认 /root/autodl-tmp/HOLD_SHUTDOWN，有人正在修复）→ 不关机、继续等待；文件删除后重新进入 10 分钟倒计时。
- R2_NO_SHUTDOWN=1 → 干跑：照常 collect 与倒计时（可用 R2_SHUTDOWN_GRACE_S 缩短），只记录"将执行的命令"，不关机。
- 关机命令依据 AutoDL 帮助文档「省钱小妙招·场景三：执行完成后自动关机」（https://www.autodl.com/docs/save_money/）：
  "可以通过 shutdown（最好使用命令完整路径：/usr/bin/shutdown）命令来解决"，示例为不带参数的 `/usr/bin/shutdown`
  与 Python 内 `os.system("/usr/bin/shutdown")`。容器内无 systemd 时普通 `shutdown -h now` 可能失败，所以依次尝试
  COMMANDS，记录每条实际执行的命令、返回码与输出尾部；任何一条返回 0 即停止尝试。
  AutoDL 容器内 /usr/bin/shutdown 的实际行为（是否立即停止计费）未在本容器验证，需在 AutoDL 上确认（AUTODL_CHECKLIST）。
- 每条关机命令执行前都重新检查 HOLD 文件（F14）：第一条命令失败后若有人挂起，先等 HOLD 删除并重新倒计时，再试下一条。
- v6.1（V96）：AutoDL 容器里的 /usr/bin/shutdown 是没有 `#!` 行的 shell 脚本，subprocess 直接执行报
  OSError(8, 'Exec format error')（2026-12-10 实测：五条命令全部失败，机器没有关）。遇到这个错误时把同一条命令交给
  `/bin/sh -c` 再执行一次（终端里敲 shutdown 能关机就是这条路径）；其他错误照旧试下一条。
- 所有记录追加写入 <实验目录>/shutdown.log（数据盘，关机后保留）并打印。
- 用户在终端 Ctrl-C（KeyboardInterrupt）不算"结束或出错"：只 collect，不关机。
"""
import datetime
import errno
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

HOLD_FILE = '/root/autodl-tmp/HOLD_SHUTDOWN'
GRACE_S = 600
POLL_S = 15
COMMANDS = (['/usr/bin/shutdown'], ['shutdown', '-h', 'now'], ['/sbin/shutdown', '-h', 'now'], ['poweroff'], ['halt', '-p'])


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


class Recorder:
    def __init__(self, log_path, echo=print):
        self.path = Path(log_path) if log_path else None
        self.echo = echo
        self.records = []

    def __call__(self, event, **fields):
        record = dict(time=_now(), event=event, **fields)
        self.records.append(record)
        line = json.dumps(record, ensure_ascii=False)
        self.echo('[r2-shutdown] ' + line)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a') as f:
                f.write(line + '\n')
        return record


def wait_for_window(hold_file, grace_s, record, sleep=time.sleep, clock=time.monotonic, poll_s=POLL_S):
    """倒计时 grace_s 秒；期间出现 hold_file 则无限等待，删除后重新计时 grace_s。返回总等待秒数。"""
    start = clock()
    deadline = start + grace_s
    record('countdown', seconds=grace_s, hold_file=str(hold_file))
    while True:
        if os.path.exists(hold_file):
            record('hold', hold_file=str(hold_file), note='检测到 HOLD 文件：不关机，等待其删除')
            while os.path.exists(hold_file):
                sleep(poll_s)
            deadline = clock() + grace_s
            record('hold_released', note=f'HOLD 文件已删除，重新进入 {grace_s} 秒倒计时')
            continue
        remaining = deadline - clock()
        if remaining <= 0:
            return clock() - start
        sleep(min(poll_s, remaining))


def power_off(record, env=os.environ, runner=subprocess.run, which=shutil.which, before_each=None):
    """依次尝试 COMMANDS；返回 (是否成功, 尝试记录)。R2_NO_SHUTDOWN=1 时只记录不执行。
    before_each()：每条命令执行前调用（finish 传入"HOLD 存在则等待并重新倒计时"）。"""
    if env.get('R2_NO_SHUTDOWN') == '1':
        record('dry_run', would_try=[' '.join(c) for c in COMMANDS], note='R2_NO_SHUTDOWN=1：不执行关机')
        return False, []
    attempts = []
    for command in COMMANDS:
        if not (os.path.isabs(command[0]) and os.access(command[0], os.X_OK)) and not which(command[0]):
            attempts.append(record('shutdown_skip', command=' '.join(command), reason='命令不存在'))
            continue
        if before_each is not None:
            before_each()
        forms = [command]
        while forms:
            form = forms.pop(0)
            try:
                result = runner(form, capture_output=True, text=True, timeout=120)
                attempts.append(record('shutdown_attempt', command=' '.join(form), returncode=result.returncode,
                                       stdout=(result.stdout or '')[-500:], stderr=(result.stderr or '')[-500:]))
                if result.returncode == 0:
                    return True, attempts
            except (OSError, subprocess.SubprocessError) as error:
                attempts.append(record('shutdown_attempt', command=' '.join(form), error=repr(error)[:500]))
                if isinstance(error, OSError) and error.errno == errno.ENOEXEC and form is command:
                    forms.append(['/bin/sh', '-c', shlex.join(command)])      # V96：无 `#!` 的脚本交给 sh 执行
    record('shutdown_failed', note='所有关机命令都失败；请在 AutoDL 控制台手动关机')
    return False, attempts


def finish(stage, status, experiment_dir=None, collect=None, error=None, env=os.environ,
           sleep=time.sleep, clock=time.monotonic, runner=subprocess.run, which=shutil.which, echo=print):
    """阶段收尾：collect → （非 Ctrl-C）倒计时/HOLD → 关机。返回记录列表。"""
    experiment_dir = experiment_dir or env.get('R2_EXPERIMENT_DIR')
    record = Recorder(Path(experiment_dir)/'shutdown.log' if experiment_dir else None, echo)
    record('stage_end', stage=stage, status=status, error=(error or '')[:2000])
    if collect is not None:
        try:
            result = collect()
            record('collect', ok=True, result=str(result))
        except BaseException as exc:  # collect 失败不阻止关机（数据盘内容关机后保留）
            record('collect', ok=False, error=f'{type(exc).__name__}: {exc}'[:2000])
    if status == 'interrupted':
        record('no_shutdown', reason='用户中断（Ctrl-C）')
        return record.records
    grace = int(env.get('R2_SHUTDOWN_GRACE_S', GRACE_S))
    if grace < 0 or grace > GRACE_S:
        raise ValueError(f'R2_SHUTDOWN_GRACE_S 必须在 0..{GRACE_S}（D14：最多等 10 分钟）')
    hold_file = env.get('R2_HOLD_FILE', HOLD_FILE)
    poll_s = float(env.get('R2_SHUTDOWN_POLL_S', POLL_S))
    wait_for_window(hold_file, grace, record, sleep=sleep, clock=clock, poll_s=poll_s)

    def recheck_hold():
        if os.path.exists(hold_file):
            wait_for_window(hold_file, grace, record, sleep=sleep, clock=clock, poll_s=poll_s)
    power_off(record, env=env, runner=runner, which=which, before_each=recheck_hold)
    return record.records


if __name__ == '__main__':
    # 手动阶段（如单独跑的评测）结束后也可直接调用：python -m rl.autodl.shutdown <阶段名> <ok|failed>
    import sys
    finish(sys.argv[1] if len(sys.argv) > 1 else 'manual', sys.argv[2] if len(sys.argv) > 2 else 'ok')
