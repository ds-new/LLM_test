"""可信模式资源保护；不是系统级安全沙箱。配额是工程假设。"""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import time

DEADLINE=ContextVar('deadline',default=float('inf'))
class BudgetTimeout(ValueError):
    code='budget_exceeded'

def check_time():
    if time.monotonic()>=DEADLINE.get():
        raise BudgetTimeout('剩余 wall 预算耗尽，执行已中止')

@contextmanager
def deadline(seconds):
    token=DEADLINE.set(min(DEADLINE.get(),time.monotonic()+seconds))
    try:
        check_time()
        yield
    finally: DEADLINE.reset(token)

def command(argv,timeout=30,cwd=None,env=None,check=True,max_output_bytes=262144):
    timeout=min(timeout,DEADLINE.get()-time.monotonic())
    if timeout<=0: raise BudgetTimeout('剩余 wall 预算耗尽')
    with tempfile.TemporaryDirectory(prefix='pmsm-home-') as home:
        clean={'PATH':'/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin','LANG':'C','HOME':home,'TMPDIR':home,'PYTHONDONTWRITEBYTECODE':'1'}
        # 在新解释器设置 rlimit，避免多线程父进程中的 preexec_fn 死锁。
        wrapper=Path(__file__).with_name('resource_worker.py')
        proc=subprocess.Popen([sys.executable,str(wrapper),str(max(1,math.ceil(timeout))),*map(str,argv)],cwd=cwd,env=clean,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
        chunks={proc.stdout:bytearray(),proc.stderr:bytearray()}; total=0
        end=time.monotonic()+timeout
        try:
            with selectors.DefaultSelector() as selector:
                for stream in chunks: selector.register(stream,selectors.EVENT_READ)
                while selector.get_map():
                    remaining=end-time.monotonic()
                    if remaining<=0: raise BudgetTimeout('命令超时，进程组已终止')
                    for key,_ in selector.select(min(remaining,.05)):
                        data=os.read(key.fileobj.fileno(),65536)
                        if not data: selector.unregister(key.fileobj); continue
                        total+=len(data)
                        if total>max_output_bytes: raise ValueError('子进程输出超过字节上限')
                        chunks[key.fileobj].extend(data)
                proc.wait(timeout=max(.001,end-time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            raise BudgetTimeout('命令超时，进程组已终止') from exc
        finally:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
            for stream in chunks: stream.close()
        out,err=(bytes(v).decode('utf-8',errors='replace') for v in chunks.values())
        result=subprocess.CompletedProcess(argv,proc.returncode,out,err)
        if check and result.returncode: raise ValueError(f'退出码 {result.returncode}: {(err+out)[-4000:]}')
        return result
