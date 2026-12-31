"""候选源码私有快照与编译器依赖审计。"""
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import stat
import tempfile
from .execution import command

@contextmanager
def snapshot(root):
    root=Path(root)
    with tempfile.TemporaryDirectory(prefix='pmsm-source-') as tmp:
        dest=Path(tmp)
        def copy_dir(fd,target):
            for name in os.listdir(fd):
                st=os.stat(name,dir_fd=fd,follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode): raise ValueError('工作区不允许符号链接')
                out=target/name
                if stat.S_ISDIR(st.st_mode):
                    child=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
                    try:
                        out.mkdir()
                        copy_dir(child,out)
                    finally: os.close(child)
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1: raise ValueError('工作区不允许多重硬链接或特殊文件')
                child=os.open(name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=fd)
                with os.fdopen(child,'rb') as stream:
                    now=os.fstat(stream.fileno())
                    if (now.st_dev,now.st_ino,now.st_nlink)!=(st.st_dev,st.st_ino,1): raise ValueError('快照期间源码发生变化')
                    out.write_bytes(stream.read())
                    after=os.fstat(stream.fileno())
                    if (now.st_size,now.st_mtime_ns,now.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns): raise ValueError('快照期间源码发生变化')
                out.chmod(0o444)
        fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try: copy_dir(fd,dest)
        finally: os.close(fd)
        for d in sorted(dest.rglob('*'),reverse=True):
            if d.is_dir(): d.chmod(0o555)
        dest.chmod(0o555)
        try: yield dest
        finally:
            dest.chmod(0o700)
            for d in dest.rglob('*'):
                if d.is_dir(): d.chmod(0o700)

def audit_dependencies(compiler,source,include):
    # -M 包括系统头，处理 digraph、宏展开和 include_next。
    search=command([compiler,'-E','-x','c','-v','/dev/null']).stderr
    system=[]; inside=False
    for line in search.splitlines():
        if '#include <...> search starts here:' in line: inside=True; continue
        if 'End of search list.' in line: inside=False
        if inside:
            p=Path(line.strip().replace(' (framework directory)',''))
            # 只接受编译器安装/系统 SDK 根，不接受调用者环境提供的路径。
            if str(p).startswith(('/usr/','/Library/Developer/','/Applications/Xcode.app/')): system.append(p.resolve())
    output=command([compiler,'-M','-I',str(include),str(source)]).stdout
    paths=shlex.split(output.replace('\\\n',' ').split(':',1)[1])
    allowed=[source.parent.resolve(),include.resolve(),*system]
    for raw in paths:
        p=Path(raw).resolve()
        if not any(p.is_relative_to(base) for base in allowed): raise ValueError('编译依赖超出只读快照与系统 SDK')
