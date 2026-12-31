"""仅由 execution.command 启动；不导入环境/候选。"""
import os
import resource
import sys

cpu=int(sys.argv[1])
for name,value in [('RLIMIT_CPU',cpu),('RLIMIT_FSIZE',128*1024*1024),('RLIMIT_NPROC',4096),('RLIMIT_NOFILE',256),('RLIMIT_CORE',0)]:
    if hasattr(resource,name):
        kind=getattr(resource,name)
        _,hard=resource.getrlimit(kind)
        limit=value if hard==resource.RLIM_INFINITY else min(value,hard)
        try: resource.setrlimit(kind,(limit,limit))
        except (ValueError,OSError): pass  # 平台可能不允许某一资源限制
os.execv(sys.argv[2],sys.argv[2:])
