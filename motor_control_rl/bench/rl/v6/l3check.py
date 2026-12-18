"""L3 可用性预检（V88；只在可信端）。

背景：冻结的 env/fidelity/native.py 硬性要求 `clang`（shutil.which('clang')）。没有 clang（或编译器坏了）时每次 L3 都是
infra_failure，而 F-TUN 出题器只会报"重抽 40 次仍无见证（L3 调用 960）"，看不出是编译器问题。本模块在所有会触发 L3 的
v6 入口第一次 L3 之前做一次最短的真实 L3（标称被控对象、0.05 s 工况、θ0=0，经 tasks/generators_v6/runtime.evaluate，
与出题/判分同一条路径），失败即抛 L3Unavailable 并给出下一步命令，不进入出题/判分循环。

- 每进程只做一次（进程内记住结果；失败不缓存，下次调用重试）。
- 成本：每个进程 1 次 L3 进程运行（首次约 1 s 编译 + 0.06 s 仿真；编译产物缓存在 R2_RUNTIME_DIR/cache）。
  这次调用**不进训练成本账本**（账本只记训练样本的判分；判分进程池每个 worker 进程各 1 次，22 个 worker 即 22 次），
  也不进出题记录的 l3_calls（不属于任何一道题）；结果以一行 JSON 写到 stderr，设 R2_L3_PREFLIGHT_LOG 时另追加到该文件。
- 不改生成器与判卷器；不改冻结文件。
"""
import json
import os
import shutil
import sys
import time

PROBE_SCENARIO = dict(target_speed_rpm=500.0, ramp_s=0.02, load_torque_nm=0.0, load_time_s=0.03, duration_s=0.05,
                      iq_reference_limit_a=20, deadtime_s=1e-6, max_step_s=2e-6, vdc_v=300.0)
_STATE = {'ok': False, 'result': None}

NEXT_STEPS = {
    'no_clang': ('PATH 里找不到 clang。冻结的 env/fidelity/native.py 只用 clang 编译 L3 仿真器。下一步：\n'
                 '  which clang || (apt-get update && apt-get install -y clang)   # AutoDL/Ubuntu\n'
                 '  clang --version   # 确认可用后重跑；见 rl/autodl/AUTODL_CHECKLIST.md §10.0b'),
    'compile': ('clang 存在但编译 L3 仿真器失败。下一步：\n'
                '  clang --version && echo "int main(){return 0;}" > /tmp/t.c && clang /tmp/t.c -o /tmp/t && /tmp/t\n'
                '  检查 R2_RUNTIME_DIR（须在 bench 根内、可写）与磁盘空间：df -h "$R2_RUNTIME_DIR"'),
    'run': ('L3 仿真器已编译但运行失败。下一步：\n'
            '  检查 R2_RUNTIME_DIR 可写、磁盘空间、ulimit；删除编译缓存后重试：rm -rf "$R2_RUNTIME_DIR/cache"\n'
            '  再运行 python -m rl.v6.l3check 查看完整原因'),
}


class L3Unavailable(RuntimeError):
    """L3 基础设施不可用（缺 clang / 编译失败 / 运行失败）。"""
    def __init__(self, kind, where, detail):
        self.kind, self.where, self.detail = kind, where, detail
        label = {'no_clang': '缺 clang', 'compile': '编译失败', 'run': '运行失败'}[kind]
        super().__init__(f'[V88 L3 预检失败：{label}]（入口 {where}）{detail}\n{NEXT_STEPS[kind]}')


def probe():
    """做一次最短的 L3，返回 dict(kind=ok|no_clang|compile|run, reason, compiled, cache_hit, cpu_s, wall_s, l3_calls)。不抛异常。"""
    compiler = shutil.which('clang')
    if not compiler:
        return dict(kind='no_clang', reason="shutil.which('clang') 为空", l3_calls=0, cpu_s=0.0, wall_s=0.0, compiler=None)
    from tasks.generators_v6 import runtime
    t = time.perf_counter()
    try:
        r = runtime.evaluate(None, dict(PROBE_SCENARIO), {}, 'L3')
    except Exception as exc:          # runtime 本身出错（例如 R2_RUNTIME_DIR 非法）
        return dict(kind='run', reason=f'{type(exc).__name__}: {exc}', l3_calls=0, cpu_s=0.0, wall_s=time.perf_counter() - t,
                    compiler=compiler)
    out = dict(reason=r.get('reason'), compiled=r.get('compiled'), cache_hit=r.get('cache_hit'), l3_calls=int(bool(r.get('l3_call'))),
               cpu_s=float(r.get('cpu_s') or 0.0), wall_s=time.perf_counter() - t, compiler=compiler, status=r.get('status'))
    if r.get('status') == 'ok' and r.get('metrics'):
        out['kind'] = 'ok'
    elif not r.get('compiled') and not r.get('cache_hit'):
        out['kind'] = 'compile'       # native.build 没走完（编译器报错 / clang --version 失败）
    else:
        out['kind'] = 'run'
    return out


def _log(rec):
    line = json.dumps(dict(event='v6_l3_preflight', **rec), ensure_ascii=False, default=str)
    print(line, file=sys.stderr, flush=True)
    path = os.environ.get('R2_L3_PREFLIGHT_LOG')
    if path:
        with open(path, 'a') as f:
            f.write(line + '\n')


def ensure(where):
    """入口在第一次 L3 之前调用；本进程已通过则立即返回。失败抛 L3Unavailable。"""
    if _STATE['ok']:
        return _STATE['result']
    r = probe()
    _log(dict(r, where=where, pid=os.getpid()))
    if r['kind'] != 'ok':
        raise L3Unavailable(r['kind'], where, f'原因：{r.get("reason")}')
    _STATE.update(ok=True, result=r)
    return r


def passed():
    return _STATE['ok']


def reset():
    """只供测试。"""
    _STATE.update(ok=False, result=None)


class InfraDuringGeneration(L3Unavailable):
    """出题过程中出现过 L3 基础设施失败、生成器因此报"无见证/无参考解"之类错误：改报基础设施错误并保留原文（V88）。"""
    def __init__(self, where, original, infra, total):
        self.original, self.infra, self.total = original, infra, total
        RuntimeError.__init__(self, f'[V88 出题期间 L3 基础设施失败 {infra}/{total} 次]（入口 {where}）生成器原始报错：{original}\n'
                                    f'这不是"题目无解"，而是仿真基础设施问题。{NEXT_STEPS["run"]}')
        self.kind, self.where, self.detail = 'run', where, str(original)


class watch_infra:
    """上下文管理器：在出题期间统计 L3/L1h 判分的 infra_failure 次数。只包一层计数，返回值原样（题目与摘要不变）。
    包的位置：tasks.generators_v6.runtime.evaluate（scoring 经它调用）与 tuning/design/estimation 模块里 `from .runtime import evaluate`
    绑定的名字。不改任何文件。"""
    MODULES = ('tasks.generators_v6.runtime', 'tasks.generators_v6.tuning', 'tasks.generators_v6.design',
               'tasks.generators_v6.estimation')

    def __enter__(self):
        import importlib
        self.infra = 0; self.total = 0; self.saved = []
        for name in self.MODULES:
            mod = importlib.import_module(name)
            orig = getattr(mod, 'evaluate', None)
            if orig is None:
                continue
            self.saved.append((mod, orig))
            setattr(mod, 'evaluate', self._wrap(orig))
        return self

    def _wrap(self, orig):
        def evaluate(*a, **k):
            r = orig(*a, **k)
            self.total += 1
            if isinstance(r, dict) and r.get('status') == 'infra_failure':
                self.infra += 1
            return r
        evaluate.__wrapped__ = orig
        return evaluate

    def __exit__(self, *exc):
        for mod, orig in self.saved:
            setattr(mod, 'evaluate', orig)
        return False


if __name__ == '__main__':
    from rl.v6 import tasks
    tasks.configure()
    try:
        print(json.dumps(ensure('cli'), ensure_ascii=False, default=str))
    except L3Unavailable as exc:
        raise SystemExit(str(exc))
