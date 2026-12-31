#!/usr/bin/env python3
"""旁路同步器：跟读训练落盘的指标文件，增量推到 wandb。与训练框架无关，不改训练命令，训练中途启动也行。

数据源（可混用、可重复）：
  --jsonl PATH      每行一个 JSON：verl file logger 的 {"step": s, "data": {...}}，或扁平的 {"step": s, 指标...}
  --slime-log PATH  slime 训练日志（"xxx.py:N - perf 12: {...}" / "sqlrl2 rollout 12: {...}" / "eval 9: {...}" 这类行）
  --tb DIR          TensorBoard 事件目录（纯 Python 读取，不需要 tensorboard 包）
PATH 可以带通配符（例如 train.attempt*.log），按文件名排序读。

  python tools/wandb_kit/sidecar.py --check
  python tools/wandb_kit/sidecar.py --project agentic-rl-text2sql --run-id t2s-v3-cost-s1 --group v3 \\
      --slime-log /root/.../train.attempt*.log --config-cmd run_sql_rl2.sh
  python tools/wandb_kit/sidecar.py ... --dry-run       # 只解析一遍、打印将推送的内容

断点续传：进度（每个文件的 inode / 偏移、已推到的步、未推的缓冲）写在 --state 文件里，进程重启后接着推。
wandb 连不上：自动改写离线目录（--offline-dir），之后在能上网的机器上 `wandb sync <目录>/wandb/offline-run-*`。
"""

import argparse
import ast
import glob
import json
import os
import re
import shlex
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from wkcommon import (DEFAULT_HOME, STEP_KEY, atomic_write_json, check, group_names, log, make_settings,  # noqa: E402
                      num, read_json)
import tbreader  # noqa: E402

SECRET_RE = re.compile(r"(key|token|secret|passw|credential|auth)", re.I)
SLIME_RE = re.compile(r"(\w+)\.py:\d+ - (?:(\w+) )?(step|perf|rollout|eval|train) (\d+): (\{.*\})\s*$")
NONFINITE_RE = re.compile(r"""float\(['"]-?(?:nan|inf)['"]\)|(?<![\w'"])-?(?:nan|inf)(?![\w'"])""")
JSONL_STEP_KEYS = ("step", "global_step", "training/global_step", "train_step", "rollout/step")


# ============================================================================ 数据源
def _files(pattern):
    return sorted(glob.glob(os.path.expanduser(pattern))) if any(c in pattern for c in "*?[") else \
        ([os.path.expanduser(pattern)] if os.path.exists(os.path.expanduser(pattern)) else [])


class TextSource:
    """按行增量读文本文件；只消费以换行结尾的完整行；检测截断/替换（inode 变化或文件变短）。"""
    kind = "text"

    def __init__(self, pattern, state):
        self.pattern = pattern
        self.state = state  # {"files": {path: {"ino": int, "off": int}}}
        self.state.setdefault("files", {})
        self.rewound = False

    def read_new(self):
        out = []
        for p in _files(self.pattern):
            st = os.stat(p)
            fs = self.state["files"].setdefault(p, {"ino": st.st_ino, "off": 0})
            if fs.get("ino") != st.st_ino or st.st_size < fs.get("off", 0):
                log(f"{p}：文件被替换或截断（训练重启时常见），从头重读")
                fs.update(ino=st.st_ino, off=0)
                self.rewound = True
            if st.st_size == fs["off"]:
                continue
            with open(p, "rb") as f:
                f.seek(fs["off"])
                chunk = f.read()
            end = chunk.rfind(b"\n")
            if end < 0:
                continue
            fs["off"] += end + 1
            for line in chunk[:end].decode("utf-8", "replace").splitlines():
                out.extend(self.parse(line))
        return out


class JsonlSource(TextSource):
    kind = "jsonl"

    def __init__(self, pattern, state, step_key=None):
        super().__init__(pattern, state)
        self.step_key = step_key

    def parse(self, line):
        line = line.strip()
        if not line.startswith("{"):
            return []
        try:
            rec = json.loads(line)
        except ValueError:
            return []
        data = rec["data"] if isinstance(rec.get("data"), dict) else rec
        step = None
        for k in ([self.step_key] if self.step_key else JSONL_STEP_KEYS):
            for d in (rec, data):
                if k in d and num(d[k]) is not None:
                    step = int(num(d[k]))
                    break
            if step is not None:
                break
        if step is None:
            return []
        m = {k: v for k, v in data.items() if k not in ("step", "t", "level", "data") and num(v) is not None}
        return [(step, m)] if m else []


class SlimeLogSource(TextSource):
    kind = "slime-log"

    def parse(self, line):
        return parse_slime_line(line)


def parse_slime_line(line):
    if " - " not in line or "{" not in line:
        return []
    m = SLIME_RE.search(line)
    if not m:
        return []
    _, who, kind, n, d = m.groups()
    d = NONFINITE_RE.sub("None", d)  # 日志里的 nan / inf / float('nan') 不是合法字面量
    try:
        d = ast.literal_eval(d)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(d, dict):
        return []
    out = {}
    for k, v in d.items():
        x = num(v)
        if x is None:
            continue
        k = str(k)
        if "/" not in k:  # 没有前缀的键：按行类型加前缀
            k = f"{who + '_' if who else ''}{kind}/{k}"
        out[k] = x
    return [(int(n), out)] if out else []


class TbSource:
    kind = "tb"

    def __init__(self, d, state):
        self.dir = os.path.expanduser(d)
        self.state = state
        self.state.setdefault("files", {})
        self.rewound = False

    def read_new(self):
        out = []
        if not os.path.exists(self.dir):
            return out
        for p in tbreader.event_files(self.dir):
            p = str(p)
            st = os.stat(p)
            fs = self.state["files"].setdefault(p, {"ino": st.st_ino, "off": 0})
            if fs.get("ino") != st.st_ino or st.st_size < fs.get("off", 0):
                fs.update(ino=st.st_ino, off=0)
                self.rewound = True
            if st.st_size == fs["off"]:
                continue
            vals, fs["off"] = tbreader.read_scalars_file(p, fs["off"])
            sub = os.path.relpath(os.path.dirname(p), self.dir)
            for step, tag, v in vals:
                out.append((int(step), {(f"{sub}/{tag}" if sub not in (".", "") else tag): v}))
        return out


# ============================================================================ config
def parse_cmd_file(path):
    """启动脚本 → {参数: 值}：--flag value、--flag、a.b=c、export X=Y。名字像密钥的一律打码。"""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    try:
        toks = shlex.split(text, comments=True)
    except ValueError:
        toks = text.split()
    out = {}
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("--") and len(t) > 2:
            name = t[2:]
            if "=" in name:
                name, _, val = name.partition("=")
            elif i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                val = toks[i + 1]
                i += 1
            else:
                val = True
            out[name] = val
        elif "=" in t and not t.startswith("-"):
            k, _, v = t.lstrip("+").partition("=")
            if re.fullmatch(r"[A-Za-z_][\w.\[\]]*", k):
                out[k] = v
        i += 1
    return redact(out)


def redact(cfg):
    return {k: ("<已隐藏>" if SECRET_RE.search(str(k)) else v) for k, v in cfg.items()}


# ============================================================================ wandb 输出端
class WandbSink:
    def __init__(self, args, st):
        self.args = args
        self.st = st
        self.run = None
        self.wandb = None

    def run_id(self):
        seg = self.st.get("segment", 0)
        return self.args.run_id + (f"-seg{seg}" if seg else "")

    def _init(self, mode):
        import wandb

        self.wandb = wandb
        kw = dict(project=self.args.project, entity=self.args.entity or None, id=self.run_id(),
                  name=(self.args.name or self.args.run_id) + (f"-seg{self.st['segment']}" if self.st.get("segment") else ""),
                  group=self.args.group or None, job_type=self.args.job_type, tags=self.args.tags or None,
                  notes=self.args.notes or None, config=self.args.config_dict)
        settings = make_settings(wandb)
        if settings is not None:
            kw["settings"] = settings
        if mode == "offline":
            Path(self.args.offline_dir).mkdir(parents=True, exist_ok=True)
            kw.update(mode="offline", dir=self.args.offline_dir)
        else:
            Path(self.args.wandb_dir).mkdir(parents=True, exist_ok=True)
            kw.update(resume="allow", dir=self.args.wandb_dir)
        run = wandb.init(**kw)
        run.define_metric(STEP_KEY)
        run.define_metric("*", step_metric=STEP_KEY)
        self.run = run
        self.st["mode"] = mode
        if mode == "offline":
            d = str(Path(self.args.offline_dir).resolve())
            if d not in self.st.setdefault("offline_dirs", []):
                self.st["offline_dirs"].append(d)
            log(f"wandb 离线模式：写到 {d}；之后在能连 wandb 的机器上运行 `wandb sync {d}/wandb/offline-run-*`")
        else:
            log(f"wandb 在线：{getattr(run, 'url', None) or self.run_id()}")
            try:  # 续写已有 run 时，服务器上已有的步不再推
                srv = int(getattr(run, "step", 0) or 0) - 1
                if srv > self.st.get("pushed_max", -1):
                    self.st["pushed_max"] = srv
            except (TypeError, ValueError):
                pass

    def ensure(self):
        if self.run is not None:
            return
        want = self.args.mode
        if want == "auto" and self.st.get("mode") == "offline":
            want = "offline"  # 已经转过离线：同一个 run 不再切回在线，避免与待 sync 的离线数据交错
        if want in ("auto", "online"):
            from wkcommon import login_status

            ok, _ = login_status()
            if not ok and want == "auto":
                log("wandb 未登录（在这台机器上运行 `wandb login`，密钥由你自己输入）；先写离线目录")
                want = "offline"
        if want in ("auto", "online"):
            try:
                self._init("online")
                return
            except Exception as e:  # noqa: BLE001
                if self.args.mode == "online":
                    raise
                log(f"连不上 wandb（{type(e).__name__}: {str(e)[:200]}），改写离线目录")
        self._init("offline")

    def log_steps(self, items):
        self.ensure()
        for step, m in items:
            d = dict(m)
            d[STEP_KEY] = step
            try:
                self.run.log(d, step=step)
            except Exception as e:  # noqa: BLE001
                if self.st.get("mode") == "offline" or self.args.mode == "online":
                    raise
                log(f"在线推送出错（{type(e).__name__}: {str(e)[:200]}），改写离线目录并重推这一步")
                try:
                    self.run.finish()
                except Exception:  # noqa: BLE001
                    pass
                self.run = None
                self._init("offline")
                self.run.log(d, step=step)

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            finally:
                self.run = None


# ============================================================================ 主逻辑
class Sidecar:
    def __init__(self, args):
        self.args = args
        self.st = read_json(args.state, {}) or {}
        if self.st.get("run_id") not in (None, args.run_id):
            sys.exit(f"状态文件 {args.state} 属于 run {self.st.get('run_id')}，与 --run-id {args.run_id} 不同；换一个 --state")
        self.st.update(run_id=args.run_id)
        self.st.setdefault("pushed_max", -1)
        self.st.setdefault("pending", {})
        self.st.setdefault("dropped", 0)
        self.st.setdefault("segment", 0)
        if args.reset_mode:
            self.st.pop("mode", None)
        srcs = self.st.setdefault("sources", {})
        self.sources = []
        for p in args.jsonl:
            self.sources.append(JsonlSource(p, srcs.setdefault(f"jsonl:{p}", {}), args.step_key))
        for p in args.slime_log:
            self.sources.append(SlimeLogSource(p, srcs.setdefault(f"slime:{p}", {})))
        for p in args.tb:
            self.sources.append(TbSource(p, srcs.setdefault(f"tb:{p}", {})))
        self.sink = WandbSink(args, self.st)
        self.last_new = time.time()

    def save(self):
        atomic_write_json(self.args.state, self.st)

    def poll(self):
        n = 0
        pend = self.st["pending"]
        for s in self.sources:
            for step, m in s.read_new():
                if step <= self.st["pushed_max"]:
                    if self.args.on_rewind == "newrun" and s.rewound:
                        self._new_segment()
                    else:
                        self.st["dropped"] += 1
                        continue
                pend.setdefault(str(step), {}).update(m)
                n += 1
            s.rewound = False
        if n:
            self.last_new = time.time()
        return n

    def _new_segment(self):
        self.flush(all_steps=True)
        self.sink.finish()
        self.st["segment"] += 1
        self.st["pushed_max"] = -1
        log(f"检测到回退（重启后从更早的步重跑）：后续写到新 run {self.sink.run_id()}")

    def flush(self, all_steps=False):
        pend = self.st["pending"]
        if not pend:
            return 0
        steps = sorted(int(k) for k in pend)
        idle = time.time() - self.last_new >= self.args.hold_secs
        hi = steps[-1]
        ready = [s for s in steps if all_steps or idle or s < hi]
        if not ready:
            return 0
        self.sink.log_steps([(s, pend[str(s)]) for s in ready])
        for s in ready:
            pend.pop(str(s), None)
        self.st["pushed_max"] = max(self.st["pushed_max"], ready[-1])
        self.save()
        return len(ready)

    def run_loop(self):
        stop = {"flag": False}

        def _stop(*_):
            stop["flag"] = True

        signal.signal(signal.SIGTERM, _stop)
        try:
            while True:
                n = self.poll()
                k = self.flush()
                self.save()
                if n or k:
                    log(f"读到 {n} 条、推送 {k} 步（已推到第 {self.st['pushed_max']} 步，缓冲 {len(self.st['pending'])} 步，"
                        f"丢弃过时 {self.st['dropped']} 条）")
                if self.args.once or stop["flag"]:
                    break
                if self.args.exit_after_idle and time.time() - self.last_new > self.args.exit_after_idle * 60:
                    log(f"{self.args.exit_after_idle} 分钟没有新数据，退出")
                    break
                time.sleep(self.args.interval)
        except KeyboardInterrupt:
            pass
        finally:
            if self.st["pending"]:
                self.flush(all_steps=True)
            self.sink.finish()
            self.save()
            if self.st.get("mode") == "offline":
                for d in self.st.get("offline_dirs", []):
                    print(f"补传：wandb sync {d}/wandb/offline-run-*")


def dry_run(args):
    rows = {}
    st = {}
    srcs = ([JsonlSource(p, st.setdefault(f"j{p}", {}), args.step_key) for p in args.jsonl]
            + [SlimeLogSource(p, st.setdefault(f"s{p}", {})) for p in args.slime_log]
            + [TbSource(p, st.setdefault(f"t{p}", {})) for p in args.tb])
    for s in srcs:
        files = list(st.values())[-1] if st else {}
        for step, m in s.read_new():
            rows.setdefault(step, {}).update(m)
        print(f"源 {s.kind}：{getattr(s, 'pattern', getattr(s, 'dir', ''))} → 文件 {len(files.get('files', {}))} 个")
    print(f"将推到 project={args.project} run_id={args.run_id} name={args.name or args.run_id} group={args.group}")
    if args.config_dict:
        print(f"config {len(args.config_dict)} 项：" + ", ".join(f"{k}={v}" for k, v in list(args.config_dict.items())[:40]))
    steps = sorted(rows)
    if not steps:
        print("没有解析出任何带步数的指标。")
        return 0
    names = sorted({k for m in rows.values() for k in m})
    print(f"步数 {len(steps)}，step {steps[0]} → {steps[-1]}；指标 {len(names)} 个")
    for head, tails in sorted(group_names(names).items()):
        print(f"  {head or '(无前缀)'}：{', '.join(tails)}")
    for s in steps[:2] + [x for x in steps[-2:] if x not in steps[:2]]:
        items = sorted(rows[s].items())
        print(f"  step {s}: " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in items[:10])
              + (f", …(+{len(items) - 10})" if len(items) > 10 else ""))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description="旁路同步训练指标到 wandb")
    ap.add_argument("--project")
    ap.add_argument("--run-id", help="固定的 run id（字母、数字、- 和 _），重启后续写同一个 run")
    ap.add_argument("--name")
    ap.add_argument("--group")
    ap.add_argument("--job-type", default="train")
    ap.add_argument("--tags", default="", help="逗号分隔")
    ap.add_argument("--notes", default="")
    ap.add_argument("--entity")
    ap.add_argument("--jsonl", action="append", default=[])
    ap.add_argument("--slime-log", action="append", default=[])
    ap.add_argument("--tb", action="append", default=[])
    ap.add_argument("--step-key", default=None, help="JSONL 里步数的键（默认依次找 step / global_step / training/global_step …）")
    ap.add_argument("--config-json", default=None, help="JSON 文件，作为 run 的 config")
    ap.add_argument("--config-cmd", action="append", default=[], help="启动脚本；--flag value 与 a.b=c 记入 config（像密钥的名字会打码）")
    ap.add_argument("--config", action="append", default=[], help="k=v，可重复")
    ap.add_argument("--state", default=None, help="进度文件（默认 ~/.wandb_kit/sidecar/<run-id>.json）")
    ap.add_argument("--mode", choices=["auto", "online", "offline"], default="auto",
                    help="auto：能连就在线，连不上自动写离线目录")
    ap.add_argument("--reset-mode", action="store_true", help="离线数据已 wandb sync 之后，允许这个 run 重新尝试在线")
    ap.add_argument("--offline-dir", default=None, help="离线目录（默认 ~/.wandb_kit/sidecar_offline/<run-id>）")
    ap.add_argument("--wandb-dir", default=str(DEFAULT_HOME / "sidecar_runs"))
    ap.add_argument("--interval", type=float, default=30, help="轮询间隔（秒）")
    ap.add_argument("--hold-secs", type=float, default=600,
                    help="最新一步要等更新的步出现才推（同一步的指标可能分几行写）；空闲超过这么多秒也推")
    ap.add_argument("--on-rewind", choices=["skip", "newrun"], default="skip",
                    help="训练回滚到更早的步重跑时：skip 丢弃已推过的步；newrun 之后的数据写到 <run-id>-segN")
    ap.add_argument("--exit-after-idle", type=float, default=0, help="多少分钟没有新数据就退出（0 = 一直跑）")
    ap.add_argument("--once", action="store_true", help="读一遍、全部推完就退出")
    ap.add_argument("--dry-run", action="store_true", help="不连 wandb，只解析并打印")
    ap.add_argument("--check", action="store_true", help="wandb 登录与连通预检（不打印密钥）")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.check:
        rc = check()
        if rc == 0:
            try:
                import wandb

                rc = check(wandb, verbose=False) or rc
                if rc == 0:
                    print("账号检查通过")
            except ImportError:
                print("没有 wandb 包：pip install wandb")
                return 1
        return rc
    if not (args.jsonl or args.slime_log or args.tb):
        sys.exit("至少给一个数据源：--jsonl / --slime-log / --tb")
    if not args.project or not args.run_id:
        sys.exit("需要 --project 和 --run-id")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id):
        sys.exit("--run-id 只能含字母、数字、- 和 _（最长 64）")
    args.tags = [t for t in args.tags.split(",") if t]
    cfg = {}
    if args.config_json:
        cfg.update(read_json(args.config_json, {}) or {})
    for p in args.config_cmd:
        cfg.update(parse_cmd_file(p))
    for kv in args.config:
        k, _, v = kv.partition("=")
        cfg[k] = v
    args.config_dict = redact(cfg)
    args.state = args.state or str(DEFAULT_HOME / "sidecar" / f"{args.run_id}.json")
    args.offline_dir = args.offline_dir or str(DEFAULT_HOME / "sidecar_offline" / args.run_id)
    if args.dry_run:
        return dry_run(args)
    Sidecar(args).run_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
