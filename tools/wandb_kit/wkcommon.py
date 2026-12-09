"""wandb_kit 的公共部分：RunSpec、数值清洗、登录/连通检查、幂等上传、dry-run 打印。

设计约束：
  * 只在真正上传时才 `import wandb`（dry-run 和单元测试不需要 wandb 包）；
  * 从不读取、打印或保存 API 密钥：登录检查只看"有没有"（环境变量是否存在、~/.netrc 里是否有该主机条目）；
  * 幂等：每个 run 用固定 id + resume="allow"；已记过的训练步不会再记（看服务器端的 run.step 与 summary）。
"""

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

KIT_VERSION = "1"
STEP_KEY = "train_step"  # 每行都带这个键，并 define_metric("*", step_metric=STEP_KEY)
DEFAULT_HOME = Path(os.environ.get("WANDB_KIT_HOME", Path.home() / ".wandb_kit"))


# ---------------------------------------------------------------------------- 数据结构
@dataclass
class RunSpec:
    project: str  # 逻辑项目名（未加前缀），如 r1zero-qwen3-8b
    run_id: str
    name: str
    group: str
    job_type: str
    tags: list = field(default_factory=list)
    notes: str = ""
    config: dict = field(default_factory=dict)
    rows: dict = field(default_factory=dict)  # step -> {metric: number}，按 step=训练步 记
    supp_rows: dict = field(default_factory=dict)  # 补充数据：run 已存在时以 train_step 为横轴追加
    summary: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)  # name -> (columns, data_rows)
    sources: list = field(default_factory=list)  # 来源文件（相对仓库根目录），只用于打印
    warnings: list = field(default_factory=list)

    def all_rows(self):
        out = {s: dict(m) for s, m in self.rows.items()}
        for s, m in self.supp_rows.items():
            out.setdefault(s, {}).update(m)
        return out

    def metric_names(self, include_supp=True):
        names = set()
        for m in (self.all_rows() if include_supp else self.rows).values():
            names.update(m)
        return sorted(names)

    def data_hash(self):
        blob = json.dumps([KIT_VERSION, self.rows, self.supp_rows, self.summary, self.tables, self.config],
                          sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]

    def part_hash(self, obj):
        blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def num(v):
    """转成有限数值；空串、None、NaN、inf、布尔、非数值 → None。"""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v if math.isfinite(v) else None
    s = str(v).strip()
    if s == "":
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    if not math.isfinite(x):
        return None
    return int(x) if x.is_integer() and "." not in s and "e" not in s.lower() else x


def put(rows, step, metrics):
    """把 metrics 合并进 rows[step]（后来的覆盖先前的），丢掉非数值。"""
    d = rows.setdefault(int(step), {})
    for k, v in metrics.items():
        x = num(v)
        if x is not None:
            d[k] = x
    if not d:
        rows.pop(int(step), None)


def atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


# ---------------------------------------------------------------------------- wandb 与登录
def load_wandb():
    try:
        import wandb  # noqa: F401
    except ImportError:
        sys.exit("没有 wandb 包：先运行 `pip install wandb`（dry-run 不需要它）。")
    import wandb

    return wandb


def wandb_base_url():
    """wandb 实际会连的 API 地址：环境变量 WANDB_BASE_URL，否则问 wandb 包自己的默认值（不同版本默认主机不同），
    都拿不到时才退回 api.wandb.ai。"""
    base = os.environ.get("WANDB_BASE_URL")
    if not base:
        try:
            import wandb

            base = str(wandb.Settings().base_url or "")
        except Exception:  # noqa: BLE001  没装 wandb 或版本不支持
            base = ""
    return base or "https://api.wandb.ai"


def wandb_host():
    return wandb_base_url().split("://", 1)[-1].split("/", 1)[0]


def wandb_app_url():
    """网页端地址（看曲线的地方）。取不到时按 API 主机去掉开头的 api. 推出。"""
    try:
        import wandb

        u = str(getattr(wandb.Settings(), "app_url", "") or "")
        if u:
            return u.rstrip("/")
    except Exception:  # noqa: BLE001
        pass
    h = wandb_host()
    return "https://" + (h[4:] if h.startswith("api.") else h)


def login_status():
    """(是否已登录, 来源描述)。只判断"有没有"，不读出、不打印密钥内容。"""
    if os.environ.get("WANDB_API_KEY"):
        return True, "环境变量 WANDB_API_KEY 已设置"
    netrc = Path(os.environ.get("NETRC", Path.home() / ".netrc"))
    host = wandb_host()
    try:
        text = netrc.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        text = ""
    if f"machine {host}" in text or host in text.split():
        return True, f"{netrc} 中有 {host} 的条目（wandb login 写入）"
    return False, "未找到登录信息（环境变量 WANDB_API_KEY 或 ~/.netrc）"


def http_probe(timeout=15):
    """不带任何凭据访问 wandb API 主机，返回 (HTTP 状态码或 None, 说明)。"""
    import urllib.error
    import urllib.request

    url = f"https://{wandb_host()}/healthz"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as r:
            return r.status, "可达"
    except urllib.error.HTTPError as e:
        return e.code, "HTTP 错误"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:200]}"


def check(wandb_mod=None, verbose=True):
    """登录与连通预检。返回 0 = 可在线上传，1 = 未登录，2 = 连不上。不打印密钥。"""
    ok, src = login_status()
    p = print if verbose else (lambda *a, **k: None)
    p(f"登录：{'是' if ok else '否'}（{src}）")
    code, why = http_probe()
    p(f"连通：{wandb_host()} → {code if code is not None else '无响应'}（{why}）")
    if code == 403:
        p("  403：常见于部分 AutoDL 区域屏蔽 wandb。请用离线模式（--offline），之后在能上网的电脑上 `wandb sync`。")
    if not ok:
        p("请在终端运行 `wandb login`，按提示自己粘贴密钥（本工具不接收、不保存密钥）。")
        return 1
    if code is None or code == 403:  # 其他状态码（如 404）只说明这个主机没有 /healthz，下面用真正的 API 调用来判断
        return 2
    if wandb_mod is not None:
        try:
            viewer = wandb_mod.Api(timeout=30).viewer
            ent = getattr(viewer, "entity", None) or getattr(viewer, "username", None)
            p(f"账号：{getattr(viewer, 'username', '?')}（默认 entity：{ent}）")
        except Exception as e:  # noqa: BLE001
            p(f"API 调用失败：{type(e).__name__}: {str(e)[:300]}")
            return 2
    return 0


def make_settings(wandb_mod):
    try:
        return wandb_mod.Settings(init_timeout=180, console="off")
    except Exception:  # noqa: BLE001  不同 wandb 版本的 Settings 参数不同
        return None


# ---------------------------------------------------------------------------- 上传（幂等）
class Uploader:
    """把 RunSpec 写到 wandb。online：以服务器端的 run.step / summary 判断已传到哪；
    offline：写离线目录，并在本地状态文件里记下已导出的内容（离线 run 只导出一次）。"""

    def __init__(self, wandb_mod, entity=None, project_prefix="", mode="online", wandb_dir=None,
                 state_path=None, id_suffix=""):
        self.wandb = wandb_mod
        self.entity = entity or None
        self.prefix = project_prefix or ""
        self.mode = mode
        self.wandb_dir = Path(wandb_dir or (DEFAULT_HOME / ("offline" if mode == "offline" else "runs")))
        self.state_path = Path(state_path or (DEFAULT_HOME / "backfill_state.json"))
        self.state = read_json(self.state_path, {}) or {}
        self.id_suffix = id_suffix or ""

    def project(self, spec):
        return f"{self.prefix}{spec.project}"

    def _key(self, spec):
        return f"{self.mode}|{self.entity or '-'}|{self.project(spec)}|{spec.run_id}{self.id_suffix}"

    def upload(self, spec):
        key = self._key(spec)
        h = spec.data_hash()
        local = self.state.get(key) or {}
        if self.mode == "offline" and local.get("hash") == h:
            return {"run_id": spec.run_id, "status": "unchanged-offline", "logged": 0}
        self.wandb_dir.mkdir(parents=True, exist_ok=True)
        kw = dict(project=self.project(spec), entity=self.entity, id=spec.run_id + self.id_suffix,
                  name=spec.name, group=spec.group, job_type=spec.job_type, tags=list(spec.tags),
                  notes=spec.notes or None, config=spec.config, dir=str(self.wandb_dir))
        if self.mode == "offline":
            kw["mode"] = "offline"
        else:
            kw["resume"] = "allow"
        settings = make_settings(self.wandb)
        if settings is not None:
            kw["settings"] = settings
        run = self.wandb.init(**kw)
        try:
            res = self._fill(run, spec, h, local)
        finally:
            run.finish()
        res["url"] = getattr(run, "url", None)
        self.state[key] = {"hash": h, "last_step": res.get("last_step"), "time": time.strftime("%F %T"),
                           "mode": self.mode}
        atomic_write_json(self.state_path, self.state)
        return res

    def _fill(self, run, spec, h, local):
        summ = run.summary
        if self.mode != "offline" and _sget(summ, "backfill/data_hash") == h:
            return {"run_id": spec.run_id, "status": "unchanged", "logged": 0,
                    "last_step": _sget(summ, "backfill/last_step")}
        last = _sget(summ, "backfill/last_step")
        if last is not None:
            last = int(last)
        else:  # 没有 summary（上次中途断了）：以服务器记录的步为准
            last = -1
            if getattr(run, "resumed", False):
                try:
                    last = int(getattr(run, "step", 0) or 0) - 1
                except (TypeError, ValueError):
                    last = -1
        fresh = last < 0
        run.define_metric(STEP_KEY)
        run.define_metric("*", step_metric=STEP_KEY)
        rows = spec.all_rows() if fresh else spec.rows
        logged = 0
        skipped = 0
        for step in sorted(rows):
            if step <= last:
                skipped += 1
                continue
            m = dict(rows[step])
            m[STEP_KEY] = step
            run.log(m, step=step)
            logged += 1
            last = step
        supp_logged = 0
        supp_h = spec.part_hash(spec.supp_rows)
        if spec.supp_rows and not fresh and _sget(summ, "backfill/supp_hash") != supp_h:
            # run 已存在且这些步已记过：不能再按 step= 回写，改为追加记录、以 train_step 为横轴
            for step in sorted(spec.supp_rows):
                m = dict(spec.supp_rows[step])
                m[STEP_KEY] = step
                run.log(m)
                supp_logged += 1
        for name, (cols, data) in spec.tables.items():
            th = spec.part_hash([cols, data])
            if _sget(summ, f"backfill/table/{name}") == th:
                continue
            tbl = {name: self.wandb.Table(columns=list(cols), data=[list(r) for r in data])}
            if logged:  # 有逐步数据时并进最后一步，不额外占一个 step
                run.log(tbl, step=last)
            else:
                run.log(tbl)
            summ[f"backfill/table/{name}"] = th
        for k, v in spec.summary.items():
            summ[k] = v
        if spec.supp_rows:
            summ["backfill/supp_hash"] = supp_h
        if last >= 0:
            summ["backfill/last_step"] = last
        summ["backfill/data_hash"] = h
        summ["backfill/kit_version"] = KIT_VERSION
        return {"run_id": spec.run_id, "status": "new" if fresh else "resumed", "logged": logged,
                "skipped_steps": skipped, "supp_logged": supp_logged, "last_step": last if last >= 0 else None}


def _sget(summ, k):
    try:
        return summ.get(k)
    except Exception:  # noqa: BLE001
        try:
            return summ[k]
        except Exception:  # noqa: BLE001
            return None


# ---------------------------------------------------------------------------- dry-run 打印
def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _row_str(step, m, verbose, width=10):
    items = sorted(m.items())
    shown = items if verbose else items[:width]
    s = ", ".join(f"{k}={_fmt(v)}" for k, v in shown)
    more = "" if verbose or len(items) <= width else f", …(+{len(items) - width})"
    return f"    step {step}: {{{s}{more}}}"


def group_names(names):
    groups = {}
    for n in names:
        head, _, tail = n.partition("/")
        if tail:
            groups.setdefault(head + "/", []).append(tail)
        else:
            groups.setdefault("", []).append(n)
    return groups


def describe(spec, project_prefix="", verbose=False, id_suffix=""):
    lines = []
    rows = spec.all_rows()
    steps = sorted(rows)
    lines.append(f"  - run {spec.run_id}{id_suffix}  name={spec.name}  group={spec.group}  job_type={spec.job_type}"
                 f"  tags={','.join(spec.tags)}")
    if steps:
        lines.append(f"    步数 {len(steps)}，step {steps[0]} → {steps[-1]}；指标 {len(spec.metric_names())} 个")
    else:
        lines.append("    无逐步曲线（只写 summary / 表格）")
    if spec.notes:
        lines.append(f"    说明：{spec.notes}")
    if spec.sources:
        lines.append(f"    来源：{'; '.join(spec.sources)}")
    if spec.config:
        cfg = ", ".join(f"{k}={v}" for k, v in spec.config.items())
        lines.append(f"    config：{cfg if verbose or len(cfg) < 400 else cfg[:400] + ' …'}")
    for head, tails in sorted(group_names(spec.metric_names()).items()):
        lines.append(f"    指标 {head or '(无前缀)'}：{', '.join(sorted(tails))}")
    if steps:
        pick = steps[:2] + [s for s in steps[-2:] if s not in steps[:2]]
        for i, s in enumerate(pick):
            if i == 2 and len(steps) > 4:
                lines.append("    …")
            lines.append(_row_str(s, rows[s], verbose))
    if spec.supp_rows:
        lines.append(f"    （其中补充数据 {len(spec.supp_rows)} 步，键前缀：{sorted(group_names(set(k for m in spec.supp_rows.values() for k in m)))}）")
    for name, (cols, data) in spec.tables.items():
        lines.append(f"    表格 {name}：{len(data)} 行 × {len(cols)} 列（{', '.join(cols)}）")
    if spec.summary:
        keys = sorted(spec.summary)
        lines.append(f"    summary {len(keys)} 项：{', '.join(keys if verbose or len(keys) <= 12 else keys[:12] + ['…'])}")
    for w in spec.warnings:
        lines.append(f"    注意：{w}")
    return "\n".join(lines)
