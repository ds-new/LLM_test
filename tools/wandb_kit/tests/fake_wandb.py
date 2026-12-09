"""测试用的假 wandb 模块：模仿 init(resume="allow") 续写同一 run、step 不能回退、summary 持久化。"""

import itertools

SERVER = {}  # (project, id) -> {"history": [...], "summary": {}, "config": {}, "inits": int, "mode": str}
OFFLINE = []  # 离线 run 的记录
FAIL_ONLINE = {"init": False, "log_after": None}
_ids = itertools.count()


def reset():
    SERVER.clear()
    OFFLINE.clear()
    FAIL_ONLINE.update(init=False, log_after=None)


class Settings:
    def __init__(self, **kw):
        self.kw = kw


class Table:
    def __init__(self, columns=None, data=None):
        self.columns = list(columns or [])
        self.data = [list(r) for r in (data or [])]

    def add_data(self, *row):
        self.data.append(list(row))


class _Summary(dict):
    pass


class Run:
    def __init__(self, rec, project, rid, mode):
        self.rec = rec
        self.project, self.id, self.mode = project, rid, mode
        hist = rec["history"]
        self.resumed = bool(hist) or rec["inits"] > 1
        self.step = (max(h["_step"] for h in hist) + 1) if hist else 0
        self.summary = rec["summary"]
        self.url = f"https://fake/{project}/{rid}"
        self.defined = []
        self.finished = False

    def define_metric(self, name, step_metric=None):
        self.defined.append((name, step_metric))

    def log(self, data, step=None):
        if self.mode == "online" and FAIL_ONLINE["log_after"] is not None:
            if FAIL_ONLINE["log_after"] <= 0:
                raise ConnectionError("fake network down")
            FAIL_ONLINE["log_after"] -= 1
        if step is None:
            step = self.step
        if step < self.step - 1 or (self.rec["history"] and step < self.rec["history"][-1]["_step"]):
            self.rec["dropped"] += 1  # 真 wandb：step 回退的记录被丢弃
            return
        self.rec["history"].append(dict(data, _step=step))
        self.step = step + 1

    def finish(self):
        self.finished = True


def init(project=None, entity=None, id=None, name=None, group=None, job_type=None, tags=None, notes=None,
         config=None, dir=None, resume=None, mode=None, settings=None, **kw):
    mode = mode or "online"
    if mode == "online" and FAIL_ONLINE["init"]:
        raise ConnectionError("fake: cannot reach api")
    rid = id or f"gen{next(_ids)}"
    if mode == "offline":
        rec = {"history": [], "summary": _Summary(), "config": dict(config or {}), "inits": 1, "dropped": 0,
               "meta": dict(name=name, group=group, job_type=job_type, tags=tags, dir=dir), "project": project, "id": rid}
        OFFLINE.append(rec)
        return Run(rec, project, rid, mode)
    key = (project, rid)
    rec = SERVER.get(key)
    if rec is None or resume != "allow":
        if rec is not None and resume != "allow":
            raise RuntimeError("run id already exists")
        rec = {"history": [], "summary": _Summary(), "config": {}, "inits": 0, "dropped": 0,
               "meta": dict(name=name, group=group, job_type=job_type, tags=tags, entity=entity)}
        SERVER[key] = rec
    rec["inits"] += 1
    rec["config"].update(config or {})
    return Run(rec, project, rid, mode)


class _Viewer:
    username = "fake-user"
    entity = "fake-user"


class Api:
    def __init__(self, timeout=None):
        self.viewer = _Viewer()


class util:  # noqa: N801
    @staticmethod
    def generate_id():
        return f"g{next(_ids)}"
