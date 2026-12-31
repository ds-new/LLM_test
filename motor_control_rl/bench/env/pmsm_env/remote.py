"""参考解答者使用的可信环境客户端（通过执行端托管的文件 RPC 调用环境）。

用法：
    from pmsm_env.remote import RemoteTaskEnv
    env, public, first = RemoteTaskEnv.start("T-DES-01")
    obs, done, info = env.step({"name": "get_machine_params", "arguments": {}})
"""
import json
import os
import time
import uuid
from pathlib import Path

RPC = Path(os.environ.get("PMSM_RPC_DIR", Path(__file__).resolve().parents[2] / "notes" / "solver" / "rpc"))


def _call(req, timeout=900):
    RPC.mkdir(parents=True, exist_ok=True)
    rid = uuid.uuid4().hex
    tmp = RPC / f"tmp_{rid}.json"
    tmp.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, RPC / f"req_{rid}.json")
    out = RPC / f"resp_{rid}.json"
    t0 = time.time()
    while not out.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError("可信环境服务无响应：请确认由执行端以 solver 任务启动")
        time.sleep(0.05)
    return json.loads(out.read_text(encoding="utf-8"))


class RemoteTaskEnv:
    def __init__(self, session, public):
        self.session = session
        self.public = public

    @classmethod
    def start(cls, task_id):
        r = _call({"op": "start", "task_id": task_id})
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        return cls(r["session"], r["public_task"]), r["public_task"], r["reset"]

    def step(self, call):
        r = _call({"op": "step", "session": self.session, "call": call})
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        return r["observation"], r["done"], r["info"]
