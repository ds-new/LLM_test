"""Client of sw_server (stdlib only; used from arl_env / slime)."""
import json, time, urllib.request  # noqa: E401


class SWClient:
    def __init__(self, url="http://127.0.0.1:8765", timeout=900, retries=3):
        self.url, self.timeout, self.retries = url.rstrip("/"), timeout, retries

    def call(self, path, **a):
        data = json.dumps(a).encode()
        last = None
        for k in range(self.retries):
            try:
                req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read().decode())
                if "error" in out:
                    raise RuntimeError(out["error"])
                return out
            except (OSError, RuntimeError) as e:
                last = e
                if isinstance(e, RuntimeError) and "no free" not in str(e):
                    break
                time.sleep(1 + k)
        raise RuntimeError(f"sw_server {path}: {last}")

    def open(self, task, var, gold=False):
        return self.call("/open", task=task, var=var, gold=gold)

    def step(self, sid, cmd):
        return self.call("/step", sid=sid, cmd=cmd)

    def look(self, sid):
        return self.call("/look", sid=sid)["obs"]

    def inventory(self, sid):
        return self.call("/inventory", sid=sid)["obs"]

    def close(self, sid):
        return self.call("/close", sid=sid)

    def variations(self, task):
        return self.call("/variations", task=task)

    def tasks(self):
        return self.call("/tasks")["tasks"]
