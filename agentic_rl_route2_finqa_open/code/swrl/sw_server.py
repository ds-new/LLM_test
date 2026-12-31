#!/usr/bin/env python3
"""ScienceWorld environment pool (runs in sw_env; stdlib + scienceworld). One worker process = one
ScienceWorldEnv (one JVM); an episode holds a worker from /open until /close (or idle timeout).
  python sw_server.py --port 8765 --workers 64 [--fast 1] [--factory mod:fn]
POST JSON:  /open {task, var, gold?}       -> {sid, obs, task_desc, score, gold?}
            /step {sid, cmd}                -> {obs, score, done, moves, ms}
            /look {sid}  /inventory {sid}   -> {obs}
            /close {sid}                    -> {}
            /variations {task}              -> {train, dev}   (dev / train lists only; test never returned)
            /tasks {}                       -> {tasks}
GET  /health -> {workers, busy}
--fast 1: the worker's env does not compute info['valid'] (the instance method that lists all valid
action-object combinations is replaced by a stub; see SW_DESIGN.md "speed"); 0 = stock behaviour.
"""
import argparse, importlib, json, multiprocessing as mp, queue, threading, time, uuid  # noqa: E401
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VALID_FUNCS = ("get_valid_action_object_combinations", "get_valid_action_object_combinations_with_templates")


def default_factory():
    from scienceworld import ScienceWorldEnv
    return ScienceWorldEnv("", envStepLimit=1000)


def apply_fast(env):
    for f in VALID_FUNCS:
        if hasattr(env, f):
            setattr(env, f, lambda *a, **k: [])
    return env


def worker(conn, factory, fast):
    mod, fn = factory.split(":")
    env = getattr(importlib.import_module(mod), fn)()
    if fast:
        apply_fast(env)
    while True:
        op, a = conn.recv()
        try:
            if op == "open":
                env.load(a["task"], int(a["var"]), "", generateGoldPath=bool(a.get("gold")))
                obs, info = env.reset()
                out = {"obs": obs, "task_desc": env.get_task_description(), "score": info.get("score", 0)}
                if a.get("gold"):
                    out["gold"] = list(env.get_gold_action_sequence())
            elif op == "step":
                t = time.time()
                obs, _r, done, info = env.step(a["cmd"])
                out = {"obs": obs, "score": info["score"], "done": bool(done), "moves": info.get("moves"),
                       "ms": round(1000 * (time.time() - t), 1)}
            elif op in ("look", "inventory"):
                out = {"obs": getattr(env, op)()}
            elif op == "variations":
                env.load(a["task"], 0, "")
                out = {"train": list(env.get_variations_train()), "dev": list(env.get_variations_dev())}
            elif op == "tasks":
                out = {"tasks": list(env.get_task_names())}
            else:
                out = {"error": f"bad op {op}"}
        except Exception as e:  # report, keep the worker alive
            out = {"error": f"{type(e).__name__}: {e}"}
        conn.send(out)


class Pool:
    def __init__(self, n, factory, fast, idle_s=600):
        self.free = queue.Queue()
        self.sess, self.lock, self.idle_s = {}, threading.Lock(), idle_s
        self.procs = []
        for _ in range(n):
            a, b = mp.Pipe()
            p = mp.Process(target=worker, args=(b, factory, fast), daemon=True)
            p.start()
            self.procs.append(p)
            self.free.put({"conn": a, "mu": threading.Lock()})
        self.n = n

    def call(self, w, op, a):
        with w["mu"]:
            w["conn"].send((op, a))
            return w["conn"].recv()

    def borrow(self, timeout=600):
        self.reap()
        return self.free.get(timeout=timeout)

    def reap(self):
        now = time.time()
        with self.lock:
            dead = [s for s, v in self.sess.items() if now - v["t"] > self.idle_s]
            for s in dead:
                self.free.put(self.sess.pop(s)["w"])

    def handle(self, path, a):
        if path == "/open":
            w = self.borrow()
            out = self.call(w, "open", a)
            if "error" in out:
                self.free.put(w)
                return out
            sid = uuid.uuid4().hex[:12]
            with self.lock:
                self.sess[sid] = {"w": w, "t": time.time()}
            out["sid"] = sid
            return out
        if path in ("/variations", "/tasks"):
            w = self.borrow()
            try:
                return self.call(w, path[1:], a)
            finally:
                self.free.put(w)
        with self.lock:
            s = self.sess.get(a.get("sid"))
            if s and path == "/close":
                self.sess.pop(a["sid"])
        if s is None:
            return {"error": "unknown sid"}
        if path == "/close":
            self.free.put(s["w"])
            return {}
        s["t"] = time.time()
        return self.call(s["w"], path[1:], a)


def make_handler(pool):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send({"workers": pool.n, "busy": len(pool.sess)})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            a = json.loads(self.rfile.read(n) or b"{}")
            try:
                self._send(pool.handle(self.path, a))
            except queue.Empty:
                self._send({"error": "no free environment"}, 503)
    return H


def serve(port, workers, factory, fast, ready=None):
    pool = Pool(workers, factory, fast)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(pool))
    if ready is not None:
        ready.set()
    return srv, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fast", type=int, default=1)
    ap.add_argument("--factory", default="sw_server:default_factory")
    a = ap.parse_args()
    srv, pool = serve(a.port, a.workers, a.factory, a.fast)
    import signal, sys

    def stop(*_):
        for p in pool.procs:
            p.terminate()
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    print(f"SW_SERVER_READY port={a.port} workers={a.workers} fast={a.fast}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
