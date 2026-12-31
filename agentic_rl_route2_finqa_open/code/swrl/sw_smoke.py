#!/usr/bin/env python3
"""Machine smoke test (run in sw_env): pool of 4 envs, gold and random episodes, step time with and without
info['valid'], context-budget triggers. Prints SMOKE_OK.   python sw_smoke.py [--tasks boil,find-plant,use-thermometer]"""
import argparse, json, os, random, statistics, subprocess, sys, time  # noqa: E401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sw_client import SWClient  # noqa: E402
from sw_env import SWEpisode, call_text, step_limit  # noqa: E402

RAND = ("look around", "inventory", "wait1", "open door to kitchen", "go to kitchen", "go to hallway",
        "pick up thermometer", "focus on water", "eat the moon", "open cupboard", "activate stove")


def start(port, fast, workers, factory):
    p = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sw_server.py"),
                          "--port", str(port), "--workers", str(workers), "--fast", str(fast), "--factory", factory],
                         stdout=subprocess.PIPE, text=True)
    assert "SW_SERVER_READY" in p.stdout.readline()
    return p


def run(cli, task, var, gold, policy, rng):
    spec = {"task": task, "var": var, "gold_len": len(gold), "step_limit": step_limit(len(gold))}
    ep = SWEpisode(spec, cli)
    ep.start()
    cmds = list(gold) if policy == "gold" else [rng.choice(RAND) for _ in range(spec["step_limit"])]
    for c in cmds:
        _, cont = ep.step(call_text("act", {"command": c}))
        if cont is None:
            break
    if not ep.done:
        cli.close(ep.sid)
    ms = [r["ms"] for r in ep.turns if r.get("ms") is not None]
    return dict(ep.summary(), ms=statistics.median(ms) if ms else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="boil,find-plant,use-thermometer"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--factory", default="sw_server:default_factory"); ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args(argv)
    rng = random.Random(0)
    res = {}
    for fast in (0, 1):
        srv = start(a.port + fast, fast, a.workers, a.factory)
        try:
            cli = SWClient(f"http://127.0.0.1:{a.port + fast}")
            t0 = time.time()
            for task in a.tasks.split(","):
                var = cli.variations(task)["train"][0]
                o = cli.open(task, var, gold=True)
                cli.close(o["sid"])
                for pol in ("gold", "random"):
                    r = run(cli, task, var, o["gold"], pol, rng)
                    res[f"fast{fast}|{task}|{pol}"] = r
                    print(f"fast={fast} {task} var={var} {pol}: score={r['score']} steps={r['steps']}/{r['limit']} "
                          f"invalid={r['n_invalid']} compressed={r['n_compressed']} cut={r['n_cut']} median_ms={r['ms']}")
            print(f"fast={fast} wall {time.time() - t0:.1f}s")
        finally:
            srv.terminate()
            srv.wait(timeout=30)
    for task in a.tasks.split(","):
        assert res[f"fast0|{task}|gold"]["score"] == res[f"fast1|{task}|gold"]["score"], task  # same dynamics
    print(json.dumps({k: v["ms"] for k, v in res.items()}))
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
