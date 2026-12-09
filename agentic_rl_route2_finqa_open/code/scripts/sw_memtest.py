#!/usr/bin/env python3
"""CPU-only memory test of the ScienceWorld pool: ROUNDS x the 142 dev episodes, gold actions replayed,
all episodes of a round concurrently (as the in-training evaluation does). Prints pool RSS after each round.
  python3 sw_memtest.py URL DEV_JSONL ROUNDS POOL_PGID"""
import json, subprocess, sys, threading, time, urllib.error, urllib.request

url, dev, rounds, pgid = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
rows = [json.loads(l)["metadata"]["sw"] for l in open(dev)]


def post(p, a, t=900):
    for k in range(8):  # the stdlib HTTP server has a short accept queue: retry refused / reset connections
        try:
            req = urllib.request.Request(url + p, data=json.dumps(a).encode(), headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=t).read())
        except (ConnectionError, urllib.error.URLError):
            if k == 7:
                raise
            time.sleep(0.3 * (k + 1))


def rss():
    out = subprocess.run(["ps", "-o", "rss=", "-g", pgid], capture_output=True, text=True).stdout.split()
    return sum(int(x) for x in out) / 1048576, len(out)


def ep(r, res):
    try:
        o = post("/open", {"task": r["task"], "var": r["var"]})
        if "error" in o:
            res.append(("open_err", o["error"][:160], 0, []))
            return
        sid, score, ms, err = o["sid"], 0, [], None
        for c in r["gold"]:
            s = post("/step", {"sid": sid, "cmd": c})
            if "error" in s:
                err = s["error"][:160]
                break
            score = s["score"]
            ms.append(s["ms"])
            if s["done"]:
                break
        post("/close", {"sid": sid})
        res.append(("err" if err else "ok", err, score, ms))
    except Exception as e:  # noqa: BLE001
        res.append(("exc", repr(e)[:160], 0, []))


g, n = rss()
print(f"round 0 (pool just started): rss {g:.1f} GB over {n} processes", flush=True)
for k in range(1, rounds + 1):
    res, t0 = [], time.time()
    cur = [rows[(i + (k - 1) * 142) % len(rows)] for i in range(142)]  # 142 at a time, cycling through the file
    th = [threading.Thread(target=ep, args=(r, res)) for r in cur]
    for t in th:
        t.start()
        time.sleep(0.01)
    [t.join() for t in th]
    ms = sorted(m for x in res for m in x[3])
    kinds = {}
    for x in res:
        kinds[x[0]] = kinds.get(x[0], 0) + 1
    g, n = rss()
    print(f"round {k}: {time.time() - t0:.0f}s {kinds} mean_score {sum(x[2] for x in res) / len(res):.1f} "
          f"steps {len(ms)} step_ms mean {sum(ms) / max(1, len(ms)):.0f} p99 {ms[int(len(ms) * .99)] if ms else 0:.0f} "
          f"max {ms[-1] if ms else 0:.0f} | rss {g:.1f} GB over {n} processes", flush=True)
    for x in [x for x in res if x[0] != "ok"][:3]:
        print("   ", x[0], x[1], flush=True)
