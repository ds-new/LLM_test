"""Read-only: every diagnostics pass of t0102_moe as one JSON list, one entry per pass and MoE layer, with the keys
of the moe_* diagnostics (training-time share max / min / cv since the previous pass, balance loss, router z, router
entropy and probe shares on the probe batch), prefix moe_ dropped. Reads runs/t0102_moe/metrics.jsonl; prints JSON.
    cd /root/autodl-tmp/lm05b_agents/abl_0102 && python3 -I routing_0102.py > records/moe_routing_0102.json
"""
import json
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/runs/t0102_moe/metrics.jsonl"
out = []
for line in open(PATH):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    lay = {}
    for k, v in r.items():
        if k.startswith("diag/L") and "/moe_" in k:
            layer, stat = k[len("diag/"):].split("/")
            lay.setdefault(layer, {})[stat[len("moe_"):]] = v
    out += [dict(step=r["step"], layer=layer, **lay[layer]) for layer in sorted(lay)]
print(json.dumps(out))
