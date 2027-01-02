#!/usr/bin/env python3
"""Default-off check for the 2027-01-02 Gated DeltaNet-2 option (gdn_gates; default scalar).

Builds the tiny model from configs/model/tiny_hybrid.yaml with the old code tree and with the new one, for the default
config and for gdn_decay=channel (the KDA run), on CPU with the exact recurrent GDN reference, and compares: the
parameter names, shapes and values after seeded init (sha256 over the state dict), and the logits on fixed token ids
with document separators. The option is off in both configs, so everything must be bit-identical.
    python3 verify_off_0102.py OLD_REPO NEW_REPO
"""
import hashlib
import json
import subprocess
import sys

CHILD = r'''
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import torch
from lm05b.config import load_model_config
from lm05b.model.model import LM
out = {}
for name, over in (("default", {}), ("kda", {"gdn_decay": "channel"})):
    cfg = load_model_config(sys.argv[1] + "/configs/model/tiny_hybrid.yaml")
    for k, v in over.items():
        setattr(cfg, k, v)
    cfg.validate()
    torch.manual_seed(1234)
    m = LM(cfg).eval()
    h = hashlib.sha256()
    names = []
    for n, t in m.state_dict().items():
        names.append([n, list(t.shape)])
        h.update(n.encode()); h.update(t.detach().float().contiguous().numpy().tobytes())
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, cfg.vocab_size, (2, 96), generator=g)
    ids[0, 30] = 0
    ids[1, 61] = 0
    with torch.no_grad():
        logits = m(ids).float()
    out[name] = {"state_sha": h.hexdigest(), "names": names, "n_params": m.num_params(),
                 "logits_sha": hashlib.sha256(logits.numpy().tobytes()).hexdigest(),
                 "logits_abs_mean": float(logits.abs().mean())}
print(json.dumps(out))
'''


def run(repo):
    r = subprocess.run([sys.executable, "-c", CHILD, repo], capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


old, new = run(sys.argv[1]), run(sys.argv[2])
ok = True
for name in ("default", "kda"):
    same = {k: old[name][k] == new[name][k] for k in ("state_sha", "names", "n_params", "logits_sha")}
    ok &= all(same.values())
    print(f"{name}: params {new[name]['n_params']:,}; identical: {same}; logits |mean| {new[name]['logits_abs_mean']:.6f}")
print("RESULT", "identical" if ok else "DIFFERENT")
sys.exit(0 if ok else 1)
