#!/usr/bin/env python3
"""Default-off check for the 2027-01-02 mixture-of-experts option (moe_experts; default 0 = dense MLP).

Builds the tiny model from configs/model/tiny_hybrid.yaml with the Gated DeltaNet-2 code tree (the code of the four
01-02 ablations) and with the MoE tree, for the default config, gdn_decay=channel (KDA) and gdn_decay=channel
gdn_gates=channel (Gated DeltaNet-2), on CPU with the exact recurrent GDN reference, and compares: the parameter
names, shapes and values after seeded init (sha256 over the state dict), the logits on fixed token ids with document
separators (eval), and in training mode the loss sums and every parameter's gradient (sha256) for z_loss 0 and 1e-4.
The option is off in all three configs, so everything must be bit-identical.
    python3 verify_off_moe_0102.py OLD_REPO NEW_REPO
"""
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
for name, over in (("default", {}), ("kda", {"gdn_decay": "channel"}),
                   ("gdn2", {"gdn_decay": "channel", "gdn_gates": "channel"})):
    cfg = load_model_config(sys.argv[1] + "/configs/model/tiny_hybrid.yaml")
    for k, v in over.items():
        setattr(cfg, k, v)
    cfg.validate()
    torch.manual_seed(1234)
    m = LM(cfg)
    h = hashlib.sha256()
    names = []
    for n, t in m.state_dict().items():
        names.append([n, list(t.shape)])
        h.update(n.encode()); h.update(t.detach().float().contiguous().numpy().tobytes())
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, cfg.vocab_size, (2, 96), generator=g)
    ids[0, 30] = 0
    ids[1, 61] = 0
    m.eval()
    with torch.no_grad():
        logits = m(ids).float()
    m.train()
    train = {}
    for z in (0.0, 1e-4):
        m.zero_grad(set_to_none=True)
        o = m(ids, torch.roll(ids, -1, 1), z_loss=z)
        (o["ce_sum"] + z * o["z_sum"]).backward()
        gh = hashlib.sha256()
        for n, p in m.named_parameters():
            gh.update(n.encode()); gh.update(p.grad.float().contiguous().numpy().tobytes())
        train[str(z)] = {"keys": sorted(o), "ce_sum": float(o["ce_sum"]), "z_sum": float(o["z_sum"]),
                         "lse_sum": float(o["lse_sum"]), "grad_sha": gh.hexdigest()}
    out[name] = {"state_sha": h.hexdigest(), "names": names, "n_params": m.num_params(),
                 "logits_sha": hashlib.sha256(logits.numpy().tobytes()).hexdigest(), "train": train}
print(json.dumps(out))
'''


def run(repo):
    r = subprocess.run([sys.executable, "-c", CHILD, repo], capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


old, new = run(sys.argv[1]), run(sys.argv[2])
ok = True
for name in ("default", "kda", "gdn2"):
    same = {k: old[name][k] == new[name][k] for k in ("state_sha", "names", "n_params", "logits_sha", "train")}
    ok &= all(same.values())
    t = new[name]["train"]["0.0"]
    print(f"{name}: params {new[name]['n_params']:,}; identical: {same}; train ce_sum {t['ce_sum']:.4f}, keys {t['keys']}")
print("RESULT", "identical" if ok else "DIFFERENT")
sys.exit(0 if ok else 1)
