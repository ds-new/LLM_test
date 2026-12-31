#!/bin/bash
# Deploy patch v3.1 = patch v3 (start-up config check, GDN decay logging, status file, --set accumulates) plus the 12-28
# logging additions: per-source training loss (source_loss_interval, default every 100 steps), layer-0 floor / g < -5
# shares per head on a fixed probe at every diag (diag_interval), and optim.qk_gain_wd (QK-norm gain weight decay, off by
# default; decision item 8). Use INSTEAD of deploy_v3.sh, and only after the user-approved stage-1 end, while no training
# runs: bash lm05b_agents/patch_v31/deploy_v31.sh   (accepts each file at its pre-v3, v3 or v3.1 version)
set -euo pipefail
R=/root/autodl-tmp; P=$R/lm05b_agents/patch_v31
if pgrep -f "lm05b.train" >/dev/null || pgrep -f "run_train.sh" >/dev/null; then
  echo "[deploy_v31] a training process or launcher is running: not deploying"; exit 1
fi
python3 - <<'EOF'
import hashlib, os, shutil
R = '/root/autodl-tmp'; P = R + '/lm05b_agents/patch_v31'
def h(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16] if os.path.exists(p) else 'absent'
# file, pre-v3 (running stage 1), v3, v3.1
F = [('lm05b/config.py', '02316aaab60162b1', '968f6d51d90f6ec8', '915b43eef8b31e5a'),
     ('lm05b/train.py', '95716f6396ca54bd', '651f19d8f635a685', 'bc5f138b2b11ead7'),
     ('lm05b/data/loader.py', 'e40eca674cdb92bc', 'e40eca674cdb92bc', '700d1ff483b2a982'),
     ('lm05b/model/gdn.py', '84a7c82b24dfb958', '84a7c82b24dfb958', 'd135de36e2a4db15'),
     ('scripts/run_train.sh', '74c67a54295b87e8', 'db5848c6c49c9d23', 'db5848c6c49c9d23'),
     ('scripts/launch_stage1.sh', 'f67c0a30b8fb41a7', 'c07db748e7541fda', 'c07db748e7541fda'),
     ('configs/train/long_ctx.yaml', 'e2a5ca39842be395', '2a2cf53db6b32541', '2a2cf53db6b32541'),
     ('tests/test_train_e2e.py', '8592c7085c34539e', '188013894a18e7c5', '188013894a18e7c5'),
     ('tests/test_v31.py', 'absent', 'absent', '16e8d90fa28108e0')]
bad = [f for f, base, v3, new in F if h(R + '/lm05b/' + f) not in (base, v3, new) or h(P + '/tree/' + f) != new]
if bad:
    raise SystemExit('[deploy_v31] unexpected file versions, nothing changed: ' + ', '.join(bad))
os.makedirs(P + '/orig', exist_ok=True)
for f, base, v3, new in F:
    dst = R + '/lm05b/' + f
    if h(dst) == new:
        print('[deploy_v31] already at v3.1', f); continue
    if os.path.exists(dst):
        os.makedirs(os.path.dirname(P + '/orig/' + f), exist_ok=True)
        shutil.copy2(dst, P + '/orig/' + f)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(P + '/tree/' + f, dst + '.new')
    if os.path.exists(dst):
        os.chmod(dst + '.new', os.stat(dst).st_mode)
    os.replace(dst + '.new', dst)
    print('[deploy_v31] deployed', f, h(dst))
EOF
