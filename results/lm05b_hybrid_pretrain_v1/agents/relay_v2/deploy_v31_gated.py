#!/usr/bin/env python3
"""Deploy patch v3.1 as lm05b_agents/patch_v31/deploy_v31.sh does (same nine files, same hash table, same orig/ backups),
with two red-team changes (redteam/rt_deliv_1415.md):
  R2  the gate is the GPU process table, the GPU memory in use and anchored command-line patterns (relay_lib.busy_state),
      not a pgrep substring match that any command line containing "run_train.sh" or "lm05b.train" trips;
  P4  every changed file is first written next to its target as .new; only when all are written are they moved into
      place, so a failure while writing changes nothing, and a failure while moving is reported as a partial deploy
      that a rerun completes (each file is accepted at its pre-v3, v3 or v3.1 version).
    python3 deploy_v31_gated.py [--code /root/autodl-tmp/lm05b] [--patch /root/autodl-tmp/lm05b_agents/patch_v31]
                                [--backup-dir PATCH/orig] [--no-gate]
--no-gate and --backup-dir are for the relay's preflight on a temporary copy of the code.
Exit status: 0 deployed or already at v3.1; 1 refused, nothing changed; 3 partially deployed (rerun this script).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relay_lib  # noqa: E402

# file, pre-v3 (running stage 1), v3, v3.1: copied from patch_v31/deploy_v31.sh (a relay_v2 test checks they are equal)
F = [('lm05b/config.py', '02316aaab60162b1', '968f6d51d90f6ec8', '915b43eef8b31e5a'),
     ('lm05b/train.py', '95716f6396ca54bd', '651f19d8f635a685', 'bc5f138b2b11ead7'),
     ('lm05b/data/loader.py', 'e40eca674cdb92bc', 'e40eca674cdb92bc', '700d1ff483b2a982'),
     ('lm05b/model/gdn.py', '84a7c82b24dfb958', '84a7c82b24dfb958', 'd135de36e2a4db15'),
     ('scripts/run_train.sh', '74c67a54295b87e8', 'db5848c6c49c9d23', 'db5848c6c49c9d23'),
     ('scripts/launch_stage1.sh', 'f67c0a30b8fb41a7', 'c07db748e7541fda', 'c07db748e7541fda'),
     ('configs/train/long_ctx.yaml', 'e2a5ca39842be395', '2a2cf53db6b32541', '2a2cf53db6b32541'),
     ('tests/test_train_e2e.py', '8592c7085c34539e', '188013894a18e7c5', '188013894a18e7c5'),
     ('tests/test_v31.py', 'absent', 'absent', '16e8d90fa28108e0')]
TAG = '[deploy_v31g]'


def h(p: str) -> str:
    if not os.path.exists(p):
        return 'absent'
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default='/root/autodl-tmp/lm05b')
    ap.add_argument('--patch', default='/root/autodl-tmp/lm05b_agents/patch_v31')
    ap.add_argument('--backup-dir', default=None, help='default: PATCH/orig, as deploy_v31.sh')
    ap.add_argument('--no-gate', action='store_true')
    a = ap.parse_args(argv)
    code, patch = a.code, a.patch
    backup = a.backup_dir or os.path.join(patch, 'orig')
    if not a.no_gate:
        s = relay_lib.busy_state()
        if not s['free']:
            print(f'{TAG} not deploying, nothing changed: GPUs or training not idle ({s["reason"]})')
            return 1
    bad = [f for f, base, v3, new in F
           if h(os.path.join(code, f)) not in (base, v3, new) or h(os.path.join(patch, 'tree', f)) != new]
    if bad:
        print(f'{TAG} unexpected file versions, nothing changed: ' + ', '.join(bad))
        return 1
    todo = [f for f, _, _, new in F if h(os.path.join(code, f)) != new]
    for f, _, _, new in F:
        if f not in todo:
            print(f'{TAG} already at v3.1 {f}')
    # phase 1: back up and write every .new (nothing in the code changes yet)
    written = []
    try:
        for f in todo:
            dst = os.path.join(code, f)
            if os.path.exists(dst):
                os.makedirs(os.path.dirname(os.path.join(backup, f)), exist_ok=True)
                shutil.copy2(dst, os.path.join(backup, f))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(patch, 'tree', f), dst + '.new')
            written.append(dst + '.new')
            if os.path.exists(dst):
                os.chmod(dst + '.new', os.stat(dst).st_mode)
            if h(dst + '.new') != dict((x[0], x[3]) for x in F)[f]:
                raise OSError(f'{dst}.new does not have the v3.1 hash after the copy')
    except OSError as e:
        for p in written:
            try:
                os.remove(p)
            except OSError:
                pass
        print(f'{TAG} could not write the new files ({e!r}); nothing changed')
        return 1
    # phase 2: move them into place
    done = []
    try:
        for f in todo:
            dst = os.path.join(code, f)
            os.replace(dst + '.new', dst)
            done.append(f)
            print(f'{TAG} deployed {f} {h(dst)}')
    except OSError as e:
        left = [f for f in todo if f not in done]
        print(f'{TAG} PARTIALLY DEPLOYED ({e!r}): {len(done)} of {len(todo)} files are at v3.1, not yet: '
              + ', '.join(left) + '. The code is in a mixed state: rerun this script (or deploy_v31.sh); it accepts '
              'every file at its pre-v3, v3 or v3.1 version and completes the deploy.')
        return 3
    wrong = [f for f, _, _, new in F if h(os.path.join(code, f)) != new]
    if wrong:
        print(f'{TAG} PARTIALLY DEPLOYED: not at v3.1 after the move: ' + ', '.join(wrong) + '; rerun this script')
        return 3
    print(f'{TAG} all {len(F)} files at v3.1 ({len(todo)} deployed now)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
