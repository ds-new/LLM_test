#!/usr/bin/env python3
"""R12 (red team 12-28, rt_deliv_1415.md): replace the copy-paste residues that still start the 2 x A800 anneal with
AUTO_SHUTDOWN=1 (README.md, the line after the step_00022000 note; configs/train/a800x2_anneal.yaml line 4) by the
files next to this script. Comments and documentation only: the YAML file parses to the same config (checked before the
replace). Each file is replaced only from its known pre-R12 version (hash below); a file already at the R12 version is
left alone; any other version is not touched and reported. The diffs are README.md.diff and a800x2_anneal.yaml.diff.
    python3 apply_r12.py [--code /root/autodl-tmp/lm05b] [--check]
Exit status: 0 every file at the R12 version (now or before), 1 a file at an unexpected version (nothing done to it).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# code path, pre-R12 sha256[:16] (lm05b_v31 = the running code's copy), R12 file next to this script
FILES = [('README.md', '591c7f05193a842b', 'README.md'),
         ('configs/train/a800x2_anneal.yaml', 'a015bed597403ac2', 'a800x2_anneal.yaml')]


def h(p):
    if not os.path.exists(p):
        return 'absent'
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default='/root/autodl-tmp/lm05b')
    ap.add_argument('--check', action='store_true', help='report only')
    a = ap.parse_args(argv)
    bad = 0
    for rel, old, mine in FILES:
        dst, src = os.path.join(a.code, rel), os.path.join(HERE, mine)
        have, new = h(dst), h(src)
        if have == new:
            print(f'[r12] already replaced {rel}')
            continue
        if have != old:
            print(f'[r12] {rel} is at {have}, neither the pre-R12 {old} nor the R12 {new}: not touched')
            bad += 1
            continue
        if rel.endswith('.yaml'):
            import yaml
            with open(dst) as f1, open(src) as f2:
                if yaml.safe_load(f1) != yaml.safe_load(f2):
                    print(f'[r12] {rel}: the R12 file does not parse to the same config: not touched')
                    bad += 1
                    continue
        if a.check:
            print(f'[r12] would replace {rel} ({old} -> {new})')
            continue
        shutil.copy2(src, dst + '.r12new')
        os.chmod(dst + '.r12new', os.stat(dst).st_mode)
        os.replace(dst + '.r12new', dst)
        print(f'[r12] replaced {rel} ({old} -> {h(dst)})')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
