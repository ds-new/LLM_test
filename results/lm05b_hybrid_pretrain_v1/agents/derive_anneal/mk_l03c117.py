#!/usr/bin/env python3
# 2026-12-30 12:45 check: derives the channel-117 decomposition of 12-30 11:10 decision (2) for the anneal measurement check
# N = 26000. It applies mk_anneal.py's own path map (MAP_BLOCK, Edit, check_py, imported from the reviewed mk_anneal.py
# 616d3caaa20edb12) to stage 1's check_2155_l03.py (62b179b1e784bc71) and writes, without overwriting:
#   check_a26000_l03.py  - the source with its one checkpoint path literal wrapped; every other line is the source's
#   check_a26000_l03c.sh - runs it once, after the N = 26000 chains: check_a26000_l03.py 3 117 25000 26000
# Usage: python3 -I mk_l03c117.py --mk DIR_OF_mk_anneal.py --src DIR_OF_check_2155_l03.py --out DIR [--manifest FILE]
import argparse, hashlib, importlib.util, os, subprocess, sys

SRC = 'check_2155_l03.py'
SRC_SHA = '62b179b1e784bc71'
MK_SHA = '616d3caaa20edb12'
LIT = "'/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt'"
STAMP = '2026-12-30 12:45 check'
V31 = "'config.py 915b43eef8b31e5a' 'model/gdn.py d135de36e2a4db15' 'data/loader.py 700d1ff483b2a982' 'train.py bc5f138b2b11ead7'"

SH = r'''#!/bin/bash
# @@STAMP@@: written with mk_l03c117.py for the anneal measurement check N = 26000, from the reviewed wrapper
# check_a25000_l03x.sh (version 2, 81640d0d5fdee047). It runs the decomposition of L03's dominant channel 117, the rest of
# the registered content of the QK extra measurement for the L03 (4a) flag of 12-30 08:35 (12-30 11:10 decision (2);
# 12-27 22:50 item (3)), once, at the check after the 26000 save, after the N = 26000 chains have ended:
#   check_a26000_l03.py 3 117 25000 26000 -> l03c117_a26000.log (per-head max logit, head-max mean and p99.9 on the
#                                            20 sequences; the global max with channel 117's part and the top channels;
#                                            k energy shares at separators; prints only)
# CPU only (CUDA_VISIBLE_DEVICES empty), nice 19, 3 threads, noclobber; one script. Refuses to start if an output exists,
# an input is missing, the script is not the reviewed one, the code is not the v3.1 code or the chains have not ended
# (start_a26000.log has its done line and no 'still running after' line, and no check_a26000_ chain or script process
# is alive). Saves the compute-apps reading before and after.
# Run: cd /root/autodl-tmp/lm05b_agents && (set -C; nohup setsid bash check_a26000_l03c.sh > l03c_a26000.log 2>&1 < /dev/null &)
cd /root/autodl-tmp/lm05b_agents || exit 1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
set -C
gpu() { { echo "# $(date '+%F %T') $1"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } > "gpu_$1_l03c_a26000.txt" 2>&1; }
for f in l03c117_a26000.log gpu_before_l03c_a26000.txt gpu_end_l03c_a26000.txt; do
  if [ -e "$f" ]; then echo "exists: $f (no output is overwritten)"; exit 1; fi
done
for f in /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00025000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00026000/model.pt check_a26000_l03.py start_a26000.log; do
  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi
done
if ! grep -q '^done' start_a26000.log; then echo "the N = 26000 chains have not ended (start_a26000.log has no done line): not started"; exit 1; fi
if grep -q 'still running after' start_a26000.log; then echo "start_a26000.log reports chains still running after 180 minutes: not started"; exit 1; fi
if pgrep -f 'check_a26000_(chain[ABC]\.sh|[a-z0-9_]+\.py)' > /dev/null; then echo "a check_a26000_ chain or script is still running: not started"; exit 1; fi
h=$(sha256sum check_a26000_l03.py | cut -c1-16)
if [ "$h" != "@@L03SHA@@" ]; then echo "script: check_a26000_l03.py is $h, not the reviewed @@L03SHA@@: not started"; exit 1; fi
for e in @@V31@@; do
  set -- $e
  h=$(cd /root/autodl-tmp/lm05b/lm05b && sha256sum "$1" | cut -c1-16)
  if [ "$h" != "$2" ]; then echo "code state: $1 is $h, not the v3.1 $2: no script that imports lm05b starts"; exit 1; fi
done
echo "start $(date +%T)"
gpu before
nice -n 19 python3 check_a26000_l03.py 3 117 25000 26000 > l03c117_a26000.log 2>&1
echo "l03c117 exit $? $(date +%T)"
gpu end
echo "done $(date +%T)"
'''


def sha16(b):
    return hashlib.sha256(b).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mk', required=True)
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest')
    a = ap.parse_args()
    mkp = os.path.join(a.mk, 'mk_anneal.py')
    mkb = open(mkp, 'rb').read()
    assert sha16(mkb) == MK_SHA, 'mk_anneal.py is %s, not %s' % (sha16(mkb), MK_SHA)
    spec = importlib.util.spec_from_file_location('mk_anneal', mkp)
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    srcb = open(os.path.join(a.src, SRC), 'rb').read()
    assert sha16(srcb) == SRC_SHA, '%s is %s, not %s' % (SRC, sha16(srcb), SRC_SHA)
    text = srcb.decode('utf-8')
    e = mk.Edit(SRC, text)
    e.sub(LIT, '_CkptPath(%s)' % LIT, 1)
    head = ['# %s: derived for the anneal measurement check N = 26000 by mk_l03c117.py from %s (sha256 %s), the channel-117'
            % (STAMP, SRC, SRC_SHA),
            '# decomposition of 12-30 11:10 decision (2); the path map and the line edit are mk_anneal.py\'s (616d3caaa20edb12).',
            '# Changed lines: the checkpoint path literal wrapped by the path map; every other line is the source\'s.']
    e.prepend(head + mk.MAP_BLOCK)
    py = e.text()
    mk.check_py('check_a26000_l03.py', py, 1, [])
    rem, add = mk.diff_lines(text, py)
    erem, eadd = e.expected()
    assert (sorted(rem), sorted(add)) == (erem, eadd), 'diff differs from the edits'
    pyb = py.encode('utf-8')
    sh = SH.replace('@@STAMP@@', STAMP).replace('@@L03SHA@@', sha16(pyb)).replace('@@V31@@', V31)
    assert '@@' not in sh
    r = subprocess.run(['bash', '-n'], input=sh.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, data in (('check_a26000_l03.py', pyb), ('check_a26000_l03c.sh', sh.encode('utf-8'))):
        p = os.path.join(a.out, name)
        assert not os.path.exists(p), 'exists: ' + p
        with open(p, 'xb') as f:
            f.write(data)
        rows.append('%s  %s  %d' % (name, sha16(data), len(data)))
        print(rows[-1])
    if a.manifest:
        with open(a.manifest, 'x') as f:
            f.write('# MANIFEST of the files mk_l03c117.py wrote (channel-117 decomposition for N = 26000)\n'
                    '# name  sha256[:16]  bytes; source %s %s, mk_anneal.py %s\n' % (SRC, SRC_SHA, MK_SHA))
            f.write('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
