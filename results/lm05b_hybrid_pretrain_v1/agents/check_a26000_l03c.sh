#!/bin/bash
# 2026-12-30 12:45 check: written with mk_l03c117.py for the anneal measurement check N = 26000, from the reviewed wrapper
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
if [ "$h" != "c79a717f90a2c7a6" ]; then echo "script: check_a26000_l03.py is $h, not the reviewed c79a717f90a2c7a6: not started"; exit 1; fi
for e in 'config.py 915b43eef8b31e5a' 'model/gdn.py d135de36e2a4db15' 'data/loader.py 700d1ff483b2a982' 'train.py bc5f138b2b11ead7'; do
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
