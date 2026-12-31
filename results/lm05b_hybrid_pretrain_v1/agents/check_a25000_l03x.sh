#!/bin/bash
# 2026-12-30 08:35 check: written for the L03 (4a) flag of the first anneal measurement (N = 24000; logit6 p99.9 +4.15% per
# 1000 steps), reviewed by the 08:35 red team before it was placed (v2: the guard against chains still running added after
# its supplementary review). Its content is part of the registered content of a QK extra measurement (12-27 22:50 item (3):
# per-head max logit, head-max mean and p99.9 on the 20 sequences, the dominant channel, separator use); the decomposition
# of the dominant channel 117 is in the N = 26000 set. It runs once, at the 12:45 check, after the N = 25000 chains have ended (start_a25000.log has its done
# line), and only runs reviewed scripts of the N = 25000 set with new arguments:
#   check_a25000_l23.py 3 16 24000 25000 -> l03p16_a25000.log (L03 pair 16/48, the layer's bound pair: its part of the global
#                                           max, the top channels and the k energy shares at separators; prints only)
#   check_a25000_logit6.py 24000 24500    -> logit6_l03x_a25000.log and logit6_24000_24500.json (500-step spacing; the
#                                           script prints the change per 1000 steps)
# logit6 recomputes step 24000, which the chain's logit6 (24000, 25000) also computes: the two 24000 lines should be identical.
# l03p16 and l03c117 as standing follow-ups stay stopped (00:55 item (1)). CPU only (CUDA_VISIBLE_DEVICES empty), nice 19, 3 threads, noclobber; one script at a time.
# Refuses to start if an output exists, an input is missing, a script is not the reviewed one, the code is not the v3.1
# code or the chains have not ended (start_a25000.log has its done line and no 'still running after' line, and no
# check_a25000_ chain or script process is alive). Saves the compute-apps reading before and after.
# Run: cd /root/autodl-tmp/lm05b_agents && (set -C; nohup setsid bash check_a25000_l03x.sh > l03x_a25000.log 2>&1 < /dev/null &)
cd /root/autodl-tmp/lm05b_agents || exit 1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
set -C
gpu() { { echo "# $(date '+%F %T') $1"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; } > "gpu_$1_l03x_a25000.txt" 2>&1; }
for f in l03p16_a25000.log logit6_l03x_a25000.log logit6_24000_24500.json gpu_before_l03x_a25000.txt gpu_end_l03x_a25000.txt; do
  if [ -e "$f" ]; then echo "exists: $f (no output is overwritten)"; exit 1; fi
done
for f in /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024500/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00025000/model.pt check_a25000_l23.py check_a25000_logit6.py start_a25000.log; do
  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi
done
if ! grep -q '^done' start_a25000.log; then echo "the N = 25000 chains have not ended (start_a25000.log has no done line): not started"; exit 1; fi
if grep -q 'still running after' start_a25000.log; then echo "start_a25000.log reports chains still running after 180 minutes: not started"; exit 1; fi
if pgrep -f 'check_a25000_(chain[ABC]\.sh|[a-z0-9]+\.py)' > /dev/null; then echo "a check_a25000_ chain or script is still running: not started"; exit 1; fi
for e in 'check_a25000_l23.py 515d22593f62e476' 'check_a25000_logit6.py ea16e97eab38f1e3'; do
  set -- $e
  h=$(sha256sum "$1" | cut -c1-16)
  if [ "$h" != "$2" ]; then echo "script: $1 is $h, not the reviewed $2: not started"; exit 1; fi
done
for e in 'config.py 915b43eef8b31e5a' 'model/gdn.py d135de36e2a4db15' 'data/loader.py 700d1ff483b2a982' 'train.py bc5f138b2b11ead7'; do
  set -- $e
  h=$(cd /root/autodl-tmp/lm05b/lm05b && sha256sum "$1" | cut -c1-16)
  if [ "$h" != "$2" ]; then echo "code state: $1 is $h, not the v3.1 $2: no script that imports lm05b starts"; exit 1; fi
done
echo "start $(date +%T)"
gpu before
nice -n 19 python3 check_a25000_l23.py 3 16 24000 25000 > l03p16_a25000.log 2>&1
echo "l03p16 exit $? $(date +%T)"
nice -n 19 python3 check_a25000_logit6.py 24000 24500 > logit6_l03x_a25000.log 2>&1
echo "logit6 exit $? $(date +%T)"
gpu end
echo "done $(date +%T)"
