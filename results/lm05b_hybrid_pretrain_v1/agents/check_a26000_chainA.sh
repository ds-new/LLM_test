#!/bin/bash
# 2026-12-30 12:45 check: derived for the anneal measurement check N = 26000 by mk_anneal.py.
# Chain A (follows check_2240_chainA.sh): checkpoint reads, QK, layer-0 shares, fixed sequences, sinks, logits and the
# small table, on P = 25000 (deleted at the 27000 save), H = 25500 and N = 26000 (its optim.pt is removed at the 26500 save), so it starts first,
# together with chain B (at most two heavy jobs). logitsplit (chain E at 22:40) runs here because it reads P;
# chain D (duplicate-document tests) and chain F (l03p16, l03c117) are not part of the anneal set (00:55 item 1).
# CPU only (CUDA_VISIBLE_DEVICES empty), nice 19, 3 threads; noclobber and the guard below keep every output new.
# Started by check_a26000_start.sh (or: (set -C; bash check_a26000_chainA.sh > chainA_a26000.log 2>&1 < /dev/null &)).
cd /root/autodl-tmp/lm05b_agents || exit 1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
set -C
for f in ckpt_a26000.log floor_a26000.log wq_a26000.log qkchan2_a26000.log qkchan_a26000.log gain23_a26000.log qkall_a26000.log floor2_a26000.log ext_a26000.log extsum_a26000.log diag3_a26000.log sink20_a26000.log logit6_a26000.log logitsplit_a26000.log l23p19_a26000.log l03p17_a26000.log qkpair_a26000.log track_a26000.log floor2_26000.json floor_all_26000.json sink20_a26000.json logit6_25000_26000.json logitsplit_a26000.json track_a26000.json track_a26000.tsv; do
  if [ -e "$f" ]; then echo "exists: $f (no output is overwritten)"; exit 1; fi
done
for f in /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00025000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00025500/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00026000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00026000/meta.json /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00007671/model.pt track_a25000.json; do
  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi
done
if [ ! -e /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00026000/optim.pt ]; then echo "warning: /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00026000/optim.pt missing (only the newest checkpoint keeps it): ckpt prints no AdamW block, the norm-group value is n/a"; fi
echo "start $(date +%T)"
nice -n 19 python3 check_a26000_ckpt.py 26000 25000 > ckpt_a26000.log 2>&1
nice -n 19 python3 check_a26000_floor.py 26000 > floor_a26000.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_a26000_wq.py 26000 > wq_a26000.log 2>&1
nice -n 19 python3 check_a26000_qkchan2.py 25000 26000 > qkchan2_a26000.log 2>&1
nice -n 19 python3 check_a26000_qkchan.py 25000 26000 > qkchan_a26000.log 2>&1
nice -n 19 python3 check_a26000_gain23.py > gain23_a26000.log 2>&1
nice -n 19 python3 check_a26000_qkall.py 25000 25500 26000 > qkall_a26000.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_a26000_floor2.py 7671 25000 26000 > floor2_a26000.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_a26000_ext_diag.py 25000 26000 > ext_a26000.log 2>&1
nice -n 19 python3 check_0200_extsum.py ext_a26000.log > extsum_a26000.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_a26000_diag3.py 26000 > diag3_a26000.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_a26000_sink20.py 25000 26000 > sink20_a26000.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_a26000_logit6.py 25000 26000 > logit6_a26000.log 2>&1
echo "logit6 done $(date +%T)"
nice -n 19 python3 check_a26000_logitsplit.py 25000 26000 > logitsplit_a26000.log 2>&1
echo "logitsplit done $(date +%T)"
nice -n 19 python3 check_a26000_l23.py 23 19 25000 26000 > l23p19_a26000.log 2>&1
nice -n 19 python3 check_a26000_l23.py 3 17 25000 26000 > l03p17_a26000.log 2>&1
nice -n 19 python3 check_a26000_qkpair.py 25000 25500 26000 > qkpair_a26000.log 2>&1
echo "qkpair done $(date +%T)"
nice -n 19 python3 check_a26000_track.py > track_a26000.log 2>&1
echo "track done $(date +%T)"
echo "done $(date +%T)"
