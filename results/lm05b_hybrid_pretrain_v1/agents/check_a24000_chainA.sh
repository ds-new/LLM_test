#!/bin/bash
# 2026-12-30 04:30 check: derived for the first anneal measurement check (N = 24000) by mk_anneal.py.
# Chain A (follows check_2240_chainA.sh): checkpoint reads, QK, layer-0 shares, fixed sequences, sinks, logits and the
# small table, on P = 23000 (deleted at the 25000 save), H = 23500 and N = 24000 (its optim.pt is removed at the 24500 save), so it starts first,
# together with chain B (at most two heavy jobs). logitsplit (chain E at 22:40) runs here because it reads P;
# chain D (duplicate-document tests) and chain F (l03p16, l03c117) are not part of the anneal set (00:55 item 1).
# CPU only (CUDA_VISIBLE_DEVICES empty), nice 19, 3 threads; noclobber and the guard below keep every output new.
# Started by check_a24000_start.sh (or: (set -C; bash check_a24000_chainA.sh > chainA_a24000.log 2>&1 < /dev/null &)).
cd /root/autodl-tmp/lm05b_agents || exit 1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
set -C
for f in ckpt_a24000.log floor_a24000.log wq_a24000.log qkchan2_a24000.log qkchan_a24000.log gain23_a24000.log qkall_a24000.log floor2_a24000.log ext_a24000.log extsum_a24000.log diag3_a24000.log sink20_a24000.log logit6_a24000.log logitsplit_a24000.log l23p19_a24000.log l03p17_a24000.log l23p17_a24000.log qkpair_a24000.log track_a24000.log floor2_24000.json floor_all_23000.json floor_all_24000.json sink20_a24000.json logit6_23000_24000.json logitsplit_a24000.json track_a24000.json track_a24000.tsv; do
  if [ -e "$f" ]; then echo "exists: $f (no output is overwritten)"; exit 1; fi
done
for f in /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00023000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00023500/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/model.pt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/meta.json /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00007671/model.pt floor2_2240.log ckpt_2240.log sink20_2240.json qkchan2_2240.log ext_2240.log logitsplit_2240.json; do
  if [ ! -e "$f" ]; then echo "missing: $f"; exit 1; fi
done
if [ ! -e /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/optim.pt ]; then echo "warning: /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00024000/optim.pt missing (only the newest checkpoint keeps it): ckpt prints no AdamW block, the norm-group value is n/a"; fi
echo "start $(date +%T)"
nice -n 19 python3 check_a24000_ckpt.py 24000 23000 > ckpt_a24000.log 2>&1
nice -n 19 python3 check_a24000_floor.py 24000 > floor_a24000.log 2>&1
echo "floor done $(date +%T)"
nice -n 19 python3 check_a24000_wq.py 24000 > wq_a24000.log 2>&1
nice -n 19 python3 check_a24000_qkchan2.py 23000 24000 > qkchan2_a24000.log 2>&1
nice -n 19 python3 check_a24000_qkchan.py 23000 24000 > qkchan_a24000.log 2>&1
nice -n 19 python3 check_a24000_gain23.py > gain23_a24000.log 2>&1
nice -n 19 python3 check_a24000_qkall.py 23000 23500 24000 > qkall_a24000.log 2>&1
echo "ckpt done $(date +%T)"
nice -n 19 python3 check_a24000_floor2.py 7671 23000 24000 > floor2_a24000.log 2>&1
echo "floor2 done $(date +%T)"
nice -n 19 python3 check_a24000_ext_diag.py 23000 24000 > ext_a24000.log 2>&1
nice -n 19 python3 check_0200_extsum.py ext_a24000.log > extsum_a24000.log 2>&1
echo "ext done $(date +%T)"
nice -n 19 python3 check_a24000_diag3.py 23000 24000 > diag3_a24000.log 2>&1
echo "diag3 done $(date +%T)"
nice -n 19 python3 check_a24000_sink20.py 23000 24000 > sink20_a24000.log 2>&1
echo "sink20 done $(date +%T)"
nice -n 19 python3 check_a24000_logit6.py 23000 24000 > logit6_a24000.log 2>&1
echo "logit6 done $(date +%T)"
nice -n 19 python3 check_a24000_logitsplit.py 23000 24000 > logitsplit_a24000.log 2>&1
echo "logitsplit done $(date +%T)"
nice -n 19 python3 check_a24000_l23.py 23 19 23000 24000 > l23p19_a24000.log 2>&1
nice -n 19 python3 check_a24000_l23.py 3 17 23000 24000 > l03p17_a24000.log 2>&1
nice -n 19 python3 check_a24000_l23.py 23 17 23000 24000 > l23p17_a24000.log 2>&1
nice -n 19 python3 check_a24000_qkpair.py 23000 23500 24000 > qkpair_a24000.log 2>&1
echo "qkpair done $(date +%T)"
nice -n 19 python3 check_a24000_track.py > track_a24000.log 2>&1
echo "track done $(date +%T)"
echo "done $(date +%T)"
