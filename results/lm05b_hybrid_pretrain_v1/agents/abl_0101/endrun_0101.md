# lm05b 01-01: end-of-run steps (draft 18:55; 19:01 after the red team's review rt_check_0101_endrun.md, all adopted)

All commands run in Jupyter terminal 3 on the instance, from /root/autodl-tmp/lm05b_agents/abl_0101 unless a path is
given, with no `set -e` in the interactive shell. Scripts are the hash-checked copies in both places.

State at 18:46: t0101_l2_mid4x2 (GPU 0) and t0101_l3_dense12 (GPU 1) ended rc=0 at 18:39:01 and 18:42:34, with DONE
and ckpt/ removed; the final gate copy for l2 exists (gate_t0101_l2_mid4x2_step00007630.json). t0101_l1_loop4x2
(GPU 0, from 18:39:03, about 212k tok/s) and t0101_l0_dense4 (GPU 1, from 18:42:34, about 320k tok/s) are training;
expected ends about 20:03 and 19:40. The gate watcher (pid 3287, started 16:47:03 by me, runs l2 and l1, deadline
23:30) is still running. Interim analysis records/abl_0101_results_partial_1846.{json,md} (--partial).

## After l0 ends (about 19:40): the generation test on GPU 1

G1. worker_gpu1.log has `end t0101_l0_dense4 rc=0`, runs/t0101_l0_dense4/DONE exists, GPU 1 has no compute process
    (reading saved to lm05b_agents/gpu_readings/).
G2. sha256 of gen_0101.py is 58c2c4226b88b1a0, then in the background:
    nice -n 19 bash ../cloze_0900/env_0900.sh 1 /root/autodl-tmp/envs/lm05b_eval/bin/python -I gen_0101.py
      --export /root/autodl-tmp/exports/lm05b_28612 --ref /root/autodl-tmp/models/pythia-410m/main
      --out records/gen_0101.json --md records/gen_0101.md > records/gen_0101.log 2>&1 &
    and poll it (tail of the log, pgrep 'gen_0101[.]py').

## After l1 ends (about 20:03)

E1. worker_gpu0.log has `end t0101_l1_loop4x2 rc=0`; runs/t0101_l1_loop4x2/DONE exists; watch_switch_0101_final.log
    has the l1 line and gate_t0101_l1_loop4x2_step00007630.json exists; no abl_0101.sh worker is left
    (pgrep -af 'abl_0101[.]sh'); compute-apps reading saved.
E2. If the watcher has not exited by itself: check `ps -o args= -p 3287` names watch_switch_0101.py, then `kill 3287`
    (my own process, by pid). It must be stopped before E8, because it appends to records/watch_switch_0101.log.
E3. Final analysis: python3 -I analyze_abl_0101.py --out records/abl_0101_results.json --md records/abl_0101_results.md
E4. Registered G1 cross-check (summarize_runs.py, expected 8c4c76d076d6eb71 as on 12-31) on a temp folder of symlinks
    to the six runs (the two 12-31 seeds and the four t0101 runs), so the --prefix glob sees only them:
      T=$(mktemp -d -p /root/autodl-tmp g1_0101.XXXXXX) && [ -d "$T" ] && for r in t1231_a0_base_s1 t1231_a0_base_s2 t0101_l2_mid4x2 t0101_l3_dense12 t0101_l1_loop4x2 t0101_l0_dense4; do ln -s /root/autodl-tmp/runs/$r "$T/$r"; done
      (cd /root/autodl-tmp/lm05b && /root/autodl-tmp/envs/lm05b/bin/python -m lm05b.tools.summarize_runs --runs "$T"
         --seeds t1231_a0_base_s1,t1231_a0_base_s2 --k 3 --floor 0.003
         --md ../lm05b_agents/abl_0101/records/g1_0101.md --csv ../lm05b_agents/abl_0101/records/g1_0101.csv)
      [ -d "$T" ] && find "$T" -mindepth 1 -maxdepth 1 -type l -delete && rmdir "$T"
    The reference, gap, threshold and the per-run deltas against the reference must agree with E3 to 4 decimals
    (b, c, s1, s2 directly; a and d as differences of its deltas; its words are better/worse for lower/higher).
E5. The generation test has finished (records/gen_0101.json and .md exist, no gen_0101.py process).
E6. One-off wandb pack (pack_wandb_0101.sh v2 9a541f1698827fd7, on the instance and hash-checked; tested on a fake
    tree: packs, and refuses an existing pack, a missing DONE, a missing wandb folder and two offline runs in one run):
      nice -n 19 ionice -c3 bash pack_wandb_0101.sh > records/pack_wandb_0101.log 2>&1
E7. Download wandb_offline/lm05b-ablations-0101_wandb.tar.gz (a few MB) through the built-in browser to the user's
    ~/Downloads ONLY with their yes (red team I1), asked together with the records archive. The pack stays on the
    data disk either way.
E8. Records pack (pack_records_0101.sh, c26544e5337d3766, unchanged). Its log goes OUTSIDE every folder the packer
    reads (lm05b_agents, logs, runs, eval, wandb_offline): a log inside records/ would be written while tar reads it,
    GNU tar then exits 1 ("file changed as we read it") and set -e stops the script before SHA256SUMS. So:
      nice -n 19 ionice -c3 bash pack_records_0101.sh > /root/autodl-tmp/pack_records_0101.log 2>&1
      mv /root/autodl-tmp/pack_records_0101.log /root/autodl-tmp/records_0101/
    Before it (red team m1), in terminal 3, both must print nothing:
      pgrep -af 'watch_switch|gen_0101|abl_0101|pack_wandb|run_train|lm05b[.]train'
      cd /root/autodl-tmp && find lm05b_agents logs runs eval wandb_offline -type f -newermt '-2 min'
    GPU readings are taken before E8, and no file open in the JupyterLab editor under those folders is saved during E8.
E9. Check records_0101/: SHA256SUMS against a fresh sha256sum, sizes, scan.txt (names only), MANIFEST.txt.
E10. Bring the small records the report and package cite into the container by getf and the console (each file
    checked by sha256 on both sides): abl_0101_results.{json,md}, g1_0101.{md,csv}, gen_0101.md (and gen_0101.json
    if small), verify_off_0101b.json, check_abl_0101.json, the pytest summary lines, watch_switch_0101*.log, the [abl]
    lines of the worker logs, pack_wandb_0101.log, the packer log, SHA256SUMS, MANIFEST.txt, scan.txt.
E11. The records archive goes to the user's ~/Downloads only with their yes (asked at 17:05, not yet answered). Without
    it, it stays on the data disk and the final reply says what exists only there.
E12. Report sections 14 and 15, figure 9, the package v3 (scan, push block rehearsed) are built in the container. The
    instance stays on until they are done, so a missing file can still be fetched; then `shutdown` in terminal 3,
    and every scheduled check or reminder for the instance is cancelled (the user's standing wish; red team m7).
