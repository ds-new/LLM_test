# lm05b 01-02: end-of-run steps (draft 17:15)

All commands run in Jupyter terminal 2 or 3 on the instance, from /root/autodl-tmp/lm05b_agents/abl_0102 unless a
path is given, with no `set -e` in the interactive shell and no check command that contains the training module's
name (bracket patterns such as 'lm05b[.]train'). Scripts are the hash-checked copies in both places; new scripts are
uploaded by halves, each part and the whole checked by sha256.

State at 17:11: t0102_moe (GPU 0, from 16:12:33) at step 3690, 143k tokens/s, expected end about 18:14;
t0102_dense3 (GPU 1, from 16:13:46) at step 4070, 162k tokens/s, expected end about 18:01; no non-finite or skipped
steps; routing healthy at the passes 1000, 2000, 3000 (training-time share per expert 0.121-0.130 in all 8 layers);
data disk 4.67 GB free with both step-3000 checkpoints. The four linear-attention runs have DONE and their results
are in records/abl_0102_results.{json,md} (copied to the container, sha256 checked).

## After dense3 ends (about 18:01)

D1. worker_moe_gpu1.log has `end t0102_dense3 rc=0`, runs/t0102_dense3/DONE exists, runs/t0102_dense3/ckpt/ is gone
    (the worker removes it), GPU 1 has no compute process; compute-apps and df readings saved to gpu_readings/.
D2. Note the DONE time for E3 (moe's speed after dense3, a sensitivity, red team M5).

## After moe ends (about 18:14)

E1. worker_moe_gpu0.log has `end t0102_moe rc=0`; runs/t0102_moe/DONE exists and ckpt/ is gone; no abl_moe_0102.sh
    worker is left (pgrep -af 'abl_moe_0102[.]sh' prints nothing); no training process (pgrep -af 'lm05b[.]train');
    both GPUs without compute processes; readings saved.
E2. Final analysis (registered, analyze_moe_0102.py 0ce8a90a5e30779d):
      python3 -I analyze_moe_0102.py --out records/moe_0102_results.json --md records/moe_0102_results.md
    and the routing of every diagnostics pass (read-only, printed, then saved as records/moe_routing_0102.txt):
    per pass and layer the training-time share max / min / cv, the balance loss, the router z and the router entropy.
E3. moe's median tokens/s over its training records after dense3's DONE time (sensitivity only, not a change to the
    rule), printed with the number of records it covers.
E4. Independent recomputation with the project's summarize_runs (not registered for 01-02; descriptive), on a temp
    folder of symlinks to the eight runs (the two 12-31 seeds and the six t0102 runs), as on 01-01 E4, after checking
    that lm05b/tools/summarize_runs.py on the instance is 8c4c76d076d6eb71 (as on 12-31 and 01-01, and as in the
    container's repo):
      T=$(mktemp -d -p /root/autodl-tmp g1_0102.XXXXXX) && [ -d "$T" ] && for r in t1231_a0_base_s1 t1231_a0_base_s2 t0102_gdn2 t0102_gdn_wide t0102_kda t0102_base t0102_moe t0102_dense3; do ln -s /root/autodl-tmp/runs/$r "$T/$r"; done
      (cd /root/autodl-tmp/lm05b && /root/autodl-tmp/envs/lm05b/bin/python -m lm05b.tools.summarize_runs --runs "$T"
         --seeds t1231_a0_base_s1,t1231_a0_base_s2 --k 3 --floor 0.003
         --md ../lm05b_agents/abl_0102/records/g1_0102.md --csv ../lm05b_agents/abl_0102/records/g1_0102.csv)
      [ -d "$T" ] && find "$T" -mindepth 1 -maxdepth 1 -type l -delete && rmdir "$T"
    The reference, gap, threshold and each run's delta against the reference must agree with E2 and
    abl_0102_results.json to 4 decimals.
E5. Wandb pack (pack_wandb_0102.sh, tested on a fake tree in the container: packs, and refuses an existing pack, a
    missing DONE, a missing wandb folder and two offline runs in one run):
      nice -n 19 ionice -c3 bash pack_wandb_0102.sh > records/pack_wandb_0102.log 2>&1
    It must list the six offline-run-20270102_* folders.
E6. Records pack (pack_records_0102.sh, tested on the same fake tree: packs, leaves out ckpt/, samples_*, tree_mod/,
    __pycache__, ms_upload_1605.log and any file with a token-like string, refuses an existing folder). Before it, in
    the same terminal, both must print nothing:
      pgrep -af 'abl_moe_0102|abl_0102[.]sh|pack_wandb|run_train|lm05b[.]train'
      cd /root/autodl-tmp && find lm05b_agents logs runs eval wandb_offline -type f -newermt '-2 min'
    Then, with the log outside every folder it reads:
      nice -n 19 ionice -c3 bash pack_records_0102.sh > /root/autodl-tmp/pack_records_0102.log 2>&1
      mv /root/autodl-tmp/pack_records_0102.log /root/autodl-tmp/records_0102/
    No file under those folders is saved from the JupyterLab editor during E6.
E7. Check records_0102/: SHA256SUMS against a fresh sha256sum, sizes, scan.txt (names only), MANIFEST.txt.
E8. Bring into the container by getf and the console, each file checked by sha256 on both sides:
    moe_0102_results.{json,md}, moe_routing_0102.txt, g1_0102.{md,csv}, the pack logs, SHA256SUMS, MANIFEST.txt,
    scan.txt, the [abl] lines of the four worker logs, the last lines of the pytest logs, and the small pre-launch
    records (check_*.json, smoke_*.json, verify_off_*.txt, fla_check_0102.txt, patch*_0102.txt, disk_before_moe,
    abl*_dry_*.txt, compute_apps_*.csv, diag_moe_compile_0102.json, the two superseded test fixes).
E9. The wandb pack goes to the user's ~/Downloads only with their yes; so do the records archive and the 01-01
    archives (still unanswered). Without a yes they stay on the data disk, and the final reply says what exists only
    there.
E10. Figure 11 and report section 16.2 are written in the container from the copied records (the instance stays on
    until they are written, so a missing record can still be fetched); the final decisions.md entry (results, the
    rule's verdict, the packs, the shutdown) is appended on both sides, hash-identical; then `shutdown` in the
    terminal, and every scheduled check or reminder for this instance is cancelled. The package, the plan doc and the
    PDF are finished in the container after the shutdown.
