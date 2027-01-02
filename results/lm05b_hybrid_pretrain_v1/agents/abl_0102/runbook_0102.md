# Runbook, 01-02 tiny linear-attention ablations (after rt_check_0102; follow in order once the instance is on)

Pass conditions are in brackets. Any failure: stop, record it, tell the user; nothing below it runs.

1. Reconnect the JupyterLab tab; in terminal 3: date, nvidia-smi (save the compute-apps reading under
   abl_0102/gpu_readings/), df for / and the data disk, no training / eval / export process. [both GPUs idle]
2. fla check (I1), with the venv python after `source /root/autodl-tmp/lm05b_env.sh`, as a heredoc (recheck r1:
   the quoted one-liner split over indented lines fails with IndentationError before importing fla):
   python - <<'EOF'
   import fla, inspect, hashlib, os
   import fla.ops.gdn2 as m
   from fla.ops.gdn2 import chunk_gdn2
   print(fla.__version__, inspect.signature(chunk_gdn2))
   print(hashlib.sha256(open(os.path.join(os.path.dirname(m.__file__), "chunk.py"), "rb").read()).hexdigest()[:16])
   EOF
   (the heredoc lines start at column 0 when typed)
   [imports; the signature has q, k, v, g, b, w, scale, initial_state, output_final_state, use_qk_l2norm_in_kernel and
   cu_seqlens]. If it does not import: do NOT pip install -U the shared venv. Tell the user; an upgrade is their call,
   and if they make it: all four runs start after it, the GPU tests are rerun, every comparison against the 12-31
   seeds is marked cross-version and t0102_base becomes the primary reference (registered).
3. Reference records (m10): runs/t1231_a0_base_s1 and s2 have metrics.jsonl and DONE, with evaluations at steps 3000,
   4500, 6000 and 7630. [analyze_abl_0102.py --partial with output to /tmp: rc 0, every comparison unfinished, both
   slopes computed (a seed without those evaluations refuses)]
4. Back up the six old files to lm05b_agents/abl_0102/superseded_code/ and check their old hashes:
   config.py 7723c7877cd9e18e, model/gdn.py d135de36e2a4db15, model/model.py 039967d280420bd3, tools/flops.py
   34fe0b6808953bdb, tests/test_model.py b6c3abef0f92fbd8, tests/test_gpu.py 9ab037c307f611ed. [all equal]
5. Upload the six new files into /root/autodl-tmp/lm05b by the halves rule and check:
   config.py 691b504f5cbfabae, model/gdn.py c798c2410aae427c, model/model.py 1cd21402562b4652, tools/flops.py
   1bfa72a83883068c, tests/test_model.py cb0204e978d54e3c, tests/test_gpu.py 60e7ac79698d076d. [all equal]
6. Upload abl_0102.sh, specs_0102.txt, check_abl_0102.py, analyze_abl_0102.py, verify_off_0102.py, smoke_0102.py and
   gdn2_0102.diff into lm05b_agents/abl_0102/ by the halves rule; hashes as in the container.
7. Full pytest with the venv python, nice 19, 3 threads: pytest -q -rs tests/ > abl_0102/records/pytest_0102.log.
   [no failure; the three kernel tests (gdn, kda, gdn2) PASSED, none in the skip list]
8. verify_off_0102.py against a tree built from superseded_code/ (lm05b/ and configs/ copied to
   /root/autodl-tmp/tmp/lm05b_old_0102 with the six old files put back). [RESULT identical]
9. smoke_0102.py on GPU 0: gdn2 kda base gdn_wide > abl_0102/records/smoke_0102.json (I2). [every JSON line ok]
   Read tokens/s: base adds instance time only if t(gdn2) - t(kda) > t(gdn_wide) - t(base) (m5); the user has been told
   of base in any case (recheck r4), and this gives them the time figure.
10. check_abl_0102.py > records/check_abl_0102.json [0 problems]; ABL_DRY=1 bash abl_0102.sh 0 and 1.
11. Append the registration (dec_0102_register_draft.md, filled in) to decisions.md on both sides by the halves rule.
    [decisions.md hash-identical]
12. Start the GPU 0 worker, then GPU 1 about 60 s later; check both start lines (hashes, fla version) and the first
    training log lines. Schedule checks (send_later) for when gdn2 and gdn_wide should end and for the end of all four.
    At each check, for gdn2 in particular (recheck r6, KDA+): train loss, grad norm and the count of non-finite or
    skipped steps. A gdn2 run that spikes or stops on a non-finite loss is a registered result, not something to fix
    and rerun.
13. After the runs: analyze_abl_0102.py, figure, REPORT section 16, the wandb offline pack (tiny.yaml wandb_mode auto;
    the download to the user's Downloads waits for their yes), the GitHub package and push commands.
