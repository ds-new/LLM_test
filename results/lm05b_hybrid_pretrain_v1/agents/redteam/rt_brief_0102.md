# Red-team brief, 2027-01-02: Gated DeltaNet-2 option and the 01-02 tiny ablations (before any GPU time)

The user approved three tiny ablations at 09:43: Gated DeltaNet-2 (gdn2), KDA (kda) and a parameter-matched wide GDN
(gdn_wide). I added a fourth run, base (the unchanged tiny model, seed 1234, same day and code), in GPU 0's otherwise
idle slot: it is the same-seed control and gives same-day throughput for the time adjustment. It does not lengthen the
wall time (GPU 0: gdn2 then base; GPU 1: gdn_wide then kda). The instance is off now; nothing has run.

Files (container), all under /home/claude/gdn2_0102/:
- repo/ : the code with the option; abl_0102/gdn2_0102.diff is its diff against the package copy, which equals the
  instance repo by the 01-01 pinned hashes (config.py 7723c7877cd9e18e, model.py 039967d280420bd3, flops.py
  34fe0b6808953bdb; gdn.py d135de36e2a4db15, unchanged since before 01-01).
- abl_0102/: specs_0102.txt, abl_0102.sh (from abl_0101.sh v3), check_abl_0102.py, analyze_abl_0102.py,
  verify_off_0102.py.
- The fla reference I followed: fla/ops/gdn2/naive.py and the chunk_gdn2 docstring at fla main 787bc349 (read
  through Lacuna's index): S_t = (I - k_t (b_t * k_t)^T) Diag(exp g_t) S_{t-1} + k_t (w_t * v_t)^T, b [B,T,H,K],
  w [B,T,H,V], g [B,T,H,K], H equal for q, k, v. Paper: Hatamizadeh et al. 2026, arXiv 2605.22791, eq. 10 and 12;
  gates b = sigmoid(W_b x), w = sigmoid(W_w x), full-rank projections.

Results so far (container, CPU, torch 2.8.0):
- pytest tests/: 133 passed, 13 skipped (126 + 7 new; the new GPU test is among the skipped).
- verify_off_0102.py: the default and the kda tiny models are bit-identical to the old code's (state dict sha,
  names, parameter count, logits on fixed ids with separators).
- check_abl_0102.py, run here with REPO pointed at repo/: 0 problems; gdn2 79,913,264 parameters (FLOPs x1.0888 of
  the base), gdn_wide 79,956,320 (x1.0893; +0.054% parameters over gdn2), kda 73,646,384 (x1.0139).
- analyze_abl_0102.py on made-up metrics: runs, refuses to overwrite, --partial marks unfinished rows.

Please check, read-only, and write your report to /home/claude/gdn2_0102/abl_0102/rt_check_0102.md
(blocking / important / minor, each with file:line):
1. The diff: the recurrence in gdn_recurrent_reference against eq. 10 and fla's naive; the kernel call
   (argument order and names for chunk_gdn2, varlen flattening, use_qk_l2norm_in_kernel via _fla_extra); erase gate
   scaled by 2 under gdn_neg_eigval and the write gate not; the gates' optimizer group (AdamW gdn_gate, as beta) and
   init (normal 0.02 -> sigmoid about 0.5, as beta); that the default path is unchanged (the call form kept for
   test_v31's patch); param_breakdown's new term; the config rules (needs channel decay, H == HV).
2. The tests (tests/test_model.py, tests/test_gpu.py): do they test what they claim; is the GPU tolerance sensible.
3. The registration in specs_0102.txt and analyze_abl_0102.py's docstring: the comparisons a-d and s1-s5, the G1
   threshold, the time-adjusted difference (stable-phase slope from the seeds' steps 3000-6000), and this adoption
   rule, which I will write into decisions.md before launch: for a future main line only, GDN-2 is a candidate if (a)
   is classed lower and its time-adjusted difference is below zero; KDA if (c) is classed lower and its time-adjusted
   difference is below zero; with one seed per variant a candidate needs a second seed before any adoption.
4. The fourth run (base): is it within what the user approved, or does it need their OK? My reading: it uses only GPU
   time that the three approved runs leave idle, so the instance hours do not change.
5. abl_0102.sh against abl_0101.sh v3: only the listed changes; the gdn2 import check; the dry-run path.
6. The runbook I will follow once the instance is on: back up the six old files under
   /root/autodl-tmp/lm05b_agents/abl_0102/superseded_code/, check their old hashes, upload the new ones by the halves
   rule, check the new hashes, run the full pytest with the venv python (GPU tests included), run check_abl_0102.py,
   ABL_DRY=1 on both GPUs, append the registration to decisions.md on both sides, then start the GPU 0 worker and the
   GPU 1 worker about 60 s later. Anything missing?

Work only on container files. Record your read times. Aim for about 15 minutes.
