# Red team check 2027-01-02: Gated DeltaNet-2 option and the 01-02 tiny ablations (rt0102, before any GPU time)

Start 10:03:30 +08, end 10:21:55 +08.

## Reads and runs

- **Instance:** not touched (it is off).
- **Container files read, 10:03–10:21:** everything under /home/claude/gdn2_0102/. For comparison I also read:
  - the package copy of the code, /home/claude/upload_pkg_v3/lm05b_hybrid_pretrain;
  - abl_0101.sh v3, 6762926e8c2b9dfc, as /home/claude/loop0101/abl_0101/abl_0101.sh;
  - the 12-31 and 01-01 records in the package: specs_1231.txt, abl_1231_curves_compact.json, abl_1231_support.json, abl_0101_results.json, decisions.md.
- **The fla reference** was read from Lacuna's index of fla-org/flash-linear-attention at 787bc349, about 10:08–10:12: fla/ops/gdn2/naive.py, chunk_gdn2's signature and body in fla/ops/gdn2/chunk.py, and fla/__init__.py.
- **Runs, all on a copy in /tmp/rt0102/repo:**
  - pytest tests/, 10:11:00–10:18:34: 133 passed, 13 skipped. The new GPU test, tests/test_gpu.py:76, is among the skipped ("needs CUDA").
  - check_abl_0102.py, on a copy with REPO and RUNS pointed at /tmp/rt0102: 0 problems. Parameters: gdn2 79,913,264; gdn_wide 79,956,320 (+0.054%); kda 73,646,384; base 72,485,216. FLOPs 1.0888 / 1.0893 / 1.0139 / 1.0 of the base.
  - verify_off_0102.py, package copy against the new repo: default and kda both "identical" (state sha, names, parameter count, logits).
  - Claude Science cells, container:
    - run_vzatmy46zjr0kxmvye2dkmdc68: stable-phase slope;
    - run_skpze2sfq54fwedaqwvq3zw3q2: per-GPU throughput;
    - run_3z637a4xebqp72k3n2ah0s5pfs: how sensitive the GPU test's tolerances are;
    - run_4hz2qqk9rrg9z8ce79jkvz1t54: sizes of the time adjustment and parameter calibration.

## Counts

**0 blocking, 3 important, 11 minor.**

- The recurrence and the kernel call match fla's GDN-2 exactly.
- The default path is unchanged: bit-identical, and the 126 old tests pass.
- Nothing has to stop.
- The three important items change the runbook, one GPU test and the adoption rule. All three should be settled before launch.

## Important

**I1. Nothing in the plan checks, before launch, that the instance's fla has `fla.ops.gdn2`, or that its `chunk_gdn2` has the signature the call assumes.**
- The training venv has flash-linear-attention **0.6.2** (decisions.md 12-25 13:20; README.md:44). The code I checked against is fla *main* at 787bc349, and its fla/__init__.py also reads `__version__ = "0.6.2"`. So main may be ahead of the 0.6.2 wheel installed on 12-25, and whether that wheel has gdn2, with this signature, is unknown.
- None of the planned checks would catch it in time:
  - tests/test_gpu.py:78 uses `pytest.importorskip("fla.ops.gdn2")`, so a missing module is a skip, and the runbook's "full pytest" passes.
  - `ABL_DRY=1` leaves the loop (abl_0102.sh:56) before the gdn2 check (abl_0102.sh:61–66).
  - The wrapper's refusal comes only when GPU 0's worker reaches gdn2. It then exits with 2, so base, the next GPU 0 line, does not run either. By then the registration is already in decisions.md.
- **Fix: add these to the runbook before uploading anything.**
  - Print the version and the signature with the venv's python: `python -c "import fla, inspect; from fla.ops.gdn2 import chunk_gdn2; print(fla.__version__, inspect.signature(chunk_gdn2))"`.
    - It must print (q, k, v, g, b, w, scale, initial_state, output_final_state, use_qk_l2norm_in_kernel, …, cu_seqlens, …), as at main.
    - Record the output, and the sha256 of fla/ops/gdn2/chunk.py, in decisions.md.
  - Make the pass criterion for pytest "test_gpu.py's kernel tests PASSED, none skipped". Use `-rs` and read the skip list.
  - **Register the branch for gdn2 being absent.** Do not `pip install -U` the shared venv as a quick fix, because that changes the GDN and KDA kernels that the 12-31 reference was trained with. If fla is upgraded:
    - all four runs start after the upgrade;
    - the GPU tests are rerun;
    - every comparison against the 12-31 seeds is marked cross-version, and t0102_base becomes the primary reference;
    - the user hears about it before launch.

**I2. The GPU test for the new kernel does not check the decay's gradient, and it runs at a small shape only.**
- tests/test_gpu.py:93 checks the gradients of q, k, v, b and w. It does not check `g`, and g is not even created with requires_grad.
  - `g` is the path through which A_log, dt_bias, in_proj_f_down and in_proj_f_up learn. If the kernel's dg were wrong, the gdn2 run would be unreadable and nothing here would show it.
  - The KDA test (test_gpu.py:47–72) has the same gap, and also leaves out beta. KDA runs today too.
  - Fix: add `g` (float32, requires_grad) to `ins` in both tests, and beta in the KDA test.
- The test's shape is H=4, K=V=64, T=300. Training uses H=8, K=V=128 and 4096-token rows flattened with cu_seqlens, so the new kernels autotune at the training shape for the first time inside the run.
  - This repo already carries a workaround for an autotune config in fla 0.6.2's GDN backward that makes an illegal memory access at 12 heads (gdn.py, the WY_DQKG note). Nothing like that has been checked for fla/ops/gdn2's own kernels.
  - Fix: one forward and backward at the training shape before launch, or a 30-step scratch run of gdn2 and kda that is then deleted.
  - Log its tokens/s. This is also the measurement that item 4 needs (see m5).

**I3. The adoption rule, as worded in the brief, needs three conditions before it goes into decisions.md.**
- **(i) s5 as a precondition.**
  - t0102_base is the first base at seed 1234. The 12-31 base seeds are seed=1 and seed=2 (specs_1231.txt:4–5), and on 01-01 a8_zloss stood in as the same-seed control.
  - So s5 (t0102_base − reference) is the drift check for day, code and fla version.
  - Register: if s5 is not "no clear difference", then (c), (d) and s1 are read against t0102_base instead, through s3, s4 and s2.
- **(ii) Keep GDN-2 apart from KDA.**
  - gdn2 is KDA's channel decay *plus* the channel gates. So (a) lower, together with (b) "no clear difference", means the gain comes from the decay, and KDA is the cheaper candidate.
  - (b) carries +6,266,880 parameters. Calibrate it with (d): those parameters are 0.839 of gdn_wide's +7,471,104.
  - Proposed: GDN-2 is a candidate only if (a) is lower, (a)'s time-adjusted difference is < 0, and (b) − 0.839·(d) < −threshold.
- **(iii) KDA's (c) is not parameter-matched.** KDA has +1,161,168 parameters, which is 0.155 of (d).
  - Proposed: KDA is a candidate if (c) is lower, (c)'s time-adjusted difference is < 0, (c) − 0.155·(d) < −threshold, and s3 is not "higher".
- **Also state in the rule:**
  - The time adjustment uses tiny-shape kernel speed. A main-line decision needs a throughput measurement at the main shape (16 heads, K=V=128; main_hybrid.yaml satisfies H == HV).
  - Neither variant is Qwen3.5-exportable (config.py:135–136), which matters for the HF/ModelScope path.
- How much the time adjustment can weigh: the stable-phase slope of the two seeds, (BPB(3000) − BPB(6000))/ln 2, is 0.0775 BPB per nat of tokens. So:
  - a run 5% slower pays +0.0038 BPB (1.1× the 0.0033 threshold);
  - 10% slower pays +0.0074 (2.2×);
  - 20% slower pays +0.0141 (4.3×).
  If gdn2's kernel is noticeably slower, the time-adjusted difference will decide its candidacy, so the rule must be fixed before the numbers exist.

## Minor

- **m1. The forward tolerance of the GPU test, test_gpu.py:100 (max-abs < 5e-2), is loose for this output scale.**
  - At the test's shapes, the reference output has RMS 0.0177 and maximum 0.160.
  - Inputs rounded to bf16 move it by at most 0.0006 (relative L2 0.003; gradients 0.004–0.005).
  - Two plausible wiring errors pass the forward check and are caught only by the gradient check:
    - erase gate ignored: max |d| 0.0215, relative 0.121;
    - the transposed erase (I − (b⊙k)kᵀ): max |d| 0.0246, relative 0.167.
  - These errors fail it: b and w swapped (0.199), write gate ignored (0.152), no document reset (0.093), zero output (0.160).
  - Suggest a relative check, ‖out − ref‖/‖ref‖ < 2e-2, in all three kernel tests. The gradient check at 5e-2 relative is sensible.
- **m2.** gdn.py:208–214 passes b and w to chunk_gdn2 by position. K == V (128) in both tiny and main, so a signature with the two swapped would not fail on shape; the test would catch it (0.199). Passing `b=` and `w=` by keyword turns a signature change into an immediate error.
- **m3.** analyze_abl_0102.py:10 says every comparison, "mean and per domain", is classed against the same threshold. The code classes only the mean (line 176); delta_domains is reported unclassed (178). Fix the docstring. Classing per domain with the mean's threshold would be wrong anyway, since the per-domain seed gaps differ.
- **m4. Stale wording.**
  - check_abl_0102.py:81 labels the base config "not run: the 12-31 seeds are the reference", but t0102_base now runs.
  - The abl_0102.sh header (lines 2–9) names three runs, not base.
- **m5. Item 4, the fourth run: it goes beyond the literal approval of three runs, but it fits the 01-01 precedent and needs one line to the user, not a new decision.**
  - On 01-01 I noted l0_dense4, in GPU 1's idle slot, as a minor (decisions.md:362).
  - "No extra instance time" holds only if t(gdn2) − t(kda) ≤ t(gdn_wide) − t(base). If run time followed FLOPs, gdn_wide would take about 9% longer than base (a base run trains for about 81 min at 204,664 tokens/s). So base adds instance time only if gdn2 runs more than about 9% of a base run slower than kda. The I2 smoke test measures this.
  - It also protects the approved runs: it is the same-seed control and, under I1's fallback, the only same-version reference.
  - Suggest one line in the message asking the user to start the instance: "plus a same-seed base in GPU 0's idle slot; adds time only if GDN-2's kernel is much slower; say if you want it dropped."
- **m6.** The worker's start line (abl_0102.sh:41–45) logs file hashes but not `fla.__version__` or a hash of fla/ops/gdn2/chunk.py. Add both for provenance.
- **m7.** The 3000–6000 slope probably overstates the end-of-run slope, because loss per log-token flattens with tokens. As a sensitivity check, report the adjustment with the 4500–6000 slope too.
  - The GPU-to-GPU bias is small. Matched 12-31 pairs differ by 0.0% (base s1 on GPU 0 against s2 on GPU 1) and 0.8% (a8_zloss against a8_zloss_1e-4), which is at most 0.0006 BPB in the adjustment.
- **m8.** gdn.py:15 says "b = w = beta gives KDA back". That holds only without gdn_neg_eigval: with it, b is in (0, 2) and w in (0, 1), while KDA with negative eigenvalues writes with strength up to 2. This matches fla's documented ranges (b typically [0, 2], w [0, 1]), so only the wording is affected. No run today uses it.
- **m9.** test_model.py:133–138 use bare `pytest.raises(ValueError)`. Add `match=` so that each case is known to hit its own rule (config.py:155–158).
- **m10. Runbook additions.**
  - Before launch, check that runs/t1231_a0_base_s1 and s2 still have metrics.jsonl and DONE, with evaluations at 3000 and 6000; analyze_abl_0102.py refuses otherwise. A dry `--partial` run with output to /tmp does it.
  - After the runs, plan the wandb offline pack: tiny.yaml has wandb_mode auto, and run_train.sh:42 packs. It goes to the user's Downloads as a tar.gz, and the download waits for their yes.
- **m11.** gdn2's 6.27M extra parameters train in the AdamW gdn_gate group (model.py:351), gdn_wide's in Muon's MLP groups. So (a) compares the mechanism as implemented, including its optimizer; say so in the registration.

## Checked and correct

**1. The diff.**
- **The recurrence.** gdn_recurrent_reference (gdn.py:176–178) does, in order: decay along K; read at b⊙k; write w⊙v minus that read; rank-1 update along k. That is exactly fla's naive_recurrent_gdn2, and eq. S_t = (I − k_t(b_t⊙k_t)ᵀ) Diag(exp g_t) S_{t−1} + k_t(w_t⊙v_t)ᵀ as in chunk_gdn2's docstring. The document reset is unchanged.
- **The kernel call.** chunk_gdn2(q, k, v, g, b, w, scale, initial_state, output_final_state, use_qk_l2norm_in_kernel, …, cu_seqlens, …) returns (o, final_state).
  - The dispatch (gdn.py:191) goes through `_fla_gdn2_kernel` (121).
  - `_fla_extra` adds use_qk_l2norm_in_kernel; chunk_gdn2 has no head_first.
  - The varlen flattening to [1, B·T, …] with cu_seqlens (212–214) meets the kernel's B = 1 rule.
  - Its assertions (q, k and g the same shape; b like q; w like v) hold because H == HV.
- **The gates.** Only the erase gate is scaled under neg_eigval (gdn.py:326); the write gate is not.
  - Both gates are in AdamW gdn_gate with weight decay, as in_proj_b (model.py:351).
  - Their init is normal(init_std) through init_weights, as beta. reset_gdn_parameters does not touch them.
  - write_mean reaches the logs through collect_diagnostics' generic loop.
- **The default path** keeps its call form (gdn.py:338); test_v31's patch and verify_off agree.
- **param_breakdown's new term** (flops.py:39) gives d·HV·K + d·HV·V and equals the model's count (test, and check_abl_0102).
- **The config rules** (config.py:155–158) and the hf_compatible problem line are right.

**2. The tests.**
- The five new CPU tests test what they claim:
  - reduction to KDA;
  - a float64 matrix-form reference with a document reset, which is written independently and uses the same convention as fla's naive;
  - the parameter estimator;
  - the config rules;
  - forward and backward in two variants.
- For the GPU test, see I2 and m1.

**3. The registration.**
- In specs_0102.txt the parameter figures are right (check_abl_0102 output): +7,428,048 is 19.1% of the non-embedding parameters, and gdn_wide is +0.054% over gdn2.
- In analyze_abl_0102.py:
  - the pairs a–d and s1–s5 are wired as described (lines 43–53);
  - G1 is max(3·gap, 0.003) on the mean;
  - the time-adjustment sign is right: a slower x pays slope·ln(ty/tx);
  - the 12-31 throughput is used only when t0102_base is unfinished, and is then marked rough.
- The rule itself: see I3.

**4. The fourth run.** See m5.

**5. abl_0102.sh against v3.** The diff contains exactly the listed changes:
- specs file;
- t0102_ prefix;
- gdn.py hash in the start line;
- the gdn2 import refusal (61–66), which matches the gdn2 line;
- the loop-gate copy removed.
The dry-run path touches nothing beyond records/. The `--model_set` values are split into separate words on purpose; train.py takes `nargs="*"` with extend.

**6. The runbook.** Add:
- I1's version and signature check, and the "no skip" criterion;
- I2's training-shape smoke test, which also gives the throughput for m5;
- the g gradient in the GPU tests;
- m10's seed-record check and the wandb pack plan.
The rest of the order is right: back up, hashes, upload, hashes, pytest, check_abl_0102, ABL_DRY on both GPUs, registration on both sides, GPU 0, then GPU 1 about 60 s later. I would also rerun verify_off_0102.py on the instance, against a tree built from the superseded_code/ backups. It is cheap.
