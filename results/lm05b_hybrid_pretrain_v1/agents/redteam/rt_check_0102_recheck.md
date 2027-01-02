# Red team recheck 2027-01-02: fixes for rt_check_0102 (read-only, container files)

Start 10:31:20 +08, end 10:37:04 +08.

## Reads and runs

**Files read**, 10:31–10:37. I did not touch the instance.
- abl_0102/: runbook_0102.md 1b3168e281eb1e1e, smoke_0102.py 0bf26072543f57ef, dec_0102_register_draft.md 112615650528181f, abl_0102.sh a43e7823ca35c059, analyze_abl_0102.py 2710d77b122594ea, check_abl_0102.py 2dc8e93cfeef16a1, gdn2_0102.diff 8dd06e7d7d91fe48.
- repo/: gdn.py c798c2410aae427c, test_gpu.py 6e9532eb61da5117, test_model.py cb0204e978d54e3c. config.py, model.py and flops.py are unchanged since rt_check_0102.
- Each fix was diffed against my 10:11 copy of the repo (/tmp/rt0102/repo).

**Lacuna searches**, about 10:34–10:36. Two paper searches for the registration's literature prior, and the summary of arXiv 2611.34051.

**Runs**
- analyze_abl_0102.py on synthetic run directories (/tmp/rt0102/synth, built from the 12-31 curves), four cases:
  - seeds only, with --partial: rc 0, "Adoption rule: not evaluated";
  - seeds only, without --partial: refused, "unfinished [the four t0102 runs]";
  - all four runs done, no drift: rule evaluated against the reference;
  - all done, with the same-day base shifted +0.008: s5 "higher", so the rule is read against t0102_base.
- The runbook's step-2 command, run exactly as written.
- Claude Science cells, container:
  - run_kkz6hz9t4vwa32pt24dq66wxdp: the lower bound from bf16 rounding for the new gradient checks;
  - run_766shy57kvdrsrh972mm7t1nmt: the exact FLOPs gap and the 4500–6000 slope.

## Counts

**0 blocking, 1 important, 7 minor.**

All 14 findings from rt_check_0102 landed as described (table below). The new important item concerns the registration's literature prior and a published stability result for GDN-2. It changes only text that is still a draft, so it fits before step 11.

## Important

**N1. dec_0102_register_draft.md:5, (4): one prior could not be found, and a directly relevant one is missing.**
- I could not find "Cerruti et al. 2026" (an independent 350M / 15B-token comparison) in two Lacuna searches, by name or by content. Before it goes into decisions.md it needs an identifier (arXiv id) or should be dropped.
- Those searches turned up **KDA+ (arXiv 2611.34051, 2026-11-25)**. It reports, per Lacuna's summary:
  - GDN-2's erase is asymmetric: it reads along b⊙k but modifies along k. The resulting matrix is non-normal, so it can shear and amplify the state, although its eigenvalues are ≤ 1.
  - At 1.6B scale, in both recurrent models and 3:1 hybrids trained on 64K-token sequences, GDN-2 had NaN crashes.
  - Even in runs that finished, state entries passed 1e36 and the state's effective rank collapsed, while the loss stayed finite.
  - KDA had lower WikiText perplexity than KDA+ in both settings, and KDA+ lower than GDN-2 in the recurrent one.
- This does not stop the tiny runs. Their rows are 4096 tokens and the state resets at every document, so the horizon is far shorter than 64K.
- It does bear on the **rule** and on **how the gdn2 run is read**:
  - Add KDA+ to the prior in (4).
  - Add to the GDN-2 condition: a main-line candidate also needs a stability check at the main line's longest training context. That check must look at the recurrent state's norm, not only the loss, since the paper shows the loss can hide it.
  - Register that, if the gdn2 run spikes or stops on a non-finite loss, that is a recorded result (consistent with the paper), not a reason to rerun with a fix.

## Minor

- **r1. runbook_0102.md:8–10: the step-2 command fails as written.**
  - Pasted as printed, the quoted Python spans three lines, and lines 2–3 start with spaces. Python stops at compile time with `IndentationError: unexpected indent` before importing fla (I ran it exactly as written).
  - An operator could misread that as "does not import" and set off the fallback.
  - Fix: put it on one line, or use `python - <<'EOF' … EOF`.
- **r2. runbook_0102.md:16: the bracket in step 3 is wrong for --partial.**
  - With --partial and complete seeds, analyze does not refuse. It writes both files, marks every comparison unfinished and prints "Adoption rule: not evaluated", with rc 0.
  - That is the better check, because it also computes both slopes. A seed without an evaluation at 3000, 4500 or 6000 then refuses.
  - Without --partial, it refuses on the t0102 runs before it reaches the slopes.
  - Reword: "[--partial to /tmp: rc 0, every comparison unfinished, both slopes computed]".
- **r3.** specs_0102.txt:7–8 and the draft's (2) say that gdn_wide's FLOPs are within 0.04% of gdn2's. check_abl_0102's figures per token are 546,532,416 and 546,274,080, a gap of 0.047%. Write "within 0.05%". (The parameter gap, 0.054%, is stated correctly.)
- **r4. m5: make the disclosure unconditional.**
  - runbook_0102.md:30–31 tells the user about base only if the smoke test shows that it adds time. The draft's (5) says "the user told of the fourth run with the option to drop it".
  - Keep the draft's version: tell the user in the message that asks them to start the instance, whatever the smoke test shows. Then step 9 only adds the time figure.
- **r5.** gdn.py:214, gdn2's single-segment branch (keyword b= and w=), is not exercised anywhere: the GPU test and smoke_0102.py both use separators. It is right by reading. A row-free-of-separators case in the GPU test would cover it cheaply.
- **r6. runbook_0102.md:35–36, step 12.** At the scheduled checks, watch gdn2's train loss, grad norm and non-finite counts (N1). Say in the start message that a stop for instability would be a result.
- **r7.** The draft's (4) reads "the trained 28612 model". Presumably this is the trained model at step 28612; say so.

## The 14 fixes, checked

| Finding | Where | Verdict |
|---|---|---|
| I1 fla check | runbook:7–14; abl_0102.sh:46–48 | The content is right, including the signature names and the no-upgrade fallback with its four consequences. The start line logs fla's version and the hash of gdn2/chunk.py, or "fla.ops.gdn2 not importable". For the command's form, see r1. |
| I1 no skips | runbook:25–26 | Right. With -q -rs, "neither failed nor in the skip list" means PASSED. An importorskip shows in that list. |
| I2 gradients | test_gpu.py:60–112 | The KDA test now checks q, k, v, g (float32) and beta; the GDN-2 test q, k, v, g, b and w. The reference leaves get .grad before `_close` compares them. bf16 rounding of the inputs alone moves the new gradients by 0.0024–0.0040 relative (g 0.0034–0.0040). That leaves about 12× headroom under 5e-2, so a correct kernel should not raise a false alarm. |
| I2 smoke | smoke_0102.py | It matches training: tiny.yaml:6 micro batch 16, TF32, compile_blocks as train.py:267, bf16 autocast. LM.forward builds cu_seqlens from the separators (model.py:193, 200), so the varlen kernels run. It checks every parameter's gradient, its timing excludes the checks, and it writes nothing. |
| I3 rule | analyze:26–32, 54–56, 144–165; draft (4) | Code and draft agree: the s5 precondition with the switch to s3/s4, b − 0.839 d, and c − 0.155 d with s3 not higher. The coefficients are derived from the parameter counts. The rule is evaluated with both slopes. The synthetic runs confirm all four paths. |
| m1 | test_gpu.py:53 and `_close` | A relative output check below 2e-2 in all three tests (input rounding alone gives 0.0032–0.0033). |
| m2 | gdn.py:209–219 | GDN-2 passes b= and w= by keyword; GDN and KDA keep beta positional and are unchanged. See r5. |
| m3 | analyze:9–11 | Only the mean is classed; per-domain and last-3 differences are unclassed, with the reason. |
| m4 | check_abl_0102.py:81; abl_0102.sh:2–13 | The label now says the run "base" must equal the base config, and the header lists base. |
| m5 | draft (5) | This is in the coordinator's message, which I cannot see; see r4. |
| m6 | abl_0102.sh:46–48 | Both are logged. |
| m7 | analyze:53, 201, 220 | The 4500–6000 slope is 0.0699 against 0.0775, so flatter, as the docstring says. A 10% slower run pays 0.0067 against 0.0074. |
| m8 | gdn.py:15–16 | The reduction to KDA is now stated only without neg_eigval. |
| m9 | test_model.py:133–137 | The three match= strings match config.py:154, 156 and 158. |
| m10 | runbook:15–16, 37–38 | The reference records are checked (see r2); the wandb pack waits for the user's yes. |
| m11 | analyze:24–25; draft (4) | The optimizer note is in both. |

## Runbook order

The order is right: fla check, reference records, back up and check hashes, upload and check hashes, pytest without skips, verify_off, smoke test, check and dry runs, registration, workers.

Missing pieces:
- the r1 command fix;
- the r2 bracket;
- the N1 prior and the stability clause in the registration before step 11;
- the r4 message to the user before step 1, since the user starts the instance;
- the r6 watch items at step 12.
