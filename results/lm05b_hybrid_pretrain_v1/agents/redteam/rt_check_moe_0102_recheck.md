# Red team recheck 2027-01-02: fixes for rt_check_moe_0102 (ba8f0ddeb06e0a3e)

Start 12:55:09 +08. The session's server restarted at about 12:57; I resumed at 13:06:12. End 13:20:18 +08.

## Reads and runs

**Container files only; I did not touch the instance.**
- Read 12:55–12:57 and 13:06–13:20, all with the hashes the coordinator gave:
  - repo: layers.py 8261ba6336feea30, tests/test_model.py 4be1c8e8e237e147, tests/test_gpu.py f0d1ac0ad1955504. config.py, model.py and flops.py are unchanged.
  - abl/: moe_0102.diff 162549cbeb0d8af8, check_moe_0102.py 238e0d72ba86958a, analyze_moe_0102.py 2ae7e3237050a4df, runbook_moe_0102.md 420fe5e3ae6cd6fd, dec_0102_moe_register_draft.md af56dddd1ae8d749.
- The repo changes were diffed against my copy of the MoE repo from the first review (/tmp/rtmoe/moe).

**Runs on fresh copies in /tmp/rtmoe2. Nothing under /home/claude was changed.**
- **The patch.** The diff applies to a copy of /home/claude/gdn2_0102/repo with `patch -p0` (dry run, then for real, with no .orig or .rej files). The patched tree equals /home/claude/moe_0102/repo file for file.
- **check_moe_0102.py**, with its filled-in PINNED and REPO and RUNS pointed at /tmp, ran at 12:57: 0 problems. Its hashes match the repo's.
- **verify_off_moe_0102.py**, GDN-2 tree against the new MoE tree: RESULT identical for default, kda and gdn2, in state, logits, training loss sums and gradients.
- **pytest on the new MoE copy**, 13:06–13:19: 149 passed, 15 skipped, 164 collected; every skip needs CUDA.
  - The run was slow because a duplicate of my own test run, started before the restart, was still running. I stopped it (PID 19436).
- **analyze_moe_0102.py on synthetic runs** (/tmp/rtmoe/ana: seeds from the 12-31 curves, config.json FLOPs, routing diagnostics):
  - A, with moe 35% slower: "candidate per FLOP at this scale, not per second with this implementation" (m1 time-adjusted +0.0214); "the equal-compute estimate favours moe" (−0.0208 and −0.0180; adjustments −0.0288 and −0.0260).
  - B, with moe as fast as base: "better per FLOP and per second"; total reading "inconclusive" (−0.0018 and +0.0010).
  - C, with collapsed routing: "no candidate".
  - With --partial: "Rule: not evaluated".
- **Claude Science cell run_d7v45nswhnkgknz6eq0b63eg6z:** the exact 4500–6000 slope, and the memory of the fp32 router input.

## Counts

**0 blocking, 0 important, 3 minor.**

All 12 adopted items landed and work as intended. The three minor items are wording or notes only; none needs a change before launch.

## Minor

- **r1.** The draft's (3) gives the 4500–6000 slope as "0.0698". From the seeds it is 0.069851, which rounds to 0.0699 (the 3000–6000 slope is 0.077502). analyze computes it from the data, so only the text is affected.
- **r2.** The total-budget reading is given even when the routing is unhealthy. In synthetic case C it still says "favours moe" with collapsed routing.
  - The active reading already refuses there. Add "(routing unhealthy)" to the total reading in that case, or register that it is read only with healthy routing.
- **r3. A note, not a change.** The fp32 router keeps an fp32 copy of the router input for the backward: 8 layers × 65,536 tokens × 512 × 4 B = 1.00 GiB per micro-batch forward. That is fine on an 80 GB A800, and smoke_moe_0102.py's peak_mem_gib will show it.

## Correction to my first report

**m1.** The instance's repo collects 145 tests, because its tests/test_fetch.py has the two tests fewer that I noted on 01-01. So the runbook's "145 on the instance + 17 = 162 (container 147 + 17 = 164)" is right, and my "145 is wrong" held only for the container copy.

The brief's "equals the instance's repo" holds for the six patched files (hash-checked in runbook steps 2–3), not for test_fetch.py. That does not affect the patch.

## The 12 fixes, checked

| Item | Where | Verdict |
|---|---|---|
| I1a, time reading | analyze:28–32 and 204–214; draft (4) | Right. Three readings: "no candidate", "better per FLOP and per second", and "per FLOP at this scale, not per second". The last also needs a grouped-GEMM throughput at the main shape. A missing throughput counts as "not per second", which is conservative. Confirmed on synthetic cases A–C. |
| I1b, total reading | analyze:33–37 and 215–228; draft (4) | Right. Both slopes must agree; otherwise the reading is "inconclusive". The wording is "the equal-compute estimate favours …". Both adjustments are printed against the threshold. The draft gives −0.0288 / −0.0260 (8.7× and 7.9×) and the additive-law caveat. |
| m1 | runbook step 5 | Counts right (see the correction above). `-rA`, the skip list equal to the morning's ("none"), and the named tests PASSED. |
| m2 | runbook step 3 | `command -v patch`, with the upload of the six files as the fallback. |
| m3 | runbook step 1 | df and du of the kept gdn2 and kda checkpoints; free ≥ 4 × 1.4 × the gdn2 checkpoint's size + 2 GB; system disk ≥ 1 GB. |
| m4 | runbook step 7 | The ETA from smoke tokens/s, scaled by base's training-to-smoke ratio, plus about 5 min of evaluations; the user is told before launch if the end is clearly past 2 hours. The range 0.10–0.14. |
| m5 | layers.py:461–462 | The router runs in fp32 under `autocast(enabled=False)`, which changes MoE numerics only (verify_off identical). The reference test computes the router logits the same way. |
| m6 | test_model.py (new bf16 test); test_gpu.py:187–204 | The CPU bf16-autocast test covers the weight cast against the reference (relative < 2e-2, passes). The GPU test now compares one training forward and backward, eager against compiled (gradients within 5e-2 relative), before the optimizer step. |
| m7 | layers.py docstring; draft (1) | "No atomic scatter in the forward; the backward of the two index_selects is an index_add". |
| m8, m9, m10 | draft (4) | Init RMS 0.71× and 1.73×, Muon per expert, the dense-seed threshold, 13 tokens per parameter, and the different neighbours for throughput are all registered as caveats. |
| m11 | layers.py docstring; draft (1) | Activation checkpointing, DDP buffers and per-rank f_i, and the class-level holder are documented as not handled. |
| PINNED and diff | check_moe_0102.py:41–42; moe_0102.diff | Filled in, matching the repo; the diff reproduces the six files. The draft's (1) hashes and CPU count (149 passed, 15 skipped, 164 collected) match my runs. |

**Runbook order:** complete as far as I can see. The remaining placeholders (the instance's GPU tests, check, smoke, ETA and this recheck) are filled at their steps.
