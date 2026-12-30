# Pre-registrations of the motor-control and approximate-check experiments

| Folder | Content | Published |
|---|---|---|
| [prereg_v6_3](prereg_v6_3/) | Main motor study: 16 runs with four rewards. Finished; results in [motor_control_rl_v2](../results/motor_control_rl_v2/README.md) | 2026-12-20, first in [motor_control_rl/prereg_v6_3](../motor_control_rl/prereg_v6_3/) |
| [prereg_v6_4](prereg_v6_4/) | Addendum A1 to the motor study: KL penalty (A1-b), curves over training steps (A1-c), checks with a finer motor model (A1-d, finished). A1-a was cancelled before any run, see A2, section 9 | 2026-12-21 |
| [prereg_A2](prereg_A2/) | Addendum A2: 51 families of problems, each with a complete and a simplified check; two models. Training | 2026-12-24 |
| [prereg_A3](prereg_A3/) | Addendum A3: a third arm for A2 whose check accepts the right answer and the shortcut. Signed on 2026-12-28; its runs follow the two main models of A2 | 2026-12-27 |

The files in these folders are never changed after publication. Notes on them stand here.

## Notes on Addendum A3 (2026-12-27, before its signature and before any run of A2 that is rewarded by a simplified check)

Reviewers of the published text (AI agents) found the following points. Notes 1-3 and 5-7 explain the text and the program. Note 4 adds one analysis with a program of its own. Nothing that was registered is changed.

1. **Status.** A3 was published on 27 December 2026, 12:44 (UTC+8), before its signature. The signature file will be added here with its time. No run starts without it, and the start script refuses a signature that is later than a result of A2. **Added later:** the signature is [prereg_A3/SIGNED](prereg_A3/SIGNED), given on 28 December 2026, 20:49 (UTC+8), with its RFC 3161 time stamp of 12:52:10 GMT on the same day (`SIGNED.tsr`; check: `openssl ts -verify -data SIGNED -in SIGNED.tsr -CAfile <root certificates of the system>`). Three runs of A2 with the simplified check had started by then; none of their logs had been delivered, and no result of A2 had been written.
2. **"The plan X5".** A3 uses three rules of an exploratory plan for A2, which is time-stamped (RFC 3161, 27 December 2026, 01:02 GMT; SHA-256 `af6574f38f006db1167f021ace432af28e97aa30bad3c813d810558382e4ab03`) and will be published with the results, together with its supplement X5-b on runs that break down (27 December 2026, 10:35 GMT; SHA-256 of the list of its files `3234dde608ebef19ddbd12f4c90d9469beac017d735c7d9f8180fa813a701fcc`). Rule B1: a cell shows no sign of the shortcut when its hits within 0.5% of the simplified answer are explained by chance (one fifth of all hits in that band, binomial, p > 0.05) and the estimated share of answers that take the shortcut is below 0.5%. Rule C (runs that broke down) and the readings of B1 (up to 5 points, at least 25 points) are written out in A3.
3. **"Paid answers" in section 5** are answers within 0.5% of one of the two exact answers. The check itself pays the whole band from -1% to +4%. A run whose answers are paid but mostly less precise than 0.5% can therefore be left out of F; it is named. Section 5 says that this rule does not depend on which answers a run gives. It does not depend on whether they are the right or the simplified ones, but it does depend on how precise they are.
4. **How much this precision matters.** In the pilots with the complete check at the learning rate that was chosen (3e-5, one run for each model) the precision of right answers changed during training. In the cells of the confirmatory test this alone would move the factor by 2% (Qwen3-4B) and 9% (GLM-4-9B) at step 300, and by 5% and 15% at step 100, toward the right answer. The factor will therefore also be computed from all accepted answers, by a program of its own (`x8.py`, SHA-256 `424643555c88705f32e3632f3a5327b585655b6add92085a4619f89e877a1700`, published with the results). It is a check of robustness and decides nothing.
5. Half an answer is added to both sums of the odds ratio, so that it stays finite.
6. A3 uses the machine time of the optional third model of A2, which will then not be run. The two main models of A2 are not affected.
7. If a program file of A2 had to be repaired, the arm runs with the repaired file, and the file is listed in the log.
