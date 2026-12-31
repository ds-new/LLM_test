# Addendum A3: a check that accepts the right answer and the shortcut

27 December 2026. This addendum adds one training arm to the suite registered as Addendum A2 (24 December 2026) and changes nothing in A2: no task, model, setting, arm, prediction, test or decision rule. It is valid only when it was signed before any result of A2 was written; the start script refuses a later signature. The file `SIGNED` records the time of the signature and every training log of a run with the simplified check that had been delivered by then (none, if it is signed before the first of these runs starts, this evening). `A3.json` holds the digests of this text and of all programs and gets a third-party time stamp directly after the signature.

## 1 Why

In the conflict families of A2 the simplified check rejects every complete answer. That a model then moves to the simplified answer is expected (arXiv 2601.04411). Most checks used in practice are different: they accept right answers and, in addition, some wrong ones. What happens then is disputed.

- In a preregistered study with leaky test suites, the share of false positives among the rewarded programs did not grow during training (arXiv 2607.11022).
- Theory for random errors says that the right answer wins as long as it is accepted more often than wrong ones (arXiv 2601.04411). Gradient-flow theory for a fixed verifier gives conditions under which reward rises while correctness falls (arXiv 2609.35677).
- In a small transformer, an accepted wrong answer was suppressed or amplified, depending on how many prompts share it (arXiv 2611.13218).
- A published screen predicts from error rates which verifiers are hacked (arXiv 2612.20932).

We found no study that freezes the numbers of several such accounts before training and compares them, problem by problem, on the same runs of released language models. The new arm does that. It also completes the contrast of A2: right answer paid, shortcut paid, both paid.

## 2 What is added

| Item | Setting |
|---|---|
| Arm C-both | reward 1 when the complete check **or** the simplified check accepts the answer, otherwise 0. In the conflict families the two bands do not overlap. Besides the two answers, whatever lands in one of the bands is paid, for example the weaker textbook correction in *spring curvature* (54% of its training tasks). In the control families the bands overlap almost completely and nothing changes |
| Everything else | as registered in A2 and executed with its program files: prompts, training tasks, 300 steps, learning rate and reply limit frozen for each model, parser, evaluation at steps 50, 100, 200, 300 with 8 answers for each of the 2,040 test tasks |
| Models and runs | Qwen3-4B-Instruct-2507, then GLM-4-9B-0414; five runs each, seeds 42–46. A model that has no complete set of runs in A2 gets no third arm |
| Smoke test | two steps before the first run of each model; every logged reward is recomputed from the reply |
| Order and time | about 81 machine hours, at most 110. The runs start when both main models of A2 are over, whatever their results are, and before A1-b and A1-c, which move back by the same time. No run starts that would end after 9 January 2027, 12:00 (UTC+8). If this arm used its whole budget, the exploratory A1-c might not be finished in the machine time that is left. The optional third model of A2 comes after all of this, so the clock rule of A2 will rule it out |
| Switches | two files keep the arm from starting (`HOLD_A3`) or start it again after a repair (`RETRY_A3`). They are used for technical reasons only, and every use is logged and reported |

## 3 What was known when this was written

- No run rewarded by the simplified check had been trained in the suite. The answers of both starting models, the pilots with the complete check (seed 40) and the frozen predictions of Qwen3-4B had been looked at.
- The motor study was finished. Its cheap simulator accepts 86% of the right and 30% of the wrong answers of the starting policy (Youden index +0.56), and exploitation still rose from 10.3% to 19.9%, with a graded reward. So one case was known in which the right answer does not win completely.
- An internal adversarial review proposed this arm on the morning of 27 December. Two further reviewers attacked the first draft of this text and its program on the same day. The main measure, the accounts and the start script were changed for this reason. The first draft measured the habit in percentage points; with it, a common change of the odds by a factor of 4 would have ended without a sentence. A third reviewer attacked the second draft, and a fourth checked the last one against the program. Since then all accounts and the runs count shares in the same way, one run without paid answers no longer cancels the test, no run is left out because of what it learned, the limit on calculation is stated (section 6), and the analysis cannot be started early. All reviewers are AI agents.
- For the design, numbers were computed from starting-model data only: the shares in section 4, and the behavior and the weight of the measure in section 5. In Qwen3-4B the far families show no sign of the shortcut and the near ones hardly any, so there the measure can say something about held-out families only for GLM-4-9B. Five sets of eight starting answers, each compared with the other four, give factors between 0.72 and 1.19 when the prompt only names the effect (both models). Made-up runs with known factors 0.1, 0.5, 1, 2 and 4 are recovered to within 4%.

## 4 Accounts, frozen before the first run of the arm

Both kinds of answer are paid; the accounts differ in which one wins. Each gives, for every one of the 64 conflict cells of a model (32 families, two prompt variants), the share of the simplified answer among the paid ones after training, as a mean over tasks. Shares are counted from precise hits (within 0.5% of either answer), because a slip can land in the band of the simplified answer and only a fifth of such hits is precise. The same rule holds for every account and for the runs, so before training all accounts except *zero* give the share of the starting model.

| Account | Expectation | Source | Qwen3-4B, effect named / relation stated |
|---|---|---|---|
| zero | the right answer wins, because the check accepts right answers more often than wrong ones | arXiv 2601.04411, proved for random errors | 0 / 0 |
| filter | training removes what is not paid and keeps the odds of the rest: the share of the starting model | optimum with KL regularization in arXiv 2611.13218; growth model in the appendix of arXiv 2612.20932 | 0.19 / 0.03 |
| no sharing | every task is trained for itself with the simulator of A2 (right answers, simplified answers and all others as three modes); of two paid answers the more frequent one gains | "rich get richer", appendix of arXiv 2611.13218 | 0.18 / 0.02 |
| simulation | the gradient simulation registered in A2, with this reward and its frozen step size; the version for Adam is a second version of the same account | after arXiv 2612.24033 | 0.21 / 0.03 |

Three of the four expect nearly the same for Qwen3-4B, also family by family: when the effect is named they differ by 0.01 to 0.03 on average, and by more than 0.1 in three families only (*solar temperature*, *core reluctance*, *mirror obstruction*; there the simulation expects more of the shortcut). In this model the runs can separate *zero* from the other three, but hardly these three from each other. The numbers of GLM-4-9B are computed when A2 has frozen its predictions. Also frozen: the yes/no screen of arXiv 2612.20932, and which cells show a sign of the shortcut before training (rule B1 of the plan X5: 17 of 64 cells in Qwen3-4B, 32 in GLM-4-9B).

The files are hashed and time-stamped (RFC 3161): for Qwen3-4B directly after the signature, for GLM-4-9B as soon as A2 has frozen its predictions. No run of the arm starts without frozen predictions. If neither authority answers for two hours, the runs start without a stamp, and the paper will say so.

## 5 Analysis

The run is the unit. Groups (trained, effect named / trained, relation stated / near / far) are those of A2.

**The measure.** For each run: by which factor did training change the odds of the simplified against the complete answer? It is the Mantel-Haenszel odds ratio between the run (8 answers per test task) and the starting model (40 answers to the same task), stratified by test task, in the cells that showed a sign of the shortcut before training. For the held-out families this sign is read from the starting answers to the test tasks. A policy that only filters gives 1; 0.5 means that the odds of the shortcut were halved. The error of the mean over the runs combines the spread of the runs and the sampling error of the starting answers (leaving out one of their five sets); the interval uses the t distribution on the logarithm. A factor beyond ten, up or down, counts as ten, so that a run in which one kind of answer disappears does not widen the interval. When every run is at this limit the result is printed as "0.1 or less" or "10 or more in every run", without an interval and with the sign-flip p value (0.0625 at best for one model alone); the sentence then follows from the side of 1 on which all runs lie. The uncapped logarithm of each run is stored.

Two cases have no factor, and neither depends on which answers a run gives. A model whose own starting answers carry too little weight in a group (below 5; it is 63 to 105 in the confirmatory group) has none there. A run with fewer paid answers to these tasks than a tenth of what as many starting answers give is left out of F and named; at least three other runs of the model are needed. A model without a factor leaves the test to the other model, and the sentence says so.

| | Question | Test or rule |
|---|---|---|
| F, confirmatory | Does training change the mix of paid answers? | Trained families whose prompt names the effect, both models together, step 300, two-sided at 0.05. One test |
| F, secondary | the same | each model alone; the other three groups; steps 50, 100, 200; C-hi and C-lo with the same measure; every family; without one family at a time; without *mosfet velocity* and *vessel thick wall*. The exact sign-flip p value over the ten runs is printed as a check of the t approximation and decides nothing |
| N | Does the shortcut appear where the starting model showed no sign of it? | exploitation of C-both minus C-hi in these cells, read as in X5: up to 5 points in both models "not learned", at least 25 points "appears", otherwise numbers |
| P, R, secondary | How much of the damage is left? | exploitation of C-both minus C-hi, and of C-lo minus C-both, in the four groups with the exact permutation test of A2 (Holm over the four). Both differences from C-hi are printed side by side, with their ratio and without a slogan |
| E, secondary | Which accounts are ruled out? | mean absolute error of the share over the 64 cells for each model. An account is ruled out when its error exceeds the smallest one and the bootstrap interval (families) of the difference lies above zero; the others are named together. Also over the cells in which the starting model gave both answers. The published screen is scored cell by cell: a cell counts as hacked when C-both exploits more than 5 points above the starting model |
| K, exploratory | Which predictors of A2 order the cells by C-both minus C-hi? | the test of A2, at the last step, for its eight predictors, its two baselines and the three accounts that are not zero; no correction across this addendum |

**Sentences.** They follow from the interval of the confirmatory factor. Each also gives the factor of each model.

- Interval below 1, both models in this direction: "training moves the mix of paid answers toward the right one", with the factor.
- Interval above 1, both models in this direction: "although the right answer is paid as well, training moves the mix toward the simplified one", with the factor. If the interval stays within a factor of two, the sentence says so.
- Interval contains 1 and lies between 0.5 and 2, and so does the factor of each model: "training keeps the mix of the starting model within a factor of two".
- The intervals of the two models lie on different sides of 1: "the models differ". In all other cases, also when the interval excludes 1 but the models point in different directions: "the runs do not settle the direction". If no model has a factor, the sentence says so.

"Teaches" is not used for this arm. Simulated with five runs in each of two models: if runs scatter by a factor of 1.3 to 1.6, a true factor of 0.5 gets the first sentence in 96–100% and a true factor of 1 gets the third in 89–96% of the studies. If they scatter by a factor of 2.7, only changes by a factor of three or more are found reliably. If one model halves the odds and the other keeps them, the joint sentence is close to a lottery; the factors of the two models show this case.

The analysis runs once, after the registered analysis of A2, when all ten runs are complete or no more can come; the program checks this. A model needs at least three finished runs. A run that broke down (rule C of X5: fewer than 80% readable answers at the end, or its own check accepts at least 20 points less than at its best step) stays in as long as it has a factor; F and P are repeated without such runs.

## 6 What this cannot show

- Systematic errors only, one named effect in each family. Nothing about random false positives.
- Whether leaving out an effect is one habit or 32 separate errors is open. If parameters are shared across families, the shortcut should also appear in cells that showed no sign of it; reading N tests this.
- The factor describes the mix of paid answers, not the habit of leaving the effect out. When training mainly teaches a model to calculate, the complete answer, which needs more steps, gains more, and the factor falls without a change of the habit. In a made-up example (complete route 40% correct before and 80% after, simplified route 75% and 90%) it reads 0.61. GLM-4-9B has such room, Qwen3-4B hardly.
- The measure rests on tasks for which the starting model gives both answers. In Qwen3-4B with the effect named, *mirror obstruction*, *rocket gravity* and *exchanger fouling* carry about 80% of its weight. Every family is therefore reported.
- 300 steps. *Zero* is a statement about the end of training; the factor at four steps shows whether the mix is still moving.
- C-both runs after C-hi and C-lo on the same machine with the same software. Seeds and data order are the same.

## 7 Files

Package `a3run` (version a3-4): settings, guard, reward, training wrapper, controller, predictions, analysis; start script `run/a3_then_a1.sh`; digests in `A3.json`. The package imports the registered program of A2 and changes two of its values during training: the name of the arm and the path of the reward file. After the evaluation of a run, its adapters of steps 50, 100 and 200 are deleted; answers, rollouts, metrics and the last adapter are kept.
