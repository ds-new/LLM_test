# Red team check 15:30: proposal v3 write-up, the 15:30 entry and the 13.6 run lines

Standing red team, prefix `rt1530_`, written 2026-12-31 about 15:45 +08.

How this was done:
- Read-only: 46 GETs through `getn` with cache no-store, 15:28:35–15:38:50 (list at the end).
- No writes on the instance, no terminal, no `sh2` or `put`; `JT`, `getn`, `sh2` and `put` were not touched.
- Hashes and field comparisons ran in the browser REPL. The derived arithmetic ran in one Claude Science cell on the linked computer (run `run_qqv0n0e7k6f38f0337v46hhtv7`), from values printed out of the files below.

Reviewed:
- `decisions.md`: 3a3d8262fb8fedc2, 409,650 B. Its lines 229–231 are the 15:30 entry, byte-identical to `dec_1530_add.md` (77500d92f4ec5d08).
- `REPORT.md` (package copy, aad342595b857f3a): 13.5 lines 320–347, 结论 22 at line 31, and 13.6 lines 376–382.
- `c3pair_1230.json` (84d975c3d5d00675, 23,114 B), `c3pair_1230.md` (4ba6891772b46b23) and `c3sub_1310.json` (4c9b1ad0c2de67a4).
- The 18 score files, the 5 check files, the lane logs, the worker logs, the poller log, the DONE markers and the GPU readings.

## Counts

**0 blocking, 1 important, 6 minor.**

Nothing running or queued needs to stop. Proposal v3 is finished, so no script question is left open.

## Important

**I1. The code split is written up as an attribution, which the descriptive split does not support.**

Where:
- REPORT.md:329, last sentence: "所以这点优势来自讲代码的文字；在真正以代码为主的文档上，训练数据含 GitHub 的 Pythia 更好".
- REPORT.md:31 (结论 22): "而且优势来自讲代码的文字，在以代码为主的 20 篇上 Pythia 更好".
- In part the 15:30 entry (decisions.md:230): "So the code advantage comes from the prose of these code-related pages".

What the files show (c3sub_1310.json):
- The byte-weighted gap splits exactly in two:
  - +0.002413 from the 20 documents with more than half code lines (26,270 B, gap +0.02921402);
  - −0.011328 from the other 181 (291,784 B, gap −0.01234818);
  - the two sum to −0.008915, the c3pair gap.
- So it is right to say the advantage is carried by the 181 pages where code lines are not the majority.

What goes further than that:
- **(a) "来自讲代码的文字" / "comes from the prose" attributes the gap to prose tokens.**
  - The split is by document, and those 181 pages can be up to half code lines.
  - The score files hold one NLL per document (rows j/doc/bytes/nll/tokens), so nothing measured which lines carry the gap.
- **(b) "在真正以代码为主的文档上……Pythia 更好" generalises from 20 documents.**
  - On those 20 the gap is +0.0292 (se 0.0192, z 1.52), with bootstrap −0.0032 to +0.0659, which includes 0.
  - Pythia is lower on 15 of the 20. The exact sign test gives two-sided p 0.041, unadjusted, and this is one of several looks.
  - The registration called this comparison descriptive, with few documents and a wide interval (REPORT.md:315).
- **(c) "训练数据含 GitHub" names a cause that nobody tested.** No set of repository files was scored.

Where the qualifier went missing:
- The 15:30 entry keeps "descriptively and with a wide interval".
- REPORT.md:329 has the bootstrap in its middle, but its closing sentence drops it.
- 结论 22 has no qualifier at all.

Suggested wording:
- **13.5 (REPORT.md:329), closing sentence:** "按文档拆开，这点优势全部由 181 篇代码行不过半的网页贡献（−0.0113；20 篇贡献 +0.0024）。在 20 篇代码行过半的文档上，Pythia 的点估计更低（15/20 篇 Pythia 更低；bootstrap −0.003 ~ +0.066，含 0，只作描述）。这与“Pythia 在以代码为主的文本上更好”一致，但 20 篇不足以下结论，原因也没有检验。"
- **结论 22 (REPORT.md:31):** "……按文档拆开，优势来自代码行不过半的 181 篇网页；在代码行过半的 20 篇上 Pythia 的点估计更低（只作描述，区间含 0）。"
- **The 15:30 entry**, if amended later: "carried by the 181 pages where code lines are not the majority" in place of "comes from the prose".

## Minor

**m1. 结论 22's "做多重比较校正后就不成立" is true of Bonferroni only (REPORT.md:31).**
- Holm's step-down, at the same one-sided 2.5% family level:
  - math is tested first, p about 0 against 0.0125, and passes;
  - code is then tested at 0.025, p 0.0142, and passes.
- So under Holm both advantages stand.
- 13.5 (REPORT.md:329) and the 15:30 entry name Bonferroni precisely; 结论 22 should too: "Bonferroni 校正后不成立".

**m2. "自然代码" (REPORT.md:344, repeating 13.2 at REPORT.md:254).**
- The code validation set is the OpenCoder code-related web pages, which 13.5 itself calls mostly prose and not repository files (REPORT.md:315, and the c3pair notes).
- "自然" is meant as "not synthetic", but a reader can take it to mean code files. Suggest "非合成的代码网页".
- The numbers are fine. On this set the anneal raised code BPB by 0.0313 (+3.2%), the same direction as the +5.66% on the in-training validation (REPORT.md:247).

**m3. "（12-29 已查到）" has the wrong date (REPORT.md:346).**
- The first record of the open-sci-ref import failure under transformers 5.27.1 is the 12-28 16:45 red-team entry (decisions.md:161: LossKwargs at L43, then L94 and L757).
- No 12-29 entry mentions it.
- Should read 12-28.

**m4. REPORT.md:320 "配对前用登记表……核对了每个文件的来源" says more than c3pair checked.**
- For every file, c3pair checked the c3score hash, the selection hash, and the document order and bytes (c3pair_1230.py:58-65 and :75-79).
- It checked the model only for the two criterion files (:80-88), and only the criterion reference's path check (:95-100; rt_check_1300 n6).
- The claim holds in substance, by today's GETs:
  - the 12 descriptive files' model fields match the registry's descriptive entries:
    - the avg_last4 folder, with its four source checkpoints;
    - the s1_22889 checkpoint;
    - pythia14000: step14000 folder, model.safetensors 06d9b49cbb0aedf1, main tokenizer;
    - dd300: the dd300m_step45787 export.
  - c3check_pythia14000 (13:20:20) and c3check_dd300 (13:43:09) pass, and each was written before that reference's first score (13:23:01 and 13:45:35).
- Suggest: "核对了每个文件的打分脚本和选集，判据两份还核对了模型".
- Same sentence:
  - the loss check covered 9 documents per reference (`loss_rows` 9), and tokenization all 603;
  - the maximum differences were 2.53e-4 (Pythia final), 8.2e-5 (step14000) and 2.80e-4 (DD300), so "不到 3e-4" is right;
  - add "（各 9 篇）".

**m5. Neither c3pair_1230.json nor 13.5 records the gate files.**
- The JSON records registry_sha16, c3sel_sha16, script_sha16, the 18 score-file hashes and the notes (c3pair_1230.py:140-145).
- It does not record the gate files or the criterion model fields.
- The gate's pass rests on rc 0 plus the order: check_registry runs at :211, before the writes at :213-218. That holds (section 3).
- 13.5 has no "文件：" line like 13.4's (REPORT.md:295), and c3pair_1230.json is not in the package.
- Suggest a 文件 line naming, on the instance:
  - c3pair_1230.json (84d975c3d5d00675);
  - c3eng32_step28612.json (496d99cd8607355e);
  - c3eng32_datadecide-fwedu-300m_step45787.json (5551afa02838dc16);
  - c3check_pythia143000.json (bde23cce5d27d9d5);
  - c3check_pythia14000.json (498f05956250ddf8);
  - c3check_dd300.json (c1237ee53769f817).

**m6. Outside the asked range: the REPORT header is stale.**
- REPORT.md:3 reads "更新时间：2026-12-31 12:45（……中期稿）".
- REPORT.md:5 has the anneal "约 12-31 03:15 结束", but it ended at 03:29 (REPORT.md:28).
- 13.5 now holds 15:22 results, and the file was written at 15:26:49.

## 1. Numbers against the files

Every number below matches the files.

### The 15:30 entry (decisions.md:229–231)

Outputs:
- c3pair_1230.json: 84d975c3d5d00675, 23,114 B.
- c3pair_1230.md: 4ba6891772b46b23 on the instance and in the package.
- c3sub_1310.json: 4c9b1ad0c2de67a4 on the instance and in the package. Its script_sha16 is 493d1f75225d293c, the package copy's hash.

Criterion: code and math both say "advantage", verdict_basis "all 201 documents", and ref_windowed_docs is 0 for both criterion pairs.

| Domain | ours | Pythia | gap | se | upper95 | bootstrap | lower |
|---|---|---|---|---|---|---|---|
| code | 0.999079 | 1.007995 | −0.008915 | 0.004067 | −0.000944 | −0.0167 to −0.0011 | 102/201 |
| math | 0.748262 | 0.965083 | −0.216821 | 0.017843 | −0.181848 | −0.2536 to −0.1844 | 195/201 |

Derived figures, recomputed:
- **Bonferroni:**
  - z(1.25%) is 2.2414.
  - Code: −0.008915303 + 2.2414 × 0.004066925 = **+0.000200**, which rounds to +0.0002.
  - Math: −0.176828, so it is robust.
- **Anneal trade (step28612 − s1_22889):**
  - code +0.031270 (+3.23%);
  - math −0.063833;
  - zh −0.048724;
  - so 0.031, 0.064 and 0.049 are right.
- **avg_last4 − step28612:** code +0.000042, math +0.000406, zh +0.000218. All are within 0.0005.
- **s1_22889:**
  - code 0.967809, with gap −0.040185 to Pythia;
  - math 0.812095;
  - zh 1.042805.
- **Gap ranges of our three models against pythia14000 and dd300:**
  - code −0.0431 to −0.1116;
  - math −0.2292 to −0.4590;
  - zh −0.8597 to −1.0261;
  - all 18 gaps are below 0, so "lower on all three domains" holds.
- **Chinese:**
  - 0.994081, against 1.653572, 1.902537 and 2.020177;
  - 82 windowed for each of the three references.
- **open-sci-ref:** the files map is null, and the GETs return 404.
- **c3sub numbers:**
  - 20 docs (26,270 B): 1.0903 and 1.0611, gap +0.0292, se 0.0192, upper +0.0669, bootstrap −0.0032 to +0.0659, ours lower on 5.
  - 181 docs (291,784 B): 0.9909 and 1.0032, gap −0.0123, upper −0.0045, ours lower on 97.
- **Lane A:** an ImportError (LossKwargs), then `laneA rc=1 15:14:51` (laneA_1257.log:L156-157). Our three models were all scored before it; the last score file is c3_zh_s1_22889 at 15:14:45.

### REPORT.md 13.5, lines 320–347, and 结论 22

Line by line:
- **Line 320:**
  - the 32-document checks are bit-identical (max_abs_diff 0 for both);
  - 603/603 tokenisation and 0 mismatches for each of the three references;
  - the loss differences are below 3e-4;
  - EOS is 0, 0 and 50279;
  - scoring started about 12:56 (c3check_pythia143000 at 12:56:50, c3eng32_step28612 at 12:58:28 after 129 s) and ended at 15:14:45 and 15:14:51.
- **Line 322:** neither criterion domain has a windowed document.
- **Lines 326–327 (table):** all 16 cells match, and so do the two verdicts.
- **Line 329:**
  - upper −0.0009, Bonferroni +0.0002, 102/201;
  - 20 docs: 1.0903, 1.0611, +0.029, bootstrap −0.003 to +0.066;
  - 181 docs: −0.012;
  - the wording is I1.
- **Line 330:** −0.217 and 22.5% (written "约 22%"), 195/201, and it stands after Bonferroni.
- **Lines 336–342 (descriptive table):** all 18 values match the refs_bpb and bpb fields.
- **Lines 344, 345 and 347:** the numbers are right; the wording is m2.
- **Line 346:** the date is m3.
- **结论 22:** −0.217, 195/201 and −0.0009 are right; the wording is I1 and m1.

## 2. Is the verdict wording fair?

**The code verdict is fair as worded.** The 15:30 entry says "advantage by the registered rule, but marginal", and the 13.5 table says "优势（很勉强）".
- The registered rule is "95% upper bound with B fixed below 0", with no multiplicity adjustment registered: c3reg_1230.json rule, and c3pair notes[0].
- Code gives −0.000944, so the verdict is "advantage".
- "Marginal" is supported on every count:
  - the upper bound is 0.0009 from 0;
  - the bootstrap upper bound is −0.0011;
  - ours is lower on 102/201 (sign test p 0.89);
  - Bonferroni gives +0.0002.
- The ratio-se bound agrees: −0.001211 (c3sub "all").

**Bonferroni is a caveat, not a change of verdict.** That framing is right in the 15:30 entry and in 13.5. 结论 22 widens it to every correction (m1).

**The prose claim:** see I1. The decomposition supports "carried by the 181 pages"; it does not support "comes from the prose", nor "Pythia is better on code-heavy documents because of GitHub".

## 3. Registry and gate checks

**What c3pair_1230.json carries:**
- registry_sha16 57aa99fff7631183, equal to the package c3reg_1230.json;
- c3sel_sha16 c57632a0419dced7, equal to the registry's c3sel_sha16;
- script_sha16 9b124aae8f3586f0, equal to the registry's c3pair_sha16 and to the package copy;
- `files`, with 18 hashes, each equal to the sha256/16 of the file read today; the 6 open-sci-ref entries are null.

It does not carry the gate files or the model fields (m5). They were checked directly:

| File | sha16 | Result |
|---|---|---|
| c3eng32_step28612.json | 496d99cd8607355e | english_check pass, bit_identical, max_abs_diff 0 against did201_0830_step28612.json (f756865894bf15e0); ckpt and model_pt_sha16 6b0747da39c6691c as registered; script 5d93a7ddf0009026 |
| c3eng32_datadecide-fwedu-300m_step45787.json | 5551afa02838dc16 | pass, bit_identical against dd201_0140 (dd21911984199026); script as registered |
| c3check_pythia143000.json | bde23cce5d27d9d5 | pass on tokenizer, loss and eos; 603 texts with 0 mismatches; 9 loss rows, max 2.53e-4; EOS 0; dir as registered; c3sel as registered; script as registered |

**The criterion files' model fields** (code and math, for step28612 and pythia143000):
- Ours: ckpt `/root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00028612`, meta_step 28612, averaged_from null, model_pt_sha16 6b0747da39c6691c.
- Pythia:
  - dir `.../pythia-410m/step143000`;
  - model.safetensors 1c88b0bf18293fae;
  - tokenizer `.../pythia-410m/main/tokenizer.json`, c24618a1b3e6a381.
- These are exactly the fields that c3pair_1230.py:83-88 compares with the registry.
- All four files carry script 5d93a7ddf0009026 and c3sel c57632a0419dced7.

**No windows in the verdict:**
- The pythia143000 files for code and math have windowed_docs 0, and no row has more than one window.
- c3pair reports ref_windowed_docs 0, so it takes the all-documents branch (c3pair_1230.py:176-178).
- verdict_basis is "all 201 documents" in both domains.

**The gate really ran:**
- check_registry (c3pair_1230.py:69-100) is called at :211, after every comparison and before the two files are written (:213-218).
- Each failed check raises SystemExit(2).
- The log ends with "wrote …", which is printed just before `return 0` (:220-221), and both outputs exist with the hashes above.
- So every check passed.

**Descriptive files** (not enforced by c3pair; checked here):
- The 12 model fields match the registry's descriptive entries (m4).
- c3check_pythia14000: 498f05956250ddf8, 603/603, max 8.2e-5, EOS 0, safetensors 06d9b49cbb0aedf1.
- c3check_dd300: c1237ee53769f817, 603/603, max 2.80e-4, EOS 50279. The log line is laneB_1257.log:L97.
- Each was written before that reference's scores.

## 4. The 13.6 run lines

REPORT.md:378–379 against the worker logs. Both logs record wrapper abl_1231.sh b7c2fa1c51039112 at L1, which is the hash of the reviewed copy.

| GPU | Line | Event |
|---|---|---|
| 0 | worker_gpu0.log:L2546-2549 | `[train] finished`, `[run] exit status 0` |
| 0 | worker_gpu0.log:L2551 | `15:18:56 end t1231_a6_xsa rc=0` |
| 0 | worker_gpu0.log:L2552 | `15:18:56 start t1231_a8_zloss` with `z_loss=1e-5`, free 9,306,320,896 B |
| 1 | worker_gpu1.log:L2546-2549 | `[train] finished`, `[run] exit status 0` |
| 1 | worker_gpu1.log:L2551 | `15:19:09 end t1231_a7_relu2_pm rc=0`; that run had `mlp_type=relu2 d_ff=2304` (L1702) |
| 1 | worker_gpu1.log:L2552 | `15:19:09 start t1231_a8_zloss_1e-4` with `z_loss=1e-4`, free 10,006,171,648 B |

The supporting claims also hold:
- **DONE markers:** runs/t1231_a6_xsa/DONE reads 2026-12-31T15:18:56, and runs/t1231_a7_relu2_pm/DONE reads 2026-12-31T15:19:09. The round-4 runs have none yet (404).
- **"开跑前 GPU 上没有别的进程":**
  - The wrapper refuses a start unless its reading has exactly two lines and memory.used ≤ 2048 MiB (abl_1231.sh:46-52).
  - The round-4 readings, compute_apps_t1231_a8_zloss_151856.csv and compute_apps_t1231_a8_zloss_1e-4_151909.csv, are header-only with memory.used_mib=0.
  - So are the round-3 readings, `_a6_xsa_135251.csv` and `_a7_relu2_pm_135455.csv`.
- **"XSA 的门控参数也抄下了第 1000–7000 步":**
  - watch_switch_1231.log lines 17–23 wrote switch_t1231_a6_xsa_step00001000 through step00007000 at 14:04:27–15:11:47, each with blocks.3 and blocks.7 `mixer.xsa_gate`.
  - Line 24 reads "every watched run has DONE; stop" at 15:18:57.
  - There is no 7630, as the registration expected (REPORT.md:374).
- **"16:45 左右":**
  - At 15:37 both round-4 runs were at step 1610/7630, at about 196–206k tok/s.
  - Round 3 took 86 and 84 minutes, so about 16:45 is consistent.

## Not verifiable by GET

- **Start times.** c3pair started 15:22:55 and c3sub 15:23:13, according to the entry. Their logs carry no times, and `getn` returns content only. This is consistent with the package copies, written at 15:24:23 and 15:25:19.
- **"Disk 9.4 GB free".** I have no df reading at 15:30. The wrapper's own readings were 9.31 GB at 15:18:56 and 10.01 GB at 15:19:09, the latter after a7's checkpoints were removed (abl_1231.sh:67).

## Observation outside the brief (not counted)

- Each run packs its own offline wandb logs when it ends: `[pack] /root/autodl-tmp/wandb_offline_20261231_151855.tar.gz` and `…_151907.tar.gz` (worker logs L2550).
- Round 4 runs until about 16:45.
- So an ablation wandb package made before then holds round 4 only in part.

## Reads

All reads went through `getn` with cache no-store. Times are +08, taken when each GET was issued; paths are relative to `/root/autodl-tmp/`. 41 returned 200 and 5 returned 404.

| Time | Format | Status | Characters | Path |
|---|---|---|---:|---|
| 15:28:35 | base64 | 200 | 31226 | lm05b_agents/c3_1230/c3pair_1230.json |
| 15:28:35 | base64 | 200 | 6821 | lm05b_agents/c3_1230/c3pair_1230.md |
| 15:28:35 | base64 | 200 | 2724 | lm05b_agents/c3_1230/c3sub_1310.json |
| 15:28:35 | base64 | 200 | 28255 | lm05b_agents/c3_1230/c3_code_step28612.json |
| 15:28:36 | base64 | 200 | 28450 | lm05b_agents/c3_1230/c3_math_step28612.json |
| 15:28:36 | base64 | 200 | 33009 | lm05b_agents/c3_1230/c3_code_pythia143000.json |
| 15:28:36 | base64 | 200 | 33192 | lm05b_agents/c3_1230/c3_math_pythia143000.json |
| 15:28:36 | base64 | 200 | 553387 | lm05b_agents/decisions.md |
| 15:28:36 | text | 200 | 5165 | lm05b_agents/c3_1230/c3pair_1230.log |
| 15:28:36 | text | 200 | 538 | lm05b_agents/c3_1230/c3sub_1310.log |
| 15:28:37 | text | 200 | 8094 | lm05b_agents/c3_1230/laneA_1257.log |
| 15:28:37 | text | 200 | 7380 | lm05b_agents/c3_1230/laneB_1257.log |
| 15:28:37 | text | 200 | 2965 | lm05b_agents/c3_1230/laneC_1310.log |
| 15:34:41 | base64 | 200 | 5524 | lm05b_agents/c3_1230/c3eng32_step28612.json |
| 15:34:42 | base64 | 200 | 6845 | lm05b_agents/c3_1230/c3eng32_datadecide-fwedu-300m_step45787.json |
| 15:34:42 | base64 | 200 | 2935 | lm05b_agents/c3_1230/c3check_pythia143000.json |
| 15:34:42 | base64 | 200 | 2939 | lm05b_agents/c3_1230/c3check_pythia14000.json |
| 15:34:42 | base64 | 200 | 3234 | lm05b_agents/c3_1230/c3check_dd300.json |
| 15:34:43 | base64 | 200 | 28584 | lm05b_agents/c3_1230/c3_code_avg_last4.json |
| 15:34:43 | base64 | 200 | 28272 | lm05b_agents/c3_1230/c3_code_s1_22889.json |
| 15:34:43 | base64 | 200 | 33074 | lm05b_agents/c3_1230/c3_code_pythia14000.json |
| 15:34:44 | base64 | 200 | 33362 | lm05b_agents/c3_1230/c3_code_dd300.json |
| 15:34:44 | base64 | 200 | 28794 | lm05b_agents/c3_1230/c3_math_avg_last4.json |
| 15:34:44 | base64 | 200 | 28418 | lm05b_agents/c3_1230/c3_math_s1_22889.json |
| 15:34:44 | base64 | 200 | 33151 | lm05b_agents/c3_1230/c3_math_pythia14000.json |
| 15:34:45 | base64 | 200 | 33451 | lm05b_agents/c3_1230/c3_math_dd300.json |
| 15:34:45 | base64 | 200 | 28385 | lm05b_agents/c3_1230/c3_zh_step28612.json |
| 15:34:45 | base64 | 200 | 28693 | lm05b_agents/c3_1230/c3_zh_avg_last4.json |
| 15:34:45 | base64 | 200 | 28332 | lm05b_agents/c3_1230/c3_zh_s1_22889.json |
| 15:34:45 | base64 | 200 | 33390 | lm05b_agents/c3_1230/c3_zh_pythia143000.json |
| 15:34:45 | base64 | 200 | 33317 | lm05b_agents/c3_1230/c3_zh_pythia14000.json |
| 15:34:46 | base64 | 200 | 33629 | lm05b_agents/c3_1230/c3_zh_dd300.json |
| 15:34:46 | base64 | 404 | 12 | lm05b_agents/c3_1230/c3_code_osr_dclm8000.json |
| 15:34:46 | base64 | 404 | 12 | lm05b_agents/c3_1230/c3check_osr_nemo8000.json |
| 15:34:46 | base64 | 404 | 12 | lm05b_agents/c3_1230/c3check_osr_dclm8000.json |
| 15:37:09 | text | 200 | 200185 | lm05b_agents/abl_1231/records/worker_gpu0.log |
| 15:37:09 | text | 200 | 200216 | lm05b_agents/abl_1231/records/worker_gpu1.log |
| 15:37:10 | text | 200 | 3872 | lm05b_agents/abl_1231/records/watch_switch_1231.log |
| 15:38:38 | text | 200 | 20 | runs/t1231_a6_xsa/DONE |
| 15:38:38 | text | 200 | 20 | runs/t1231_a7_relu2_pm/DONE |
| 15:38:38 | text | 404 | 12 | runs/t1231_a8_zloss/DONE |
| 15:38:38 | text | 404 | 12 | runs/t1231_a8_zloss_1e-4/DONE |
| 15:38:50 | text | 200 | 55 | lm05b_agents/abl_1231/records/compute_apps_t1231_a8_zloss_151856.csv |
| 15:38:50 | text | 200 | 55 | lm05b_agents/abl_1231/records/compute_apps_t1231_a8_zloss_1e-4_151909.csv |
| 15:38:50 | text | 200 | 55 | lm05b_agents/abl_1231/records/compute_apps_t1231_a6_xsa_135251.csv |
| 15:38:50 | text | 200 | 55 | lm05b_agents/abl_1231/records/compute_apps_t1231_a7_relu2_pm_135455.csv |
