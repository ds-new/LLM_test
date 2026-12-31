# Red team check 18:50: final review of the report and the upload package

Standing red team, prefix `rt1850_`, 2026-12-31 18:50–19:00 +08.

How this was done:
- Read-only GETs through `getn` with cache no-store, 5 in all (list at the end). No writes on the instance, no terminal, no `sh2` or `put`.
- Arithmetic ran in Claude Science cells in the container.

Files:
- The package lm05b_hybrid_pretrain_upload.tar.gz is e486c8e7351853c1, 762 entries, as stated.
- The extracted REPORT.md (92b0fbc439ce02cc) is byte-identical to /home/claude/upload_pkg's.
- agents/decisions.md is 59c000619cfe7c72.

## Counts

**0 blocking, 1 important, 8 minor.**

Nothing must stop the package. The important item is a wording fix in 13.7, and the minors are wording or one-line fixes.

## Important

**I1. 13.7 relabels the user's framing (c) (REPORT.md 13.7 table, row 4; also 结论 26).**
- The row reads "英文：与同 token 参照持平或近似持平（用户 12-28 选的口径 (c)）".
- The decision log records the user's choice at 12-28 16:01 as "same-compute English parity or near parity on the 8 English cloze tasks … token-aligned against the references near 30B tokens" (decisions.md, the 16:01 entry). The same-token DataDecide-300M was then set as its primary reference at 17:05.
- The report should not restate the user's own choice in other words. Keep the user's wording and give both readings:
  - against the registered same-token reference, parity, not robust;
  - against the compute-matched DataDecide-530M step32500 (descriptive, mid-schedule, no interval), −1.30 points, which is below even the near-parity line of −1.0.
- Suggested text for the row: "英文：同算力英文持平或近似持平（用户 12-28 选的口径 (c) 原话；判据参照定为同 token 的 DataDecide-300M）". Result: "对 DataDecide-300M 按登记的线持平（不稳健）；对算力相当的 DataDecide-530M step32500（只作描述、调度中途）低 1.30 分，按点估计连近似持平的线都不到". Verdict: "同 token 达到；同算力没有达到".
- 结论 26's "英文与同 token 参照持平达到（不稳健）" can stay, if it adds that (c)'s same-compute reading is not met.

## Minor

**m1. The BoolQ contamination wording says more than the scan found (结论 25: "BoolQ 的文章大多出现在我们的维基数据里"; 13.3 contamination bullet).**
- contam_e28612.json (GET 18:51:07, 81c8616c9c9e5e7a) gives the BoolQ hits by source: fineweb_edu 1,460, wiki 1,359, fineweb_edu_score4 721, finemath 404, code 319, and a few others.
- So 41.6% of BoolQ items have any wiki hit; FineWeb-Edu hits are as common.
- A hit is a single 13-gram. 589 items (18%) have half or more of their 13-grams found, and the mean share found is 0.196.
- Suggest: "BoolQ 有 67% 的题至少一个 13-gram 出现在训练数据里，FineWeb-Edu（1,460 题）和维基（1,359 题）都常见（它的文章取自维基）；一半以上 13-gram 能找到的是 589 题（18%）".
- The verdict is unchanged either way: the clean items give d +0.0239, bound −0.6948.

**m2. "很可能" and "约 1 分" in the 1.3-point explanation (结论 26; 13.7 "怎么看英文的差距").**
- The data-mix explanation (about 14B of our 30B tokens are English) is plausible but untested: architecture, optimizer and tokenizer were not controlled.
- Write "可能主要是…（没有用对照检验）".
- 13.7 says "落后约 1 分" where 结论 26 and the table say 1.30. Use "约 1.3 分".

**m3. "下界意义上" (13.3, the 同算力 bullet).**
- The direction is right and conservative.
- Say what it bounds: "一个调度走完、算力相当的模型多半更高，所以 1.30 分更像同算力差距的下限；调度形状没有公开，若是余弦，第 32,500 步已部分衰减，这个下限比较松".

**m4. The arms noise sentence (13.3, "三个 400 步的臂").**
- "同一配比重跑的 A 与 A 臂重跑" is not a pure rerun. By design A_rep is A's mix with the English high-quality slice replaced by a repeated subset, about 78.6M tokens read about 1.6 times (agents/relay_v2/anneal_ab_design_1820.md, arms table). So A against A_rep mixes noise with the repetition probe.
- The conclusion "within noise" still holds on item sampling alone: the paired SE of an 8-task mean difference is about 0.34 points (criterion pair), so 0.45 and 0.51 are about 1.3–1.5 SE.
- Suggest citing that instead.
- Nit: the unrounded A − B is 0.447, which rounds to 0.45. The text's 0.44 comes from the rounded table values.

**m5. The code README's status line is stale.** lm05b_hybrid_pretrain/README.md:5 reads "**更新于 2026-12-26 18:10，阶段 1 训练中**…". Replace it with the final status, as the results README's intro has.

**m6. Old open items in the conclusions are never closed.**
- 结论 8 and 9 end with "等用户批准"; this was resolved in 结论 10.
- 结论 19 says "…完形评测和代码/数学/中文那一半的对照还没做，后两项等用户定口径"; these were done in 20–26. 13.2 at REPORT.md:228 says the same.
- Optional: add "（后已批准，见 10）" and "（12-31 已完成，见 20–26）".

**m7. pack_wandb_offline.sh:3 still says `wandb sync --project lm05b`** for the cumulative, mixed archive. The READMEs now warn against exactly that. Change the comment so that it points to the per-project packs.

**m8. Package completeness.**
- Add this record, rt_check_1850.md, to agents/redteam/.
- Add 1850 to the results README's list of 12-31 records ("rt_check_0830 … 1715").

## Checks that passed

**1. The report.**
- **13.3's descriptive table:** I recomputed every number of all 12 rows from desc_cloze_summary.json (f016fe65321d507c): the 8-task means, the differences to 28612, the 7-task means and openbookqa. All match.
- **Spot checks of the results files**, GET 18:51:05–18:51:06, sha256 and the arc_challenge and BoolQ values (the 16-hex prefixes are those recorded in desc_cloze_summary.json):

  | Run | sha256 prefix |
  |---|---|
  | e22889 | 8fff1a801671d214 |
  | dd530m_step32500 | f91268beb6f0f1fc |
  | pythia410m_step14000 | 539dd1f76b40761f |
  | eB23289 | 6738aba0f06127ad |

  All four match.
- **Other 13.3 numbers:**
  - token counts; anneal +0.65; Pythia +5.7 and +0.8; lambada 51.6 against 37.6;
  - DD530 +1.30 and +3.05;
  - the wrapper DataDecide-300M at fp32, 49.48 against 49.41.
- **Verdict and clean-items logs:** d +0.0342 / −0.6417, and clean +0.0239 / −0.6948, all eight tasks kept.
- **Contamination bullet:** the per-task hit rates, the controls (50/50 and 0/50), and the 20.55B tokens ("约 206 亿") all match contam_e28612.log.
- **My 17:15 items:**
  - v1–v4 are adopted in 13.3 and 结论 21: the same-token statement with 58%, the 0.6–0.7 resolution, one run on each side, "按点估计", the fp32 rerun as descriptive, and the 10:45 and 12:13 dates.
  - a1–a6 are adopted in 13.6 and 结论 23: Peri-LN "不算定论", 0.7%, the 0-based block numbering, the exact seed differences, and z-loss "无害".
- **13.7's other rows and the seven suggestions** are consistent with the report.

**2. The READMEs and the root-README updater.**
- **results README.md (1f99c10b843e17ed):** the intro, the new rows (cloze_0900, abl_1231, c3_1230, modelscope_1605, the CORRECTIONS file) and the three wandb packs with their projects are all correct, and so is the warning about the cumulative archive.
- **lm05b_hybrid_pretrain/README.md:198 and README_en.md:103-110:** the wandb text is right.
- **update_root_readme.py (a09a0a30a9e0d199):**
  - Every number in NEW_ROW and NEW_SECTION matches the report: 527.5M and 460M, 38.1%, 13.0%→41.1%, 0.9519→0.9166, 49.29/49.26, d +0.03, −0.64 to +0.69, −0.48, 58%, 50.59 and +1.30, 0.8120 and 0.8117, 0.999/0.748 against 1.008/0.965, and the ablation deltas.
  - The test counts (CPU 104, GPU 12) match the code README.
  - **Run on a copy of /tmp/rr_test/README.md** (already updated there): the file is unchanged by two more runs (ba2300e211c64f0d), so the script is idempotent.
  - **Run with the section doubled:** it refuses with exit 2 and leaves the file unchanged.
  - **The logic:** the new heading still starts with the section key, the new row still contains the row key, and the optional replacements match whole lines only.

**3. Hygiene.**
- **Scan:** a scan of all 710 text files under /tmp/pkg_final found no instance host names, Jupyter tokens, GPU UUIDs, ModelScope, HF or wandb tokens, key=value secrets, bearer or cookie headers, e-mail addresses, public IPv4 addresses or ssh keys.
- **Environment files:** relay_v2/relay.env holds settings only.
- **Contents:** the package has the programs, records, figures 1–8, reports, red-team records up to 1715 with CORRECTIONS_1715.md, the ModelScope folder, and the 13.5 file line with c3pair_1230.json's hash.

## Reads

All reads went through `getn` with cache no-store. Times are +08, taken when each GET was issued; paths are relative to `/root/autodl-tmp/eval/cloze_0900/`.

| Time | Format | Status | Characters | Path |
|---|---|---|---:|---|
| 18:51:05 | text | 200 | 28412 | e22889/__root__autodl-tmp__exports__lm05b_22889/results_2026-12-31T17-42-00.318637.json |
| 18:51:06 | text | 200 | 28481 | dd530m_step32500/__root__autodl-tmp__exports__dd530m_step32500/results_2026-12-31T17-58-49.945172.json |
| 18:51:06 | text | 200 | 29181 | pythia410m_step14000/__root__autodl-tmp__models__pythia-410m__step14000/results_2026-12-31T17-50-02.271978.json |
| 18:51:06 | text | 200 | 28469 | eB23289/__root__autodl-tmp__exports__lm05b_ab_B_23289/results_2026-12-31T18-20-38.002166.json |
| 18:51:07 | text | 200 | 29499 | records/contam_e28612.json |
