# Data facts on the machine (2026-11-26; copied from `/root/autodl-tmp/arl/state/data/onmachine/DATA_FACTS.md`, long strings truncated)

## ModelScope repo listings (REST `api/v1/{models|datasets}/<repo>/repo/...`, verified on the machine 11:03–11:06)
| Repo | Files | Bytes | Content |
|---|---|---|---|
| model `Qwen/Qwen3-4B-Instruct-2507` | 14 | 8,060,918,292 | 3 shards: 3,957,900,840 + 3,987,450,520 + 99,630,640 B; tokenizer.json 11,422,654 B |
| `AI-ModelScope/ReTool-SFT` | 4 | 5,098,447 | `train_2000.parquet` (5,093,217 B) |
| `open-r1/DAPO-Math-17k-Processed` | 7 | 12,518,174 | `all/`, `en/`, `cn/` `train-00000-of-00001.parquet` (6,271,739 / 5,232,060 / 1,005,025 B), `create_dataset.py` |
| `AI-ModelScope/aime_2024` | 4 | 41,641 | `aime_2024_problems.parquet` (37,189 B) |
| `HuggingFaceH4/aime_2024` | 4 | 85,333 | `data/train-00000-of-00001.parquet` (81,670 B) — not downloaded |
| **`yuchen/Spider`** | **5** | 28,558,880 | **only** `dev.json` (3,629,512), `train_spider.json` (24,928,884), `README.md`, `Spider.py` (0 B), `.gitattributes` — **no `database/`, no `.sqlite`, no `tables.json`, no `train_others.json`** |
| `xlangai/spider` | 5 | 966,934 | `spider/train-*.parquet`, `spider/validation-*.parquet` — questions only, no DBs |
| `seeklhy/OmniSQL-datasets` | 3 | 22,214,534,925 | single `data.zip` (22,214,530,701 B) — not downloaded |
| `AI-ModelScope/spider`, `spider/spider`, (`AI-ModelScope/Spider`, `modelscope/spider`) | — | — | do not exist (API code 10020101002) |

## Raw downloads (`/root/autodl-tmp/arl/data/raw/`)
### DAPO-Math-17k-Processed — rows 34,796 over all/en/cn (all = 17,398)
fields: `prompt` (bare problem), `solution` (answer), `data_source`, `source_prompt` (list of {content, role}), `ability`, `reward_model` {ground_truth, style}, `extra_info` {index}
```json
{"prompt": "In triangle $ABC$, $\\sin \\angle A = \\frac{4}{5}$ ... find $a + b + c$.", "solution": "34", "data_source": "math_dapo",
 "source_prompt": [{"content": "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\nIn triangle $ABC$, ...", "role": "user"}],
 "ability": "MATH", "reward_model": {"ground_truth": "34", "style": "rule-lighteval/MATH_v2"}, "extra_info": {"index": "9a9b6eb4-a1cb-49d1-8c1e-62eaf2f74079"}}
```
### ReTool-SFT — rows 2,000; fields: `messages` (list of {content, role}: user, assistant)
User turn begins: "Solve the following problem step by step. You now have the ability to selectively write executable Python code ... output (wrapped in `<interpreter>output_str</interpreter>`) ..."
### aime_2024 (AI-ModelScope) — rows 30; fields: `ID` (e.g. "2024-II-4"), `Problem`, `Solution`, `Answer` (int, e.g. 33)

## Prepared files (`/root/autodl-tmp/arl/data/retool/`, by `prep_retool.py`)
| File | Rows | Fields |
|---|---|---|
| `dapo-math-17k/dapo-math-17k.jsonl` | 17,398 (= HF zhuzilin count; 0 duplicates) | `prompt` = [{"role":"user","content": DAPO instruction + problem}], `label` (str) |
| `aime-2024/aime-2024.jsonl` | 30 | same; template derived from DAPO `source_prompt` (identical to the built-in constant); label `"33"` style |
| `ReTool-SFT/ReTool-SFT.parquet` | 2,000 | `messages` = [{"role","content"}, ...] (roles checked: user/assistant/system only) |

DAPO instruction template (derived from data):
- prefix: `Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n`
- suffix: `\n\nRemember to put your answer on its own line after "Answer:".`

Use with the ReTool example: `--prompt-data .../dapo-math-17k.jsonl --input-key prompt --label-key label --apply-chat-template`, `--eval-prompt-data aime .../aime-2024.jsonl`; SFT: `--prompt-data .../ReTool-SFT.parquet --input-key messages`.

## Qwen3-4B-Instruct-2507 — completed 2026-11-26 11:59 (resumed download), verified
`/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507/`: 14 files, 8,060,918,292 B; all sizes match the ModelScope listing; safetensors headers OK.
`sha256sum -c` against the ModelScope REST `Sha256` values: **all OK** (SHA_RC=0, 12:04:41).
| shard | bytes | sha256 |
|---|---|---|
| model-00001-of-00003.safetensors | 3,957,900,840 | 75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6 |
| model-00002-of-00003.safetensors | 3,987,450,520 | 0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1 |
| model-00003-of-00003.safetensors | 99,630,640 | 7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d |

## Spider (from ModelScope `seeklhy/OmniSQL-datasets` data.zip via HTTP Range, D4-2/D5) — 2026-11-26 12:06
Location: `/root/autodl-tmp/arl/data/spider_raw/omnisql/data/spider/` (≈ 967 MB on disk). Pass this as `prep_spider.py --spider-dir`.
Extracted 382 members (zip CRC checked on read): `database/*/*.sqlite` (166), `test_database/*/*.sqlite` (206), and the 10 files below. Not taken: `db_contents_index/`, `train_spider_enhanced_with_cot.json`, csv/sql side files in the DB folders.
Network: 52 Range requests, 203 MB fetched in total (including the 60.5 MB central directory).

| file | bytes (= zip listing) | rows | sha256 |
|---|---|---|---|
| train_spider.json | 24,928,884 | 7000 (140 DBs) | c43d0d72e59e1a9e1a60837da9bf70d5a6277226bdb7f634d544f380646f527a |
| train_others.json | 8,514,621 | 1659 (6 DBs) | 7adb04af470b3c9be653504e03c9a36c1b963a861f308ecf25d436472284e10f |
| dev.json | 3,629,512 | 1034 (20 DBs) | 30d64a3fccde493226df79687aed9e4a1c0129525baf44f29c0573d914d758a4 |
| test.json | 7,801,951 | 2147 (40 DBs) | ce9b3d20429b2f57f49fb3c06c83c0f73880a35cd2bdb43665c4d3ffc491761b |
| tables.json | 810,971 | 166 schemas | 61bb20aa401f03164e2d7f3b16509b7b5f79cc9c943ca7bd159046df1159e2ed |
| test_tables.json | 760,941 | 206 schemas | 7760883d07453737f70aa5ff4c21fb4e14d2a77c06a063a3c023f4905b7faee0 |
| dev_gold.sql | 124,056 | | 0b14e99791ebc59741608e68d1d73a6dbb75556c435faa3f4dce816b90c96661 |
| train_gold.sql | 1,176,039 | | 20b623d4873dad57f5f66cbeaaee5d400def52d77c5a136bba879605660a6613 |
| test_gold.sql | 274,612 | | dd72ce4cb693f12e5551575bb6c87c0a3d1f4bb2eba046ac57e6bf382b71ad88 |
| README.txt | 5,944 | | eca3bc6acebbe9a100b92bbb79a6a212f5bbfd9bcb23cca41392ac9ebad69acb |

Lightweight checks (`check_spider_files.py`, no SQL executed; report `state/data/spider_file_check.json`):
- `database/`: 166 directories, each has `<db>/<db>.sqlite`; header is `SQLite format 3\0` and the size matches the zip listing for **166/166**. `test_database/`: **206/206** likewise.
- Every db_id referenced by train_spider, train_others and dev exists in `database/`; every db_id in test exists in `test_database/`. `database/` has exactly the 146 train + 20 dev DBs.
- DB overlap: train∩dev = 0, train∩test = 0, dev∩test = 0.
- Compared with the copies in ModelScope `yuchen/Spider` (downloaded only for this comparison, to `data/raw/spider_ms_yuchen/`): `dev.json` and `train_spider.json` are **byte-identical** (same sha256; per-item db_id/question/query all equal).

## Spider cleaning result (clone instance 3c7k-d131a3e7, 2026-11-26 13:16, prep_spider.py md5 dc6948a7)
Output: `/root/autodl-tmp/arl/data/spider_clean/`

| split | rows | gold non-empty | gold empty | gold exec failed / timeout | DBs | source |
|---|---|---|---|---|---|---|
| train | 7,927 | 6,421 | 1,506 (19.0%) | 0 / 0 (failures were dropped) | 131 | train_spider 6,283 + train_others 1,644 |
| val | 704 | 604 | 100 (14.2%) | 0 / 0 | 15 | train_spider DBs only |
| dev | 1,034 | 985 | 49 (4.7%) | 0 / 0 | 20 | official dev, kept as-is |
| test | 2,147 | 2,093 | 54 (2.5%) | 0 / 0 | 40 | official test (test_database/), kept as-is |

- **Dropped from train (8,659 loaded → 8,631 kept, 28 dropped, 0.32%)**:
  - `duplicate_question` 24 (same DB, same question, same SQL);
  - `duplicate_question_conflicting_sql` 1 (hr_1: one copy writes `department_name`, the other `T2.department_name`);
  - `gold_exec_error` 3, all genuine errors in the official gold SQL:
    - train_spider-03153 assets_maintenance: `no such table: Ref_Company_Types`;
    - train_spider-04513 / 04514 document_management: `ORDER BY clause should come after INTERSECT`.
  - No timeouts, no results over 100k rows, no broken DBs.
- **Split**: by DB, no DB shared between any two of train / val / dev / test (checked: every intersection is empty).
  - val = 15 train_spider DBs (704 questions ≈ 10% of train_spider), picked in 4 strata by questions per DB with seed 20261126:
    behavior_monitoring, cre_Doc_Control_Systems, customers_card_transactions, debate, election, election_representative, entrepreneur, flight_company, formula_1, medicine_enzyme_interaction, music_2, restaurant_1, sakila_1, ship_1, soccer_1.
  - The 6 train_others DBs (academic, geo, imdb, restaurants, scholar, yelp) stay in train only.
- **Anomalies**:
  1. **All 6 train_others DBs have only empty tables** (every table has 0 rows; checked geo, scholar, academic, yelp directly).
     - So 1,352 of the 1,644 train_others questions have an empty gold result.
     - The remaining 292 "non-empty" ones are aggregates over empty tables (e.g. COUNT = 0), which are just as easy to game.
     - → **Recommend dropping train_others from RL entirely** (`--no-train-others`) **or** using `train_nonempty.jsonl` filtered to `source == train_spider`.
     - The train_spider part alone: 6,283 questions, 154 empty (2.5%).
  2. val: `music_2` has 74/100 empty gold results (and `formula_1` 16/79, `sakila_1` 10/82) → val's empty rate is 14%. Use `val_nonempty.jsonl` (604) for model selection, or pick a different val DB instead of music_2.
  3. Gold failure rate: train 3/8,634 (0.03%), dev 0, test 0 — well below 1%.

## Spider cleaning v2 — CURRENT (D6 + D7; 2026-11-26 13:2x, prep_spider.py md5 5a146d39)
(The v1 section above is superseded; v1 output was renamed to `data/spider_clean_v1_with_train_others/`, nothing deleted.)
Command: `python3 datakit/prep_spider.py --spider-dir /root/autodl-tmp/arl/data/spider_raw/omnisql/data/spider --out-dir /root/autodl-tmp/arl/data/spider_clean --no-train-others` (`--val-max-empty-frac` default 0.3, seed 20261126). Log: `state/data/prep_spider_v2.log`; report: `spider_clean/CLEAN_REPORT.md`.

| split | rows | non-empty (`*_nonempty.jsonl`) | empty gold | gold failed / timeout | DBs |
|---|---|---|---|---|---|
| train | 6,271 | 6,037 | 234 (3.7%) | 0 / 0 (failures dropped) | 125 |
| val | 716 | 696 | 20 (2.8%) | 0 / 0 | 15 |
| dev | 1,034 | 985 | 49 (4.7%) | 0 / 0 | 20 |
| test | 2,147 | 2,093 | 54 (2.5%) | 0 / 0 | 40 |

- **Dropped from train (train_spider 7,000 → 6,987 kept + split into train/val; 13 dropped, 0.19%)**:
  - `duplicate_question` 9;
  - `duplicate_question_conflicting_sql` 1 (hr_1);
  - `gold_exec_error` 3 (assets_maintenance ×1, document_management ×2; errors in the official gold SQL).
- **D7 rule**: excluded from val candidates: `music_2` (empty share 0.74). It is back in the training pool (training uses `train_nonempty.jsonl`).
- **val = 15 DBs**: apartment_rentals, climbing, company_office, device, election_representative, flight_4, flight_company, icfp_1, mountain_photos, music_1, race_track, scientist_1, soccer_1, tracking_grants_for_research, workshop_paper.
  - **Maximum empty share per val DB: 0.167 (scientist_1)**. Others: race_track 0.095, workshop_paper 0.067, device 0.05, icfp_1 0.03, music_1 0.02, the rest 0.
  - The whole val set changed from v1, because removing train_others and music_2 changes the candidate pool and hence the strata.
- DB overlap between every pair of train / val / dev / test = 0.
- **Usage**:
  - RL training: `train_nonempty.jsonl`.
  - Checkpoint selection: `val_nonempty.jsonl`.
  - dev and test: report both `dev.jsonl` / `dev_nonempty.jsonl` and `test.jsonl` / `test_nonempty.jsonl`.

## Control characters in place of LaTeX backslashes ("\x0crac") — checked 2026-11-26 on 3c7k-d131a3e7
**Conclusion: the defect is in the ModelScope source data, not introduced by prep_retool.py.**
- Evidence: the prepared `dapo-math-17k.jsonl` equals the raw `open-r1/DAPO-Math-17k-Processed` `all/` parquet row by row. **17,398 / 17,398 rows have identical prompt text and label.**
- prep_retool only does `json.dumps` / `json.loads` / pyarrow reads; it never decodes escapes a second time.
- Data were **not** changed.

Rows hit per pattern (prompt/messages text; scanner: `datakit/_ctrl.py`):

| dataset | rows | `\x0c`+letter (`\f`: `\frac`→FF+`rac`) | `\x08`+letter (`\b`) | `\x09`+letter (`\t`) | `\x0a`+TeX-like word (`\n`) | `\x0b` (`\v`) | `\x0d` (`\r`) | label |
|---|---|---|---|---|---|---|---|---|
| raw DAPO (all/) | 17,398 | **635** | 1 (`\beta`) | 11 | 102 | 1 | 0 | 0 |
| prepared dapo-math-17k.jsonl | 17,398 | **635** | 1 | 11 | 102 | 1 | 0 | 0 |
| raw aime_2024 (problem+solution) | 30 | 2 | 0 | 1 (`\tfrac`) | 1 | 0 | 0 | 0 |
| prepared aime-2024.jsonl | 30 | 2 | 0 | 1 | 0 | 0 | 0 | 0 |
| raw ReTool-SFT | 2,000 | 4 | 0 | 1 (`\text`) | 329 | 0 | 0 | — |
| prepared ReTool-SFT.parquet | 2,000 | 4 | 0 | 1 | 329 | 0 | 0 | — |

- **Reading the columns**:
  - The `\x0c` column is the clean signal: a form feed never belongs in these texts, so all 635 DAPO hits are damaged rows (e.g. `\x0crac{m}{n}`).
  - The `\x09` and `\x0a` columns over-count: they also match genuine tabs and newlines followed by words such as "in"/"nu" (e.g. ReTool-SFT code blocks). Only some of them are eaten `\t…` / `\n…` (e.g. `$\nabla` → newline + `abla`).
  - The aime raw-vs-prepared difference in the `\x0a` column is only because the raw scan included the Solution field.
- For scale: 4,775 DAPO rows contain a correct literal `\frac`, so the damage is partial — about 3.6% of DAPO rows have the `\x0c` defect.
- **Labels are unaffected.**
- Possible remedy (not applied; decision agent's call): map `\x0c`→`\\f`, `\x08`→`\\b`, `\x0b`→`\\v` when followed by a letter; leave `\t`/`\n` alone because they are ambiguous. Or ignore it: for the ReTool smoke run this is cosmetic.
