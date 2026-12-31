# Red team check 16:10: ModelScope upload script, model card and configuration.json

Standing red team, prefix `rt1610_`, written 2026-12-31 about 16:25 +08.

How this was done:
- Read-only: 12 GETs through `getn` with cache no-store, 16:11:18–16:18:10, plus one refused read at about 16:19 (list at the end).
- No writes on the instance, no terminal, no `sh2` or `put`; page globals untouched.
- The library behaviour was checked against the installed source, read by GET: **modelscope 1.37.1** in `/root/miniconda3/lib/python3.12/site-packages`, the interpreter the script's run line uses.
- Mock tests ran in the container in `/tmp/rt1610_ms`, a copy of the coordinator's `/tmp/mstest` whose mock `repo_exists` was made to follow the real library.
- Derived numbers came from one Claude Science cell on the linked computer (run `run_xh88vt4fnjf7152w56ydnd1w65`).

Files reviewed (container `/home/claude/sync/s1600/`):

| File | sha16 |
|---|---|
| ms_upload_1605.py | c9c963cb8afb9181 |
| README.md | 75a4e8700281daff |
| configuration.json | e96bfb9f0a47277b |

## Counts

**1 blocking, 1 important, 7 minor.**

Blocking here means the script must not be run as written. Running it would do no harm: it refuses at step 2 every time.

## Blocking

**B1. The existence check refuses in the normal case, so the script can never upload (ms_upload_1605.py:100).**

- The script calls `api.repo_exists(REPO, repo_type="model", re_raise=True)`.
- In modelscope 1.37.1 (hub/api.py:784-791), a 404 makes `repo_exists` raise `HTTPError(r)` when `re_raise` is true:
  - `handle_http_response(..., False)` returns the code without raising (hub/errors.py:119-120, 136-140);
  - then lines 787-789 raise.
- A repo that does not exist yet returns 404. So the script's `except` (L101-103) prints "refuse: could not look up … (HTTPError …)" and returns 2, every time.
- The coordinator's mock ignores `re_raise`; that is why the normal run passed there.
- **Shown:** with the mock changed to follow the library, the unchanged script exits 2 at step 2, with "refuse: could not look up xiaobudain111/lm05b-hybrid-0.5B-base (HTTPError: 404)".
- **Fix:** call `api.repo_exists(REPO, repo_type="model")` (re_raise False). The library then gives exactly the wanted semantics:
  - 200 returns True, so the script refuses as "exists";
  - 404 returns False, so the script proceeds;
  - any other code raises (api.py:792-796), so the script refuses as "lookup failed".
  - With this change the faithful mock runs to exit 0 for a new repo, and exit 2 for an existing one.

## Important

**I1. A failure after the repo exists ends as exit 1, and there is no resume path (ms_upload_1605.py:110-154, 157-164).**

- Any exception after `create_repo` exits 1 with a traceback, while the docstring (L21-22) reserves 3 for "created but a later step failed".
- The record does say `created: true` and lists the files already uploaded. But exit 1 reads as "unexpected error", not "a private repo now exists, part-filled".
- The likeliest failure is the 2.1 GB `model.safetensors` upload, which goes last. That would leave a private repo with the card, configs, tokenizer and code but no weights.
- A re-run then refuses twice over: the record exists (L65-67), and the repo exists (L104-106). Finishing would need a new, unreviewed script.
- Step 4 can also fail this way:
  - `get_model(REPO)` defaults to `?Revision=master` (api.py:553-596);
  - with `create_default_config=False` the new repo may have no commit yet;
  - if the server then answers "revision not found", step 4 raises and exits 1, leaving an empty private repo.
  - This is not shown either way, because the mock ignores the revision.
- Fix, before the run:
  - **(a)** Wrap steps 4–6 so that any exception is written to the record as `error` and exits 3.
  - **(b)** Read visibility back without a revision (`api.get_model(REPO, revision=None)`), or treat a step-4 exception as "stopped, nothing uploaded", exit 3.
  - **(c)** Add a reviewed `--resume` mode. It requires the record to show `created: true` and visibility 1, reads visibility again (it must be 1), lists the hub's files, uploads only the files missing there or differing in size or sha256, runs the same remote check, and writes a separate record.

## Minor

**m1. `upload_file` creates the repo public if it ever finds it missing (api.py:2445-2450, 2157).**
- Every `upload_file` call runs `create_repo(..., exist_ok=True, create_default_config=False)` with no visibility, and that defaults to `public`.
- It creates only when `repo_exists` returns False. With valid cookies, and the private repo already read back at step 4, that would need the repo to disappear mid-run.
- Without valid cookies, `create_model` raises (api.py:357, 264-270). So I see no realistic path to a public repo.
- Cheap defense in depth:
  - read visibility again just before `model.safetensors`, and stop unless it is 1;
  - make `ok` in the final record require visibility 1 on a fresh read.

**m2. The traceback on exit 1 can print URLs from the library (L163).**
- The library's errors include `rsp.url` for 4xx/5xx (errors.py:130-135, 210-215), and the request body for POSTs (errors.py:218-220).
- The blob PUT goes to the LFS batch API's `href` (api.py:3536). If that address carries signed query parameters, a failed PUT would print them.
- No cookie or token is printed:
  - the session cookie goes into request headers only (api.py:3419);
  - the script itself prints only names, sizes, hashes, the repo URL and the record summary.
- Suggest:
  - print `type(e).__name__` and the message with query strings cut;
  - keep the run's log out of any folder that goes into the GitHub package.

**m3. The card says the English cloze evaluation "还在进行" (README.md:72).**
- REPORT 结论 21 has it queued after the ablations, results about 18:00; round 4 runs until about 16:45.
- Suggest "还没做（排在消融之后）".

**m4. The card's usage example runs a path the verification did not cover (README.md:31, 76, 92-95).**
- verify_0900.json checked teacher-forced scoring only:
  - `use_cache: false`, `max_length` 2048;
  - only the chunk entry point was called (`calls_total` chunk/cpu 252 and chunk/cuda 288; recurrent 0 in all 7 sequences).
- The GPU leg ran with `TRITON_F32_DEFAULT`, `FLA_TRIL_PRECISION` set to ieee and `NVIDIA_TF32_OVERRIDE=0`.
- The card's example calls `generate` with the cache, i.e. the recurrent entry point. The floor wraps that entry point too (modeling_lm05b_floor.py, the `_wrap` of `torch_recurrent_gated_delta_rule`), but its output was never compared.
- Suggest either:
  - one CPU check before the upload: greedy 32 tokens with and without `use_cache`, the two token lists equal, and the stderr summary showing recurrent > 0;
  - or scope the sentence to "整段打分（不用 cache）核对通过".
- Also worth a line in the card:
  - the file prints two `[lm05b_floor]` lines to stderr;
  - a private repo needs a ModelScope login before `snapshot_download`;
  - `tokenizer_config.json` has `model_max_length` 1048576, while the context is 4096;
  - the tokenizer's pad token is `<|pad|>`, while config `pad_token_id` is 0. tokenizer.json could not be read here, so the id of `<|pad|>` is unverified.

**m5. The limitations line goes beyond the evidence (README.md:101).**
- "写代码的能力有限" was not measured: no code-generation evaluation was run.
- "换成了合成代码" also overstates the source: the anneal code source is the OpenCoder annealing corpus, `algorithmic_corpus` plus the synthetic snippet and QA sets. Line 37 says it correctly: "含合成代码".
- The 3–6% is right: +3.23% on the 201 code pages from step 22889 to 28612, and +5.66% on the in-training code validation.
- Suggest "代码能力没有评测过；退火的代码源换成了含合成代码的 OpenCoder 退火语料，非合成代码网页上的 BPB 升了 3–6%".

**m6. The license line could name the one dataset term that bites (README.md:104-106).**
- The Hugging Face card of opencsg/Fineweb-Edu-Chinese-V2.1 (fetched 16:2x) is tagged apache-2.0, but its License Agreement section also:
  - requires adherence to the OpenCSG Community License;
  - asks for permission by email for commercial use;
  - requires that commercial use of derivatives follow both licenses.
- Two other cards were also fetched: opc-fineweb-code-corpus is MIT, and opc-annealing-corpus is odc-by.
- "训练数据集各有许可条款，使用本模型时请同时遵守" is not wrong, but a reader of "Apache-2.0" could miss the commercial-use condition.
- Suggest naming it. Whether it binds the model is the user's call; this is not legal advice.

**m7. The GitHub sentence could not be checked (README.md:112).**
- "代码和完整实验报告在 GitHub 仓库 ds-new/LLM_test（lm05b_hybrid_pretrain）" could not be verified here: the user pushes that repo themselves.
- Confirm the push first, or write "将推送到".

## Script review (question 1), beyond B1, I1, m1 and m2

**Visibility handling** holds in modelscope 1.37.1:
- `create_repo(visibility="private")` maps through `ModelVisibility` (api.py:2207-2212) to PRIVATE = 1 (constants.py:141-144);
- `create_model` posts `'Visibility': 1` (api.py:364-372);
- `create_default_config=False` skips the default configuration.json (api.py:2222);
- the license string "Apache License 2.0" is `Licenses.APACHE_V2` (constants.py:118);
- the read-back fails closed (L115-122): a missing key, an unexpected type, or any value but 1 stops the run with exit 3 before any file.

**No token is read or printed:**
- auth comes from the saved cookies, via `get_cookies` falling back to `ModelScopeConfig.get_cookies()` (api.py:258-262);
- the library's own prints are "New model created successfully at <url>." (api.py:2239) and "Committing file to <repo> ..." (api.py:2473).

**Refusal paths** (L65-106) all return 2 before any network write, with B1 fixed:
- the record exists;
- the README or configuration.json hash differs;
- the export record hash differs;
- an export file's hash differs from the export record;
- the lookup fails;
- the repo exists.

**File list:**
- **What goes up:** the 6 export files in lm05b_export.json's files_sha256, the export record itself, the card and configuration.json.
- **lm05b_export.json** hashes to cad962cc3bff438d… on the instance (GET, 16:11:18), equal to `EXPORT_INFO_SHA256`. Its files_sha256 equals verify_0900.json's files_sha256.
- **verify_0900.json** is rightly left out: it holds 2 GPU UUIDs (nvidia_smi_before and nvidia_smi_after) and the eval environment's paths.
- **Order:** smallest first, safetensors last (L93; the mock order confirms it).

**Remote check:**
- The field names `Path`, `Size` and `Sha256` match what the library itself reads (file_download.py:753 via `FILE_HASH = 'Sha256'`, constants.py:16).
- `get_model_files` already drops `.gitattributes` (api.py:1350).

**Operational:**
- The 2.1 GB is hashed twice: once by the script and once by `upload_file`.
- Run it detached, with the log outside the GitHub package, and poll the record.
- If README.md is edited after this review, `LOCAL_SHA256` (L35-38) must be updated with it.

## Model card (question 2)

Every claim not listed as a finding above matches its source.

| Claim (README.md line) | Source | Check |
|---|---|---|
| 527.5M, tied (22) | REPORT.md:50 "527.5M"; recomputed from config.json: 527,473,472 total, 460,364,608 non-embedding, 2.110 GB in fp32 | matches |
| 24 layers, 3:1, 18 + 6 (23) | config.json `layer_types` (3 linear, 1 full, ×6); main_hybrid.yaml `GGGA` | matches |
| 1024 / 3072 SwiGLU (24) | config.json `hidden_size`, `intermediate_size`, `hidden_act` silu | matches |
| 8 query heads, 2 KV heads, head_dim 256, partial RoPE 25%, θ 1e6 (25) | config.json; main_hybrid.yaml | matches. The attention is the gated kind (`attn_gate: elementwise`); the card just says 全注意力 |
| GDN 16 heads, 128 / 128, conv 4, floor −20 (26) | config.json `linear_*`, `lm05b_g_floor` 20.0 | matches |
| 65,536 BPE; 5.04 and 4.33 bytes/token (27) | config.json; README data section; REPORT 结论 3 | matches |
| Context 4096, float32 (28-29) | a800x2_stage1.yaml `seq_len`; lm05b_export.json `dtype` | matches |
| Qwen3_5ForCausalLM; floor added by `modeling_lm05b_floor.py`, so trust_remote_code is needed (31) | config.json `architectures` and `auto_map`; the modeling docstring | matches |
| 7 sequences verified, no failures, EOS id 0 prefixed (31) | verify_0900.json: 7 sequences, `fails` [], `pass` true, `prefix_token_id` 0 | matches, scope as in m4 |
| 2 × A800; 1,048,576 tokens per step; length 4096 (35) | a800x2_stage1.yaml | matches |
| Stage 1: 22,889 steps, about 24B tokens; mix 0.55/0.15/0.15/0.10/0.05, and 0.42/0.25/0.15/0.10/0.08 for the first 1,497 steps (36) | decisions.md:102 (switch at step 1497); stage1_mix.yaml; stage1_mix_en55.yaml; 22,889 × 1,048,576 = 24,000,856,064 | matches |
| Anneal: 5,723 steps, about 6B tokens, 1−√ decay to 0; mix 0.165/0.24/0.23/0.16/0.205 on the four HQ slices and wiki (37) | a800x2_anneal.yaml (`decay_type: 1-sqrt`, `min_lr_ratio: 0.0`); anneal_ab_B.yaml on the instance (GET 16:14:46); REPORT 结论 16 | matches |
| int_score ≥ 4 slices (37, 45) | scripts/prepare_data.sh:87, 89 (`int_score:4`) | matches |
| Total 30,001,856,512 at step 28,612 (38) | lm05b_export.json `meta_tokens_seen` | matches |
| NorMuon + AdamW β2 0.95; cautious weight decay 0.1; lr 4e-3; warmup 1,000 then constant (WSD); ZClip with cap 1.0 (39) | a800x2_stage1.yaml `optim` and `schedule` | matches |
| From step 7,671: z-loss 1e-4, A cap 620, floor −20 (39) | REPORT 结论 10; main_hybrid_acap.yaml; the anneal run line | matches |
| Data sources table (45-50) | prepare_data.sh:46-49, 69-98; the project README data table | matches. The anneal corpus was fetched from its ModelScope mirror AI-ModelScope/opc-annealing-corpus |
| Eval method: CPU fp32, first 1024 predicted tokens, held-out split, exact copies removed (54) | REPORT 13.4 (lines 275-276) and 13.5 | matches |
| English: 0.8120 vs 0.8117, +0.0003, se 0.0023 (56) | REPORT 13.4 (0.811964 vs 0.811681, se 0.002322) | matches |
| Code, math and zh table (62-65) | c3pair_1230.json (rt_check_1530) | all 12 values match |
| Reading notes (69-71) | REPORT 13.5; c3sub_1310.json | match the 15:30 fixes (I1 of rt_check_1530) |
| model.pt and model.safetensors sha256 (110-111) | lm05b_export.json `model_pt_sha256`, `files_sha256` | match |

## Identifier scan (question 3)

The scan covered host and instance names, the word autodl, /root and /home paths, URLs, email addresses, IPv4 addresses, GPU UUIDs, token patterns and account names.
- **README.md:**
  - none, except two names of the user's own accounts: `xiaobudain111` (L86, part of the repo id) and `ds-new` (L112, the GitHub owner);
  - in particular no host name, path, URL, address, GPU UUID or token.
- **configuration.json:** none.
- **Other uploaded export files:**
  - config.json, generation_config.json, tokenizer_config.json and modeling_lm05b_floor.py: none;
  - lm05b_export.json: two `/root/autodl-tmp/...` paths (the source checkpoint and the exporter). These show the directory layout only and are low sensitivity.
- **verify_0900.json** (not uploaded): 2 GPU UUIDs and 10 paths, which confirms that leaving it out is right.
- **tokenizer.json was not scanned.** Its GET (about 16:19) came back too large for the browser tool, and nothing was kept. Its content is pinned by hash (76bd3004…) through the export record.

## Reads

All reads went through `getn` with cache no-store. Times are +08, taken when each GET was issued; paths are relative to `/root/`.

| Time | Format | Status | Characters | Path |
|---|---|---|---:|---|
| 16:11:18 | base64 | 200 | 1934 | autodl-tmp/exports/lm05b_28612/lm05b_export.json |
| 16:11:19 | base64 | 200 | 2266 | autodl-tmp/exports/lm05b_28612/config.json |
| 16:11:19 | base64 | 200 | 264 | autodl-tmp/exports/lm05b_28612/generation_config.json |
| 16:11:20 | base64 | 200 | 1249 | autodl-tmp/exports/lm05b_28612/tokenizer_config.json |
| 16:11:20 | base64 | 200 | 7976 | autodl-tmp/exports/lm05b_28612/modeling_lm05b_floor.py |
| 16:11:20 | base64 | 200 | 18043 | autodl-tmp/exports/lm05b_28612/verify_0900.json |
| 16:14:46 | text | 200 | 1546 | autodl-tmp/lm05b/configs/data/anneal_ab_B.yaml |
| 16:14:46 | text | 200 | 273 | miniconda3/lib/python3.12/site-packages/modelscope/version.py |
| 16:14:46 | text | 200 | 6934 | miniconda3/lib/python3.12/site-packages/modelscope/hub/constants.py |
| 16:14:47 | text | 200 | 186061 | miniconda3/lib/python3.12/site-packages/modelscope/hub/api.py |
| 16:16:57 | text | 200 | 6440 | miniconda3/lib/python3.12/site-packages/modelscope/hub/errors.py |
| 16:18:10 | text | 200 | 32070 | miniconda3/lib/python3.12/site-packages/modelscope/hub/file_download.py |
| about 16:19 | text | sent, result refused by the browser tool as too large; nothing kept | — | autodl-tmp/exports/lm05b_28612/tokenizer.json |

## Re-review 16:30: script v2 and model card v2 (container only)

No GETs were made for this re-review. It used what the GETs above already returned, held in the REPL.

Files:

| File | sha16 | Previous version, kept as |
|---|---|---|
| ms_upload_1605.py | bedfbd5ab92359e4 | ms_upload_1605_v1.py (c9c963cb8afb9181) |
| README.md | d8981faabd717d7f | README_v1.md (75a4e8700281daff) |
| configuration.json | e96bfb9f0a47277b | unchanged |

`LOCAL_SHA256` (L43-46) pins exactly these two files' full sha256. The script parses.

### Counts

**0 blocking, 0 important, 2 minor.**

All nine findings above are fixed. v2 may run as written.

### The nine findings

- **B1, fixed.** L211 calls `api.repo_exists(REPO, repo_type="model")` with no `re_raise`. In 1.37.1 that gives 200 → True, 404 → False, and anything else raises (api.py:785-796). The raise is caught: refuse, exit 2, message cut.
- **I1, fixed.**
  - Every step after creation runs inside `try` (L224-237); an exception is recorded with `cut()` and exits 3.
  - The read-back uses `get_model(REPO, revision=None)`, which in 1.37.1 builds the address without `?Revision` (api.py:582-585).
  - `--resume` (L181-205):
    - needs the first record with `created` true;
    - re-reads visibility, which must be 1;
    - uploads only the files that `compare()` lists as missing or differing in size or sha256;
    - compares again and writes `ms_upload_1605_resume_<HHMMSS>.json`.
  - Resume cannot create a repo: its first call, `get_model`, raises on a missing repo before any upload.
- **m1, fixed.**
  - Visibility is read again right before `model.safetensors` (L139-146) and at the end (L155-157).
  - `ok` needs both reads to be 1, and needs the read-back after creation to be 1 too, since a 5 there stops the run at once.
- **m2, fixed.**
  - `cut()` (L54-56) replaces everything from `?` to the next whitespace, quote, `<`, `>` or `)`.
  - It is applied to the lookup error (L213), both post-creation errors (L202, L234) and the exit-1 traceback (L246).
  - Unit test on six sample texts (signed OSS and S3-style URLs, a requests "Max retries" text, a JSON `href`, a closing parenthesis, two lines): every query string is cut.
  - Limit: a credential carried in a URL *path* would not be cut. I know of none; the session cookie travels in a header (api.py:3419).
  - The library's own `logger.error` lines are not passed through `cut()`, but they carry only API addresses (`?Revision=…&Recursive=…`).
- **m3 (README:72), fixed.** The cloze evaluation is described as queued after the ablations.
- **m4 (README:31, 76, 94-95), fixed.**
  - The card states the verification's scope, "整段打分、不用缓存".
  - The example passes `use_cache=False`, with a comment that cached generation is the unverified recurrent path.
  - The card also covers `modelscope login`, the two `[lm05b_floor]` stderr lines, and long tokenizer input against the 4096 training context.
  - Nit, not counted: the first `[lm05b_floor]` line appears at the first forward call, not at load.
- **m5 (README:102), fixed.** "改为 OpenCoder 退火语料（含合成代码）…写代码的能力（如 HumanEval）没有测过" matches the sources.
- **m6 (README:107), fixed.** The OpenCSG condition is named, consistent with the dataset card as fetched at 16:2x, and hedged ("是否适用于本模型请自行确认").
- **m7 (README:113), fixed.** The card now says "将发布在".

The identifier scan of README v2 gives the same result as v1: only `xiaobudain111` (L86) and `ds-new` (L113), and no host, path, URL, address, GPU UUID or token.

### Tests

Two test sets:
- **The coordinator's set** (/tmp/mstest2, mock following `re_raise` and `revision=None`): its run copy differs from v2 only in the export path and the registered export hash.
- **My own copy** (/tmp/rt1610_ms2) adds two failures to the mock: a create call that raises after creating, and a listing error. Results:
  - Normal run: exit 0, safetensors last.
  - Visibility 1, 1, then 5 at the end: `ok` false, "visibility 5 at the end", exit 3.
  - Weights upload fails: exit 3 with the error cut, and the record lists 8 files.
  - First resume, with visibility 5 before the weights: STOP, weights not uploaded, exit 3.
  - Second resume: uploads only model.safetensors, exit 0.
  - Third resume, with nothing missing: uploads nothing, exit 0.
  - Listing error at the end: exit 3, cut.
  - 500 at lookup: exit 2, cut.

### Minor

**n1. A create call that fails after the server has created the repo leaves no way to resume (L218-223, L27-29).**
- `create_repo` runs outside any `try`, and the first record is written only after it returns.
- The mock shows the dead end when it raises after the server created the repo (say, a read timeout on the POST):
  - exit 1, with the traceback cut;
  - no record;
  - a re-run refuses as "already exists" (exit 2);
  - `--resume` refuses, because there is no record (exit 2).
- The repo would be private and empty, so this is safe, but it needs manual steps.
- The docstring's "1 … before the repo was created" is then not quite true.
- Suggest: on an exception from `create_repo`, call `repo_exists`. If it returns True, write the record with `created` true and the cut error, and exit 3, so that `--resume` can take over.

**n2. Resume records can overwrite each other, and the resume summary has no URL (L185, L163).**
- Resume records are named by HH:MM:SS, so two resumes in the same second write the same file. The mock did this; real runs are minutes apart.
- The resume summary prints `"url": null`.
- Suggest: refuse if the path exists (or add the pid), and copy `url` from the first record. Cosmetic.
