# lm05b: 0.5B Qwen3.5-style hybrid LM, pre-training from scratch on A800

A compact, tested pre-training stack built from the techniques catalogued in
[pretrain-index](https://github.com/Sudhendra/pretrain-index). The full rationale, budgets and ablation plan are in
the training-plan doc that accompanies this repo.

| | default (`configs/model/main_hybrid.yaml`) |
|---|---|
| Parameters | 527.5M total, 460.4M non-embedding, tied 64K vocab |
| Backbone | 24 layers, d=1024, 3:1 Gated DeltaNet : gated full attention (Qwen3.5 layout) |
| Attention | 8 heads x 256, 2 KV heads, elementwise sigmoid output gate, QK-norm, partial RoPE 0.25 |
| Gated DeltaNet | 16 heads x 128, short conv 4, L2-normalised q/k, fla Triton kernels |
| MLP / norms | SwiGLU 3072, zero-centred (1+w) RMSNorm |
| Optimizer | NorMuon (Polar Express, per-head blocks, RMS-matched 0.2, cautious WD) + AdamW |
| Schedule | WSD: warmup 1000 steps, stable, branchable 1-sqrt cooldown to 0 |
| Export | 1:1 to HF `Qwen3_5ForCausalLM` (transformers / vLLM / SGLang) |

## Quick start (AutoDL, 1-8 x A800)

```bash
bash scripts/setup_autodl.sh                 # deps, pytest (CPU + GPU kernel checks), throughput benchmark
PRESET=full bash scripts/prepare_data.sh     # tokenizer + streamed uint16 shards -> /root/autodl-tmp/data/tok (~117 GB)
STAGE=tiny bash scripts/ablations.sh         # screening queue (wandb project lm05b-ablations)
python -m lm05b.tools.summarize_runs --prefix tiny_ --seeds tiny_a0_base_s1,tiny_a0_base_s2 --k 3 --floor 0.003   # G1 table

# main run: stage 1 (40B tokens, stable LR) then stage 2 (10B tokens, cooldown on the anneal mix)
NGPU=8 bash scripts/run_train.sh configs/model/main_hybrid.yaml configs/train/main_stage1.yaml configs/data/stage1_mix.yaml
NGPU=8 AUTO_SHUTDOWN=1 bash scripts/run_train.sh configs/model/main_hybrid.yaml configs/train/main_anneal.yaml configs/data/anneal_mix.yaml

python -m lm05b.tools.avg_ckpt --run /root/autodl-tmp/runs/main_hybrid_anneal --last 6 --out /root/autodl-tmp/runs/avg6
python -m lm05b.eval.bpb --ckpt /root/autodl-tmp/runs/avg6 --data configs/data/stage1_mix.yaml
python -m lm05b.tools.export_hf --ckpt /root/autodl-tmp/runs/avg6 --tokenizer /root/autodl-tmp/tokenizer --out hf_export --verify
lm_eval --model hf --model_args pretrained=hf_export,dtype=bfloat16 --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande,cmmlu,ceval-valid
```

## 2 x A800 with ~60 GB of free disk (30B tokens, ~5.2 days at the measured 38% MFU)

```bash
PRESET=lean60 bash scripts/prepare_data.sh   # 15B tokens, ~30 GB of shards; raw files are deleted batch by batch
NGPU=2 bash scripts/launch_stage1.sh         # data gate + 60-step smoke test, then stage 1; marks its last checkpoint KEEP
rm -rf /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022000   # keep only the branch point
NGPU=2 AUTO_SHUTDOWN=1 bash scripts/run_train.sh configs/model/main_hybrid.yaml configs/train/a800x2_anneal.yaml configs/data/anneal_mix.yaml
python -m lm05b.tools.avg_ckpt --run /root/autodl-tmp/runs/a800x2_anneal --last 4 --out /root/autodl-tmp/runs/avg4
bash scripts/eval_model.sh ckpt /root/autodl-tmp/runs/avg4 /root/autodl-tmp/eval/lm05b_avg4   # same evaluation as the baseline
```

Gates before stage 1 (`scripts/launch_stage1.sh`): `lm05b.tools.check_data` fails when a source of the mix would be
read more than 2.5 times for the stage's `train_tokens` (a source still downloading looks complete to the loader);
`scripts/smoke_test.sh` runs the exact configs for 60 steps with evaluation, diagnostics and a checkpoint every 20 steps
and `lm05b.tools.check_smoke` checks them (two GPU-only bugs on 2026-12-25 would each have stopped stage 1 at its first
diagnostic step). Continuing later: the KEEP checkpoint keeps its optimizer state and is never pruned; raise
`train_tokens` in the stage-1 config, rerun with the same `run_name` (it resumes the stable phase from there), then
branch a new anneal from the new end. More tokens need more unique data (`PRESET=full`, ~2 bytes per token on disk).

## Evaluation for small models

`scripts/eval_model.sh` runs one procedure for an lm05b checkpoint and for a Hugging Face model:
`lm05b.eval.bpb_text` (bits per byte on the decoded validation text of the five domains, comparable across tokenizers)
and `lm05b.eval.lm_eval_wrapper` (cloze-style suite through lm-evaluation-harness, MMLU in its continuation form, with
the DataDecide proxies of `lm05b/eval/proxy_metrics.py`: answer likelihoods normalized per character, which predict
which pretraining setup wins better than accuracy does at small scale, plus gold-answer BPB). lm_eval lives in a
separate venv (`envs/lm05b_eval`, which reads the training venv's packages through a .pth file), so the training
environment is never changed. Same-compute baseline: `scripts/eval_baseline_pythia.sh` scores Pythia-410M at step14000
(29.4B tokens, lm05b's 30B), step19000 (39.8B, about the same 6ND compute) and step143000 (final).
Through hf-mirror, the Hub's listing API is rate-limited (HTTP 429), which stalls MMLU's 57 subject configs:
`python -m lm05b.eval.task_data` downloads MMLU's three parquet files by resolve URL into `/root/autodl-tmp/eval_data`,
which `eval_model.sh` then reads in place of the Hub; with every dataset cached, `EVAL_OFFLINE=1` makes no Hub calls.
The eval venv also carries brotli 1.2 (httpx2 needs it to decode brotli-encoded downloads; the image has 1.0.9).
`bpb_text` keeps the first 32 KB of each validation document (`--max_doc_bytes`, default 32768; `EVAL_MAX_DOC_BYTES`
in `eval_model.sh`): otherwise three degenerate documents (two huge numbers written out in digits and a repetitive
solutions manual) make up about 70% of the math domain's tokens. Hugging Face models run in the dtype they were saved
in (`--dtype auto`; `EVAL_DTYPE` in `eval_model.sh`), so Pythia runs in fp16, as it was trained: in bf16 its LAMBADA
accuracy drops from 0.517 to 0.474 in the official lm-eval CLI. lm05b checkpoints run in bf16.

Disk: ~30 GB of shards. Stage 1 keeps the newest 3 checkpoints (the newest 2 with optimizer state, ~4.5 GB each)
and weights-only milestones every 5000 steps (~2.1 GB each), ~24 GB at the peak; the anneal keeps its newest full
checkpoint and 3 weights-only ones for averaging (`ckpt_keep_optim: 1`). `lm05b.data.fetch` refuses a batch that would leave less than 5 GB free.

Overrides: `--set optim.lr=3e-3 max_steps=200` (train config) and `--model_set layer_pattern=A d_ff=3584`
(model config). Numeric strings that YAML 1.1 leaves as text, such as `1e-3`, are read as numbers for numeric fields.
Runs resume automatically from the newest complete checkpoint; SIGTERM checkpoints and exits.

## Measured on 2 x A800 80GB PCIe (AutoDL, 2026-12-25)

- `bash scripts/env_setup.sh && source /root/autodl-tmp/lm05b_env.sh`: venv on the data disk over the image's torch,
  plus fla 0.6.2 and transformers 5. Launch with `python -m torch.distributed.run` (what `run_train.sh` does): a bare
  `torchrun` is the system script and starts workers without the venv, so the fla GDN kernels are missing (the model
  now refuses to fall back to the O(T) reference on a GPU).
- Attention uses PyTorch's built-in FlashAttention-2 varlen kernels when the `flash_attn` package is missing or broken.
  FlexAttention's backward at head_dim 256 took 54% of a step on the A800.
- The short convolution runs fla's `causal_conv1d` kernel (with document boundaries as `cu_seqlens`) instead of a
  masked PyTorch convolution: 566 -> 456 ms per 16K-token micro-step on one GPU, and 18 GB less peak memory (54.9 -> 37.2 GB).
- Main model, 2-GPU DDP over PCIe: micro-batch 8 at 1965 ms/step, 33.3k tokens/s per GPU, 38.1% MFU, 67.4 GB peak
  (micro-batch 4: 2023 ms, 37.0%, 40.3 GB). Before the conv kernel, micro-batch 8 ran out of memory.
- Data downloads: ModelScope's listing API can time out; listing requests retry with backoff, a failed source is
  run again (it resumes), and `LANES=a` / `LANES=b` reruns one lane of `prepare_data.sh` alone.
- `nproc` follows `OMP_NUM_THREADS` (8 on AutoDL images); the data script reads the cgroup CPU quota instead.
- Tokenizer training holds every distinct pre-token in RAM; Chinese runs are long and mostly unique, so a 3e9-char
  sample needed more than 188 GB. The agent pipeline uses `SAMPLE_CHARS=1.5e9`.
- `lm05b/tools/profile_step.py` prints a per-kernel breakdown of one training step.
- Small screening models: `STAGE=tiny MAX_PRIO=P1 bash scripts/ablations_parallel.sh` runs one single-GPU run per GPU.

## wandb

Every run logs to wandb (`wandb_mode: auto` = online when `WANDB_API_KEY` or `~/.netrc` exists, else offline).
Offline runs are packed by `scripts/pack_wandb_offline.sh` into `/root/autodl-tmp/wandb_offline_*.tar.gz`. That archive is
cumulative and mixes every project under runs/, so syncing it whole with `--project lm05b` files the ablation runs under
the main project. Use the per-project packs instead (see results/lm05b_hybrid_pretrain_v1/README.md): copy one to
`~/Downloads` on the Mac, then `tar xzf <pack> && wandb sync --project <project> wandb/offline-run-*`, with `lm05b` for
the main run and `lm05b-ablations` for the ablations.

## Layout

```
lm05b/model/      layers.py (norms, partial RoPE, doc masking, attention backends, gated attention, MLP)
                  gdn.py (Gated DeltaNet / KDA-style channel decay: fla kernels + exact reference), model.py
lm05b/optim/      normuon.py (NorMuon / Polar Express / per-head / CWD), build.py (AdamW groups, WSD, ZClip)
lm05b/data/       train_tokenizer.py, prepare.py, fetch.py (stream HF repos: download -> tokenize -> delete),
                  loader.py (deterministic resumable mixture), readers.py
lm05b/train.py    DDP trainer: bf16, regional torch.compile, token-sum loss, telemetry, eval, checkpoints
lm05b/eval/       bpb.py, bpb_text.py (any tokenizer), lm_eval_wrapper.py (lm05b and HF models), proxy_metrics.py,
                  generate.py
lm05b/tools/      export_hf.py, avg_ckpt.py, flops.py, bench.py, profile_step.py, summarize_runs.py (G1 table),
                  check_data.py, check_smoke.py, keep_ckpt.py
lm05b/agents/     watchdog.py (status.json for the agent loop; opt-in idle shutdown)
agents/           AGENTS.md (the nine-agent charter), decisions.md
tests/            149 CPU tests (HF Qwen3.5 logit equivalence, doc isolation, resume determinism, fused CE,
                  text BPB for lm05b and HF models, G1 rule, data gate, smoke check, KEEP retention, patch v3.1,
                  looped depth, the exact Gated DeltaNet-2 recurrence, MoE routing and balance loss, ...)
                  + 15 GPU tests (fla GDN / KDA / GDN-2 vs reference, FA2 / Flex vs SDPA forward and backward, fused CE,
                  fla short conv vs the masked reference, diagnostics under autocast, the 12-head wy_dqkg config,
                  MoE compiled vs eager under the same routing)
```

Research switches (`value_residual`, `peri_ln`, `xsa`, `mlp_type: relu2`, `attn_gate: headwise`,
`gdn_decay: channel` for Kimi-style per-channel decay, `gdn_neg_eigval: true` for beta in (0, 2), and looped depth
`loop_start` / `loop_end` / `loop_count` / `loop_inject`, added 2027-01-01: blocks loop_start..loop_end-1 run
loop_count times with shared weights, each later pass starting with a zero-init per-channel gate times the hidden
state that entered the loop), `gdn_gates: channel` (Gated DeltaNet-2, added 2027-01-02: on top of KDA's per-channel
decay, beta split into a per-key-channel erase gate and a per-value-channel write gate; needs `gdn_decay: channel`;
fla 0.6.2 chunk_gdn2 on GPU), and a mixture of experts `moe_experts` / `moe_top_k` / `moe_d_ff` / `moe_shared_d_ff`
(added 2027-01-02: every MLP becomes a top-k router over SwiGLU experts plus an always-on shared expert, dropless,
the router in fp32, the balance loss `moe_aux_coef` and router z-loss `moe_z_coef` in the gradient only) are for
ablations and make a config non-exportable to Qwen3.5;
`ModelConfig.hf_compatible()` reports why. The 01-01 tiny ablation found looping worse than adding real layers at the same compute (four middle blocks run twice: validation BPB 0.0096 above twelve unique blocks), so the main run does not use it; see results/lm05b_hybrid_pretrain_v1/REPORT.md, section 14. The 01-02 tiny ablations found Gated DeltaNet-2 indistinguishable from a wide FFN with the same parameters and compute, and the MoE 0.0236 BPB below the base at the same active compute; the main line is budgeted by total parameters, so it uses neither (section 16).

This tree is the code the final model (step 28612) was trained with, plus the default-off looped-depth option (with
it off, init, logits, loss and every gradient are bitwise identical to the old code, the 24-layer model included) and
the default-off Gated DeltaNet-2 and MoE options of 01-02 (with the GDN-2 gates off, the tiny default and KDA models'
state, parameter names and logits are bitwise identical to the old code, verify_off_0102.py; with the MoE off, the tiny
default, KDA and GDN-2 models' state, names, logits, training loss and gradients are too, verify_off_moe_0102.py; both
in results/lm05b_hybrid_pretrain_v1/agents/abl_0102/; on 01-02 the full suite passed on the
instance, 162 tests with none skipped (the instance's tests/test_fetch.py has two tests fewer than this tree's;
lm05b/data/fetch.py is identical), and 149 passed in the container with the 15 GPU tests skipped).
config.py, train.py, data/loader.py, model/gdn.py, scripts/run_train.sh, scripts/launch_stage1.sh,
configs/train/long_ctx.yaml and two tests are the patch v3.1 versions deployed on 12-28; a800x2_anneal.yaml and
anneal_ab_* are the anneal and A/B configs. What was uploaded here up to 12-31 was the 12-25 to 12-27 code without
these changes; the deployed versions and their hashes are recorded in results/lm05b_hybrid_pretrain_v1/agents/
patch_v31/tree/ and agents/relay_v2/, and the looped-depth change and its checks in agents/abl_0101/.

Optional data: `FINEPHRASE=1e9 bash scripts/prepare_data.sh` streams 1B tokens of HuggingFaceFW/finephrase
(structured English rephrasings, read from `rollout_results[0].text`) for ablation a14
(`configs/data/stage1_mix_finephrase.yaml`).
