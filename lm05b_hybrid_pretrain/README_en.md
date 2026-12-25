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
python -m lm05b.tools.summarize_runs --prefix tiny_ --last 3 --baseline tiny_a0_base_s1   # rank on mean val BPB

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
NGPU=2 bash scripts/run_train.sh configs/model/main_hybrid.yaml configs/train/a800x2_stage1.yaml configs/data/stage1_mix.yaml
rm -rf /root/autodl-tmp/runs/a800x2_s1/ckpt/step_00022000   # keep only the branch point
NGPU=2 AUTO_SHUTDOWN=1 bash scripts/run_train.sh configs/model/main_hybrid.yaml configs/train/a800x2_anneal.yaml configs/data/anneal_mix.yaml
python -m lm05b.tools.avg_ckpt --run /root/autodl-tmp/runs/a800x2_anneal --last 4 --out /root/autodl-tmp/runs/avg4
```

Disk: ~30 GB of shards. Stage 1 keeps the newest 3 checkpoints (the newest 2 with optimizer state, ~4.5 GB each)
and weights-only milestones every 5000 steps (~2.1 GB each), ~24 GB at the peak; the anneal keeps its newest full
checkpoint and 3 weights-only ones for averaging (`ckpt_keep_optim: 1`). `lm05b.data.fetch` refuses a batch that would leave less than 5 GB free.

Overrides: `--set optim.lr=3e-3 max_steps=200` (train config) and `--model_set layer_pattern=A d_ff=3584`
(model config). Runs resume automatically from the newest complete checkpoint; SIGTERM checkpoints and exits.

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
Offline runs are packed by `scripts/pack_wandb_offline.sh` into `/root/autodl-tmp/wandb_offline_*.tar.gz`; copy it to
`~/Downloads` on the Mac, then `tar xzf wandb_offline_*.tar.gz && wandb sync --project lm05b wandb/offline-run-*`.

## Layout

```
lm05b/model/      layers.py (norms, partial RoPE, doc masking, attention backends, gated attention, MLP)
                  gdn.py (Gated DeltaNet / KDA-style channel decay: fla kernels + exact reference), model.py
lm05b/optim/      normuon.py (NorMuon / Polar Express / per-head / CWD), build.py (AdamW groups, WSD, ZClip)
lm05b/data/       train_tokenizer.py, prepare.py, fetch.py (stream HF repos: download -> tokenize -> delete),
                  loader.py (deterministic resumable mixture), readers.py
lm05b/train.py    DDP trainer: bf16, regional torch.compile, token-sum loss, telemetry, eval, checkpoints
lm05b/eval/       bpb.py, lm_eval_wrapper.py (native checkpoints), generate.py
lm05b/tools/      export_hf.py, avg_ckpt.py, flops.py, bench.py, profile_step.py, summarize_runs.py
lm05b/agents/     watchdog.py (status.json for the agent loop; opt-in idle shutdown)
agents/           AGENTS.md (the nine-agent charter), decisions.md
tests/            73 CPU tests (HF Qwen3.5 logit equivalence, doc isolation, resume determinism, fused CE, ...)
                  + 10 GPU tests (fla GDN / KDA vs reference, FA2 / Flex vs SDPA forward and backward, fused CE,
                  fla short conv vs the masked reference)
```

Research switches (`value_residual`, `peri_ln`, `xsa`, `mlp_type: relu2`, `attn_gate: headwise`,
`gdn_decay: channel` for Kimi-style per-channel decay, `gdn_neg_eigval: true` for beta in (0, 2)) are for ablations
and make a config non-exportable to Qwen3.5; `ModelConfig.hf_compatible()` reports why.

Optional data: `FINEPHRASE=1e9 bash scripts/prepare_data.sh` streams 1B tokens of HuggingFaceFW/finephrase
(structured English rephrasings, read from `rollout_results[0].text`) for ablation a14
(`configs/data/stage1_mix_finephrase.yaml`).
