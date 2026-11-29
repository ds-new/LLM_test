# INSTALL_PLAN — slime (79aa41a8) from source on AutoDL RTX PRO 6000 Blackwell, no docker

Status markers: **[code]** = verified by reading the slime source; **[doc]** = copied from slime docs/Dockerfile
or a web source; **[machine]** = measured on the instance; **[needs GPU test]** = cannot be decided in the cloud.

Target (from ARL_BRIEF §9, verified by probe): 2x RTX PRO 6000 Blackwell Workstation (sm_120, 97,887 MiB),
driver 595.104.02, 32 vCPU, 232 GiB cgroup memory, Ubuntu 22.04, gcc 11.4, system disk 30 G, data disk 50 G,
no docker, GPUs on one PCIe switch (PXB), no NVLink.

## 1. What `build_conda.sh` does, step by step, and what we keep

| # | build_conda.sh step | Downloads from | Needed for Qwen3-4B dense + Megatron + SGLang? | Our script |
|---|---|---|---|---|
| 1 | `curl micro.mamba.pm/install.sh` (edits ~/.bashrc, ~/.condarc, touches /root/.cargo/env) | micro.mamba.pm -> GitHub | env manager only | **changed**: download the static binary to `/root/arl_env/bin`, own rc file, no ~/.bashrc edits |
| 2 | `micromamba create -n slime python=3.12 pip` | conda-forge | yes | same, prefix `/root/arl_env/mamba/envs/slime` |
| 3 | `cuda-nvcc=13.0.88 cuda-libraries-dev=13.0.3 cuda-nvtx-dev=13.0.85` from `nvidia/label/cuda-13.0.3` | anaconda.org | yes (nvcc + headers for TMS/TE/apex/JIT kernels) | conda-forge `13.0.*` first, nvidia label as fallback; asserts `nvcc` is 13.0 |
| 4 | cuda-compat 580.178 .deb from developer.download.nvidia.com, enabled via `docker/cuda-compat.sh` on drivers 535–575 | NVIDIA | **no**: driver 595 ≥ 580, `cuda-compat.sh` auto mode returns early for 595 **[code]** | skipped; `SLIME_CUDA_COMPAT=0` exported |
| 5 | `rust elfutils rdma-core` | conda-forge | rust: yes (SGLang editable install builds a Rust ext); elfutils: DeepGEMM build only; rdma-core: DeepEP only | rust + elfutils installed (rdma-core came in as a dependency) |
| 6 | constraints file (torch 2.13.0, sglang-kernel 0.4.7, …) | – | yes | same file |
| 7 | torch 2.13.0+cu130 / torchvision 0.28.0 / torchaudio 2.11.0 from download.pytorch.org/whl/cu130 | pytorch.org | yes | PyPI first (PyPI's default CUDA variant is 13.0 since 2.11 **[doc]**), checks `torch.version.cuda=="13.0"` and `sm_120 in get_arch_list()`, falls back to pytorch.org cu130 |
| 8 | `sglang-kernel==0.4.7 sgl-deep-gemm==0.2.0 --no-deps` | PyPI | sglang-kernel: yes. sgl-deep-gemm: imported by SGLang paths, harmless | same |
| 9 | torch_memory_saver (zhuzilin fork @bdab8c55) | GitHub | **yes**: `slime/backends/megatron_utils/actor.py` imports it at top level; `--colocate` forces offload_train which LD_PRELOADs its hook .so (`slime/ray/actor_group.py`) **[code]** | built from a shallow clone |
| 10 | SGLang @e00930c5 editable | GitHub | yes | shallow fetch of the commit |
| 11 | flash-linear-attention 0.5.2, tilelang 0.1.12 | PyPI | fla: only qwen3_next/qwen3_5/glm5_next plugins; tilelang: only glm5 plugin **[code]** — cheap wheels, kept for parity | kept |
| 12 | mooncake-transfer-engine-cuda13 0.3.11.post1 | PyPI | **no**: only PD disaggregation (no reference in slime/ outside sglang's disaggregation module) **[code]** | **skipped** |
| 13 | flash-attn-3 3.0.0 (cu130 index) | pytorch.org | **no**: FA3 is Hopper sm_90 only **[doc]**; comment in script says "for Hopper MLA/CP training" | **skipped** |
| 14 | TransformerEngine 2.18.0 `[pytorch,core_cu13]` (core wheel + local build of torch bindings) | PyPI | **yes**: Megatron TE layer spec is the default (`model_provider.py` `get_gpt_layer_with_transformer_engine_spec`), `--use-precision-aware-optimizer` needs TE FusedAdam (`transformer_engine.py`) **[code]** | built with `NVTE_CUDA_ARCHS=120` |
| 15 | apex @10417ace with `--cpp_ext --cuda_ext` | GitHub | optional: gives `fused_weight_gradient_mlp_cuda` for Megatron gradient-accumulation fusion; slime itself uses apex only in the glm5 plugin **[code]** | built (`INSTALL_APEX=1`, arch 12.0 only). If it fails: `INSTALL_APEX=0`; launch scripts then add `--no-gradient-accumulation-fusion` automatically |
| 16 | `nvidia-modelopt[torch]` | PyPI | **no**: only `slime_plugins/models/glm5/glm5.py` **[code]** | **skipped** |
| 17 | Megatron-LM @ae76c60e editable (+ pybind helpers) + nvidia-resiliency-ext 0.7.0 | GitHub, PyPI | yes (resiliency-ext used by Megatron's async/cached ckpt metadata, slime `checkpoint.py` "nvrx") | same |
| 18 | `pip install -r requirements.txt sglang==0.5.21`, `pip install -e . --no-deps` | PyPI | yes (wandb stays installed: `logging_utils.py` imports it unconditionally; we run with `WANDB_MODE=disabled` and no `--use-wandb`) | same |
| 19 | int4_qat kernel | local build | **no**: import guarded by try/except, only INT4 QAT export **[code]** | **skipped** |
| 20 | numpy/scipy/pyarrow/kernels pins, sgl-router fork wheel, nvidia-nccl-cu13 2.30.7 | PyPI, GitHub release | yes (router: `deployment.py` imports `sglang_router`; fork sets fields guarded by hasattr) | same |
| 21 | SGLang patches (5 files) + Megatron patches (2) | local | yes (weight-update / top-p / ckpt fixes) | Dockerfile's list of 7 SGLang patches (adds radio_layerscale, nemotron-multi-image — model-specific, harmless); all touch Python only, so no rebuild **[code: `grep '^diff --git'`]** |
| 22 | DeepGEMM fork build (`build_sgl_deep_gemm.sh`) | GitHub | **no**: used only by `--megatron-deepgemm-*` alignment options and the glm5 plugin **[code]**; SGLang enables JIT DeepGEMM only on sm_90/sm_100 | **skipped** (PyPI `sgl-deep-gemm` 0.2.0 wheel stays) |
| 23 | DeepEP fork build | GitHub | **no**: `slime/backends/megatron_utils/__init__.py` imports it inside `try/except ImportError` (MoE all-to-all only) **[code]** | **skipped** |
| – | (Dockerfile only) mamba-ssm + causal-conv1d | GitHub | **no**: Nemotron-H only | skipped (build_conda.sh does not install them either) |
| 24 | final asserts | – | – | same asserts minus the skipped components, plus `sm_120 in torch.cuda.get_arch_list()` |

## 2. Blackwell sm_120 specifics

- `TORCH_CUDA_ARCH_LIST`: build_conda default `"9.0 10.0 10.3"` has no 12.0. We set **`12.0` only** for every
  local build (TMS, TE torch bindings via `NVTE_CUDA_ARCHS=120`, apex). Faster builds and only the arch this
  machine has. If TE's binding hits "Compile for smXXXf" static_asserts (seen for TE 2.10 on GB10 in
  `docker/NOTES_GB10.md` #8), retry with `NVTE_CUDA_ARCHS=120f` (pip cmake is 4.x, which accepts the suffix).
- Prebuilt binaries:
  - torch 2.13 cu130: x86_64 wheels include Turing…Hopper + Blackwell 10.0 and **12.0** **[doc: PyTorch dev-discuss "CUDA 13.2 … Release 2.12"]**; install asserts it.
  - sglang-kernel 0.4.7: sgl-kernel's CMake adds sm_120a for CUDA ≥ 12.8 (the GB10 notes list sm_120a among the 7 gencodes) **[doc]**; whether the PyPI wheel carries it is **[needs GPU test]**: `verify_install.sh` runs `cuobjdump --list-elf` and an rmsnorm. Fallback: build sgl-kernel from the SGLang tree with `TORCH_CUDA_ARCH_LIST=12.0` (~25 min on GB10 with one arch).
  - flashinfer (SGLang dep): JIT + cubins; sm_120 support exists but SGLang picks the backend at runtime **[needs GPU test]**.
  - flash-attn-4: sm_80/90/100 only ("only sm100" per SGLang maintainers); not used by our path.
  - TE core cu13 wheel: **[needs GPU test]** (verify runs TE Linear + DotProductAttention fused/flash).
- Attention backends:
  - Megatron/TE: TE 2.18 prefers cuDNN fused attention on sm_100/sm_120, FA3 is Hopper only, FA2 is not
    installed **[doc: TE 2.18 attention guide]**. The ReTool scripts pass `--attention-backend flash`, which
    forces TE's flash-attn family; on sm_120 that would need FA2 (not installed) or FA4. Our launchers default
    to `--attention-backend auto` (TE picks cuDNN); `verify_install.sh` tests a tiny Megatron GPT with
    auto/fused/flash and reports which work.
  - SGLang: let it choose; `SGL_ATTN_BACKEND=flashinfer|triton` overrides if the default fails.
- No NVLink: `NCCL_NVLS_ENABLE=0`. Both GPUs share a PCIe switch (PXB) so P2P should work; if NCCL hangs,
  `NCCL_P2P_DISABLE=1` is the first knob **[needs GPU test]**.
- CUDA compat: not used (driver 595).

## 3. Paths (decision D2)

| What | build_conda.sh | Ours |
|---|---|---|
| micromamba root / env | `~/micromamba`, env `slime` | `/root/arl_env/mamba`, prefix `/root/arl_env/mamba/envs/slime` (system disk) |
| sglang / Megatron / TMS / apex sources | `/root/sglang`, `/root/Megatron-LM`, pip temp | `/root/arl_env/src/*` (system disk) |
| slime checkout | where the script lives | `/root/arl_env/src/slime` (GitHub @79aa41a8) |
| pip cache, TMPDIR, cargo, wheels | `~/.cache`, `/tmp` (system disk) | `/root/autodl-tmp/arl/env_cache/*`, purged by the `cleanup` stage |
| runtime caches (triton, flashinfer JIT, torch ext, XDG) | `~/.cache` | `/root/autodl-tmp/arl/cache/*` (set by `/root/arl_env/activate.sh`) |
| logs / stamps / status | stdout | `/root/autodl-tmp/arl/state/env/install/` |
| Megatron on PYTHONPATH | `/root/Megatron-LM` in the ray runtime env | `activate.sh` and the launchers export it |
Hard-coded `/root/...` paths in examples (`/root/slime/scripts/models/qwen3-4B.sh`, `/root/Megatron-LM`,
`/root/font-info/...`, `/root/dapo-math-17k/...`) are all replaced by parameters in `sft_smoke.sh` / `retool_smoke.sh`.

## 4. Network (probe results in NOTES.md)

Without acceleration github.com, pypi.org, download.pytorch.org, anaconda.org, developer.download.nvidia.com and
crates.io all time out; aliyun's **https** mirror returns 403 (AutoDL's own pip config uses
`http://mirrors.aliyun.com/pypi/simple`). With `source /etc/network_turbo` every source answered within 3 s.
Decision taken by the env agent: the installer sources `/etc/network_turbo` once for the whole run
(`GLOBAL_TURBO=1`) and uses the official indexes (pypi.org, conda-forge, crates.io, GitHub). Fallbacks if turbo
becomes slow or unavailable: `GLOBAL_TURBO=0 PIP_INDEX_URL=http://mirrors.aliyun.com/pypi/simple` (+ trusted
host), `CONDA_FORGE=https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge`, tuna crates index (written
automatically when GLOBAL_TURBO=0), torch from `https://mirror.sjtu.edu.cn/pytorch-wheels/cu130/` (reachable
directly), GitHub only through turbo (no mirror; the cloud side cannot reach GitHub either).
Launch scripts unset the proxy variables so local ray/SGLang HTTP traffic never goes through turbo.

## 5. Disk and time (estimates unless marked [machine])

| Item | Estimate |
|---|---|
| env prefix (CUDA 13 toolchain ~3 G, torch + nvidia libs ~6 G, SGLang deps incl. flashinfer/sglang-kernel/cutlass-dsl ~4 G, TE ~1.5 G, rest ~2 G) | 15–19 G on `/` |
| sources + build trees | 1–3 G on `/` |
| pip/conda caches during install (purged afterwards) | 8–12 G on the data disk |
| runtime JIT caches | 1–3 G on the data disk |
| models: Qwen3-4B HF 8 G, torch_dist 8 G, SFT model-only dist 8 G + HF 8 G | ~32 G on the data disk (delete base torch_dist after SFT) |
| RL checkpoint, model only | ~8 G each (with optimizer it would be ~56 G: 4B × (2+4+4+4) bytes) |
Time: downloads 15–40 min (depends on turbo throughput), TE bindings 10–25 min, apex 10–30 min, SGLang Rust ext
5–15 min, rest 10 min → **1–2 h** total. Actual numbers: NOTES.md.

## 6. Fallbacks if Megatron does not work on sm_120

- slime @79aa41a8 has **no FSDP backend** any more: `--train-backend` accepts only `megatron`
  (`slime/utils/arguments.py:1730`) **[code]**. There is no non-Megatron training path inside this slime version.
- Within Megatron, in order of cost:
  1. attention backend `auto`/`fused` instead of `flash` (default in our launchers);
  2. `--no-gradient-accumulation-fusion` if apex fails (automatic);
  3. `--transformer-impl local` (Megatron's local spec, no TE layers): loses `--use-precision-aware-optimizer`
     (TE FusedAdam), needs CP=1, slower; checkpoint format compatibility with TE-spec conversions is
     **[needs GPU test]**;
  4. older slime release that still had the FSDP backend (would mean a different SGLang/Megatron stack and a
     different patch set — a decision for the decision agent, not attempted).

## 7. Order on the machine

1. `machine_probe.sh` (done, `state/env/probe.json`)
2. deploy `run_job.sh / stop_job.sh / job_status.sh / watchdog.sh` (done; watchdog not started)
3. `run_job.sh -n install -- bash install_slime_autodl.sh`; poll `state/env/install/status.json`
4. `verify_install.sh` (tiny Megatron GPT + SGLang server need the Qwen3-4B HF dir from the data agent)
5. `sft_smoke.sh` (D1; NUM_ROLLOUT=3 first as a short smoke, then the full ~47 steps), then `retool_smoke.sh`
