# arl_env NOTES (progress + open questions)

Machine: AutoDL bjb3 `...uwmq-6b0c3249`, 2x RTX PRO 6000 Blackwell WS (sm_120, 97,887 MiB), driver 595.104.02,
32 cores (cgroup cpu.max 3200000/100000), memory cgroup 249,108,103,168 B (~232 GiB), memlock unlimited,
/dev/shm 116G, Ubuntu 22.04 (glibc 2.35, gcc 11.4), system CUDA 12.8 at /usr/local/cuda, base miniconda
(jupyter-lab runs from /root/miniconda3, pid 1216). GPU topology GPU0<->GPU1 = PXB (same PCIe switch), no NVLink.
`shutdown` = /usr/bin/shutdown (205-byte AutoDL wrapper script).

Layout (decision D2): env on system disk `/root/arl_env/`; caches/logs/state on data disk
`/root/autodl-tmp/arl/{env_cache,state/env}`; scripts at `/root/autodl-tmp/arl/scripts/env/`.

## Timeline
- 10:55 deployed lib_arl.sh, run_job.sh, stop_job.sh, job_status.sh, watchdog.sh (watchdog NOT started), machine_probe.sh.
- 10:58 machine_probe.sh (job probe-20261126-105809-2715) -> /root/autodl-tmp/arl/state/env/probe.json. Succeeded.
- 11:05 install started as job `install-20261126-110506-5619` (GLOBAL_TURBO=1, pip index pypi.org via turbo).

## Network probe (verified, 2026-11-26 ~11:00, 8 s timeout, "direct | with /etc/network_turbo")
| source | direct | turbo |
|---|---|---|
| github.com (web, git smart-http, releases, raw) | timeout | 200/206, 1.3-3.8 s |
| micro.mamba.pm / micromamba GH release | timeout | 206 |
| pypi.org | timeout | 206 0.76 s |
| pypi tuna (https) | timeout | 206 |
| pypi ustc / tencent (https) | 206 (1.7 s / 5.7 s) | 206 0.3 s |
| pypi aliyun **https** | 403 | 403 |
| AutoDL default pip index = **http**://mirrors.aliyun.com/pypi/simple (from pip config; not probed over http) | ? | ? |
| download.pytorch.org/whl/cu130 | timeout | 206 0.4 s |
| mirror.sjtu.edu.cn/pytorch-wheels/cu130 | 200 0.96 s | 206 |
| conda.anaconda.org conda-forge / nvidia label | timeout | 206 |
| tuna conda-forge | timeout | 206 |
| ustc conda-forge | 206 5 s | 206 0.2 s |
| developer.download.nvidia.com | timeout | 206 |
| index.crates.io / static.crates.io | timeout | 206 |
| tuna crates index | 206 | 206 |
| modelscope.cn | 200 5.1 s | 200 0.26 s |
| huggingface.co | timeout | 206 4.9 s |
| hf-mirror.com | 200 3.0 s | 206 |
Conclusion: run the whole install with turbo on, official indexes. Throughput of large downloads through turbo: see install logs.

## Job scripts test (cloud, fake jobs): `bash tests/test_jobs.sh` -> 32 passed, 0 failed
success / failure / HOLD fresh blocks / HOLD removed -> fires / stale HOLD ignored / other job running blocks /
stop_job kills group + env-tagged daemonized child and spares an untagged decoy / wrapper SIGKILL -> lost /
idle mode / disarm file / refuses without explicit DRY_RUN / single-instance lock.

## Install stages (filled in as they finish; times from install_main.log, machine clock UTC+8)
| stage | result | time | sys disk free after |
|---|---|---|---|
| preflight | ok | 0 s | 30G |
| micromamba | ok (GitHub release via turbo) | 3 s | 30G |
| env_create (python 3.12, conda-forge via turbo) | ok | 62 s | 30G |
| cuda_toolkit (conda-forge cuda 13.0.*, rust 1.100, elfutils; 78 pkgs, 2 GB download) | ok, nvcc 13.0 | 151 s | 25G |
| env_hooks | ok | 1 s | 25G |

## Open questions
- Whether the PyPI torch==2.13.0 wheel is the cu130 build (install checks torch.version.cuda and falls back to download.pytorch.org).
- sglang-kernel 0.4.7 sm_120 cubins (verify_install.sh checks with cuobjdump + rmsnorm).
- TE attention backend on sm_120 for Megatron (`--attention-backend flash` in the ReTool script uses FA2/FA3 which are absent/Hopper-only) -> verify tests auto/fused/flash.

## Bandwidth (machine, 11:10-11:20)
- Total inbound ~8 MB/s for the whole instance (/proc/net/dev), shared with the data agent's modelscope
  download (4.2 GB of models by 11:17). torch wheel (527 MB) via pypi.org+turbo progressed ~1.5 MB/s, with stalls.
- Direct mirror speed test (30 s each, cudnn-cu13 wheel): huaweicloud and ustc delivered ~1 MB in 30 s while the
  link was saturated; AutoDL's http aliyun mirror failed name resolution at that moment. Not conclusive: the
  link was busy. Re-test when the data agent's download ends.
- Job script tests on the machine: tests/test_jobs.sh 32 passed / 0 failed (11:11).

## 11:20 BLOCKER: network throughput collapsed -> stopped to ask the decision agent
- torch stage (job install-20261126-110506-5619, stage `torch`) has been downloading torch-2.13.0 (526.6 MB) since 11:09:
  373.0 MB at 11:12:58, 375.4 MB at 11:16:03, 376.7 MB at 11:17:40 -> ~10 KB/s now.
- Point tests at ~11:19 (5 s each): turbo->files.pythonhosted.org 107 KB/s, turbo->GitHub release 9 KB/s,
  direct->ustc PyPI mirror 13 KB/s. The data agent's modelscope download of Qwen3-4B is also stuck at 4206 MB.
- Remaining downloads for the install: ~7-9 GB (torch nvidia libs ~3 GB, sglang deps ~3 GB, TE ~1 GB, rest).
  At current speed that is >1 day; at the 8 MB/s seen at 11:10 it is ~20 min.
- Install job left running (harmless, resumes where pip is). To stop it: `bash stop_job.sh install-20261126-110506-5619`.
  Restart later with the same command; stamped stages are skipped.
- Done so far: micromamba, env (python 3.12), CUDA 13.0 toolchain (nvcc 13.0) + rust, env hooks, pip setup.
  /root/arl_env = 6.0 G; data disk env_cache ~1 G.

## 11:35 Resumed in GPU-less mode (decision D4: download only, no install/compile)
- Machine: 0.5 core / 2 GB, data disk 200 G (5.2 G used), system disk 24 G free; /root/arl_env (6.0 G) intact,
  install stamps preflight..pip_setup intact; partial torch wheel (379,322,368 B) found in env_cache/tmp.
- New `prefetch_autodl.sh` (parts: torch_resume, big, wheels, te_sdist, git, router, cargo, report).
  * PyPI = huaweicloud mirror, reached directly (proxy vars unset). Turbo only for GitHub.
  * `pget`: parallel HTTP Range download (6-8 connections) with resumable part files and sha256 check
    (sha from the index link). Rationale: the model download holds most of the 2.4 MB/s with one
    connection; a single curl of ours got ~12 KB/s. Tested in the cloud against a local range server
    (prefix + 4 parts -> byte-identical).
  * torch: keeps the 379 MB prefix pip left behind, fetches only the rest.
  * `pip download --prefer-binary` with the slime constraints for the whole runtime set (slime requirements
    inlined, sglang==0.5.21 + deps, torch trio, fla, tilelang, pins), build tools, TE core wheel; the TE
    torch-binding sdist is fetched as a file (no metadata build). Heavy sdists are never built.
  * git (via turbo, sequential): slime, torch_memory_saver, Megatron-LM (+submodules), router wheel, apex,
    sglang (last; the PyPI sglang 0.5.21 wheel is the fallback), then `cargo fetch` (tuna crates mirror).
- install_slime_autodl.sh updated: offline-first `pipi` (--no-index --find-links env_cache/wheels, then
  index fallback), GLOBAL_TURBO=0 default, huaweicloud index, SGLANG_MODE=auto|source|wheel (wheel mode
  applies the Python-only patches to site-packages with `git apply -p2 --include='sglang/*'`),
  CARGO_NET_OFFLINE when crates were prefetched, router fork wheel optional.
- Incident: first prefetch run (11:37) used single-connection curl -> 12 KB/s; stopped my own process group
  (prefetch, pgid 1890) and my own dry-run test (`pkill -f reporttest`, pattern limited to my test dir), restarted 11:43.
- 11:48-11:51 git line (turbo) finished fast once turbo recovered: slime 79aa41a8 (23M), torch_memory_saver bdab8c55 (656K),
  Megatron-LM ae76c60e (112M, with submodules), router fork wheel (28.7 MB), apex 10417ace (23M), sglang e00930c5 (182M),
  all under /root/arl_env/src. Before that, GitHub via turbo returned 503 three times (11:44-11:47).
- 11:51 speed test (10 s each, same cudnn wheel): turbo->files.pythonhosted.org 10.9 MB/s (109 MB);
  huaweicloud direct 0 bytes. -> added TURBO_ALL=1 to prefetch (pypi.org + crates.io through turbo),
  stopped my prefetch process groups and the dry-run planner, restarted 11:54 with TURBO_ALL=1.
  torch pget resumed from the same part files (same byte ranges, sha256 checked at the end).
- 11:59 sglang-kernel 0.4.7 (373 MB) done; 12:0x transformer_engine_cu13 2.18.0 (279 MB) done; nccl 2.30.7 done (big.done).
- 12:02 cargo fetch of sglang/rust workspace done (crates.io via turbo; cache 829 MB incl. index).
  First cargo attempt failed: cargo needs rustc on PATH (fixed). Scope reduced to sglang/rust (setup.py builds only that workspace).
- 12:05 runtime resolve conflict: torch 2.13.0 pins nvidia-nccl-cu13==2.29.7, slime pins 2.30.7 (installed later with --no-deps,
  as build_conda.sh does). Removed nccl from the resolve set (it is fetched separately). Resolve re-running.
- Finding for the install: sglang/python/pyproject build-system requires torch==2.13.0 + setuptools-rust + setuptools-scm;
  install now builds sglang with --no-build-isolation and SETUPTOOLS_SCM_PRETEND_VERSION=0.5.21 (shallow clone has no tags).

## 12:32 Status (prefetch still running in background: `TURBO_ALL=1 prefetch_autodl.sh all`, setsid/nohup)
Fetched and verified (sha256 from the index where available):
| file | size |
|---|---|
| torch-2.13.0-cp312-cp312-manylinux_2_28_x86_64.whl (PyPI default = CUDA 13.0 build: depends on cuda-toolkit 13.0.3 / nvidia-*-cu13) | 526.6 MB (379 MB reused from the interrupted pip download) |
| sglang_kernel-0.4.7-cp310-abi3-manylinux2014_x86_64.whl | 373.1 MB |
| transformer_engine_cu13-2.18.0-py3-none-manylinux_2_28_x86_64.whl | 279.5 MB |
| nvidia_nccl_cu13-2.30.7-py3-none-manylinux_2_18_x86_64.whl | 216.0 MB |
| sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl (zhuzilin fork, GitHub release) | 28.7 MB |
| sources in /root/arl_env/src: slime 79aa41a8 (23M), Megatron-LM ae76c60e (112M), sglang e00930c5 (182M), apex 10417ace (23M), torch_memory_saver bdab8c55 (0.6M) | 0.34 GB |
| cargo registry for sglang/rust workspace (env_cache/cargo) | 0.83 GB |
In progress: `pip download --prefer-binary` of the full runtime set (resolution finished 12:23; downloading files;
torchvision, torchaudio, sglang 0.5.21 wheel done/under way). Then build tools, TE metapackage, transformer_engine_torch sdist
(file only), megatron-core 0.20.0 deps (best effort), nvidia-resiliency-ext, sgl-deep-gemm. Report: state/env/prefetch/report.txt.
Network at 12:28: turbo->PyPI 48 KB/s, huaweicloud 357 KB/s, ustc 10 KB/s (was 10.9 MB/s via turbo at 11:51) -> very unstable.
Disk: system 7.0G used / 24G free; data disk 12G used / 189G free.

## 12:36 decision agent: prefetch restarted on the BFSU mirror
- PyPI via turbo had dropped to ~17 KB/s. Direct domestic mirrors measured at 12:33 (single connection, 8 s): bfsu 6.1 MB/s, huaweicloud 5.5, tencent 4.5, tuna 4.4. See state/nettest4_123345.log.
- Restart command: `cd /root/autodl-tmp/arl/scripts/env && TURBO_ALL=0 INDEX=https://mirrors.bfsu.edu.cn/pypi/web/simple setsid nohup bash prefetch_autodl.sh all >/dev/null 2>&1 &` -> 10-11 MB/s at 12:39.
- For the GPU phase use PIP_INDEX_URL=https://mirrors.bfsu.edu.cn/pypi/web/simple as the fallback index (no turbo for PyPI).

## 13:13 New (cloned) GPU machine （克隆出的新实例）
- Checks: 2x RTX PRO 6000 (cc 12.0, 2 MiB used), nvcc 13.0 (cuda_13.0.r13.0), micromamba 2.10.0, env python 3.12.16.
  Stamps are in /root/autodl-tmp/arl/state/env/install/stamps (preflight micromamba env_create cuda_toolkit env_hooks pip_setup) — intact.
- Prefetch completed by the decision agent (BFSU mirror, 295 files 4.5G).
- 13:13 install job (FORCE=pip_setup to rewrite pip.conf for BFSU). torch 2.13.0+cu130, arch list includes sm_120, GPU matmul ok (40 s, offline).
  tms ok (16 s).
- sglang stage fix 1: sglang pins `cuda-tile==1.6.0rc5`, whose only distribution is an NVIDIA wheel-stub sdist (needs
  wheel_stub + pypi.nvidia.com). No sglang module imports cuda.tile (grep). Install now: sglang deps minus cuda-tile,
  then `pip install --no-build-isolation --no-deps -e python`. slime stage no longer re-resolves "sglang==0.5.21".
- sglang stage fix 2: offline cargo failed (aho-corasick) because env_cache/cargo/config.toml had been switched to the tuna
  mirror (prefetch rerun with TURBO_ALL=0) while the cache was filled from crates.io. Reset config to plain crates.io;
  `cargo metadata --offline --locked` ok. env_hooks now writes the crates.io config whenever prefetch cargo.done exists.
- sglang stage fix 3 (13:28): SGLang's setup.py builds every Rust crate with [package.metadata.sglang]; sglang-radix-tree
  (optional "rust" tree-core backend, registered via register_tree_core_backend, loaded only when selected) needs the `tch`
  crate, missing from the crate cache; fetching it via turbo ran at ~1 crate / 10 s. Build now restricted with
  SGLANG_BUILD_RUST_EXTS=grpc,multimodal,server. Do not select the rust tree-core backend in training configs.
- 13:37 apex built (~4.5 min) but the stage check imported fused_weight_gradient_mlp_cuda before torch (libc10.so not found). Check fixed (import torch first); apex stamped manually after a passing import; install resumed.
- Timings: sglang 191 s (Rust exts grpc/multimodal/server), transformer_engine 107 s, apex ~260 s.
- 13:39 megatron stage: nvidia-resiliency-ext==0.7.0 has no installable wheel for this host (BFSU and pypi.org list only up to 0.4.1 for cp312 / glibc 2.35; the docker base is Ubuntu 24.04). Megatron needs it (cached_metadata_filesystem_reader, used because slime sets ckpt_assume_constant_structure). Built from source: GitHub tag v0.7.0 (turbo clone) -> /root/arl_env/src/nvidia-resiliency-ext, pip install --no-deps with isolated build deps from BFSU; import ok (job nvrx-20261126-134103-15719, ~1 min). Install resumed 13:42.
- 13:43 install finished (all stages; asserts OK). Versions: torch 2.13.0+cu130, sglang 0.5.21 (editable e00930c5, 7 patches applied), sglang-kernel 0.4.7, flashinfer-python 0.6.18, TE 2.18.0, megatron-core 0.20.0+ae76c60 (2 patches), nccl 2.30.7, ray 2.60.1, transformers 5.12.1, flash-attn-4 4.0.0b19, apex built (sm_120), nvrx 0.7.0 (source). /root/arl_env 17G, system disk 13G free. Install wall time on GPU machine 13:13-13:44 (~31 min incl. 4 fixes).
- 13:44 verify_install.sh started (job verify-20261126-134430-17192).
- 13:45-13:50 verify (first run): imports ok; sgl_kernel common_ops has sm_120 cubins (also TE core lib: sm_120; flash_ops has no sm_120 = FA3 Hopper-only, unused);
  torch matmul, sgl_kernel rmsnorm, TE Linear, TE DotProductAttention fused + flash fwd/bwd all ok;
  Megatron tiny GPT (TE spec) fwd/bwd: attention-backend auto OK, fused OK, **flash FAIL** ("No dot product attention backend
  is available") -> use --attention-backend fused (or auto), not the examples' "flash".
  SGLang server: loaded Qwen3-4B-Instruct-2507, KV cache allocated, CUDA graph capture started, then hung on
  `cargo build ... sglang-radix-tree` (SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND defaults to "rust"; JIT build needs crates.io).
  Stopped my verify job with stop_job.sh (6 tagged processes, GPU memory released), set
  SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python in /root/arl_env/activate.sh, reran verify (--no-megatron-gpu) 13:50.
- cuDNN frontend warns "Multiple libcudart libraries found: libcudart.so.12 and .so.13. Using .12" — to check (set
  CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13 if it matters).
- 13:52 verify rerun (job verify-20261126-135011-19568) PASSED: imports ok, sgl_kernel sm_120 yes, GPU ops ok, slime import ok,
  SGLang server with Qwen3-4B-Instruct-2507: weights 1.8 s, CUDA graphs captured (prefill 10.6 s, decode 2.5 s), /generate
  "The capital of France is" -> " Paris. The capital of Germany is Berlin..." ; SGLang auto-selected attention_backend=flashinfer.
  (detokenizer "crashed with -15" lines are from verify's own SIGTERM teardown.)
- Added to /root/arl_env/activate.sh: SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python, CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13
  (cuDNN frontend had picked /usr/local/cuda-12.8's libcudart.so.12). With it: Megatron tiny GPT fused OK, auto OK (job megfused-20261126-135355-21101).
- Script sync: the machine copy of install_slime_autodl.sh has fixes 1-2 (cuda-tile, no sglang re-resolve) + apex check;
  the cloud copy (/home/claude/arl/work/env) is authoritative and additionally has: cargo config rule, SGLANG_BUILD_RUST_EXTS default,
  nvrx source fallback, the two activate.sh exports. Upload of the final bundle at 13:55 failed CRC (transcription); not needed
  for the current env (all stages stamped). Re-upload before any reinstall.

## 2026-11-26 arl_train 对脚本的修改（云端与机器 scripts/env 一致，md5 已核对）
- lib_arl.sh (ccc35cd7)：arl_is_protected_pid 对 AutoDL 服务只看 argv[0..1]（autopanel / autodl*agent）。原来对整条命令行匹配 *autodl*agent*，把 ray gcs_server（参数里有 /root/autodl-tmp 和 --metrics-agent-port）当成受保护进程，stop_ray/stop_job 杀不掉它，导致下一次 ray start 出现 session name 断言失败。tests/test_jobs.sh 32/32。
- retool_adapter.py (7c1ee63a，新增)：列表 prompt → user 文本，只套一层模板（不用 --apply-chat-template）；可选环境变量 RETOOL_TRACE_PATH 记录轨迹。
- retool_smoke.sh (2eb57e9c)：APPLY_CHAT_TEMPLATE 默认 0，GEN_MODULE=retool_adapter，PYTHONPATH 加 SELF_DIR，PROMPT_DATA/EVAL_DATA 默认改为 data/retool/... 实际路径。
- sft_smoke.sh (5ee478ad)：SFT_DATA 默认改为 data/retool/ReTool-SFT/ReTool-SFT.parquet。
- 注意：slime 的 --save-debug-rollout-data 会打开训练容错模式，要求存优化器和 RNG，和 --no-save-optim 不能一起用。
