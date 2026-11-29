#!/bin/bash
# install_slime_autodl.sh -- staged, idempotent, no-docker install of slime
# (micromamba + CUDA 13.0 toolchain + torch 2.13 cu130 + SGLang v0.5.21 +
# Megatron ae76c60e + TE 2.18) for an AutoDL RTX PRO 6000 Blackwell (sm_120).
#
# Derived from slime@79aa41a8 build_conda.sh; differences are documented in
# INSTALL_PLAN.md. Never kills processes, never touches the base conda env.
#
# Layout (decision D2): environment on the system disk, caches/logs on the data disk.
#   ENV_ROOT  (/root/arl_env)            micromamba, env prefix, sources, build trees
#   CACHE_ROOT(/root/autodl-tmp/arl/env_cache)  pip cache, TMPDIR, cargo, wheels (purged at the end)
#   STATE     (/root/autodl-tmp/arl/state/env/install)  logs, stamps, status.json
#
# Usage (detached, via run_job.sh):
#   bash run_job.sh -n install -- bash install_slime_autodl.sh
#   cat $STATE/status.json ; tail $STATE/logs/<stage>.log
# Controls (env vars):
#   ONLY="s1 s2"     run only these stages      SKIP="s1 s2"  skip these stages
#   FORCE="s1"       redo stages even if stamped
#   PLAN_ONLY=1      print the plan and exit
#   INSTALL_APEX=1   (default 1) build apex (gradient-accumulation fusion)
#   TORCH_ARCH=12.0  arch list for source builds (TORCH_CUDA_ARCH_LIST)
#   PIP_INDEX_URL    PyPI index (default: pypi.org, reached through turbo)
#   GLOBAL_TURBO=1   source /etc/network_turbo once for the whole run (default 1)
#   USE_TURBO=auto|0|1   source /etc/network_turbo for GitHub / pytorch.org / anaconda.org fetches
set -uo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
SELF_DIR="$(dirname "$SELF")"
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
ENV_ROOT=${ENV_ROOT:-/root/arl_env}
CACHE_ROOT=${CACHE_ROOT:-$ARL_ROOT/env_cache}
STATE=${STATE:-$ARL_ROOT/state/env/install}
MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$ENV_ROOT/mamba}
PREFIX=${PREFIX:-$MAMBA_ROOT_PREFIX/envs/slime}
SRC=${SRC:-$ENV_ROOT/src}
SLIME_DIR=${SLIME_DIR:-$SRC/slime}
SGLANG_DIR=$SRC/sglang
MEGATRON_DIR=$SRC/Megatron-LM
SLIME_TARBALL=${SLIME_TARBALL:-$ARL_ROOT/scripts/env/slime-79aa41a8.tar.gz}

# --- pins (from slime@79aa41a8 build_conda.sh / docker/Dockerfile) ---------
SLIME_COMMIT=79aa41a884ab0bf65222c94418f6357d3c31192b
SGLANG_VERSION=v0.5.21
SGLANG_COMMIT=e00930c5489053f26d86b179cee0d087f846acbb
MEGATRON_COMMIT=ae76c60e6c35d913867d6dd7bad0f30b128b54e7
PATCH_VERSION=v0.5.21
TMS_COMMIT=bdab8c55f490a00a746ec34e301391617f5ca878
APEX_COMMIT=10417aceddd7d5d05d7cbf7b0fc2daad1105f8b4
TRANSFORMER_ENGINE_VERSION=2.18.0
SLIME_NCCL_VERSION=2.30.7
ROUTER_WHEEL_URL=https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-9daabcd/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl

TORCH_ARCH=${TORCH_ARCH:-12.0}
INSTALL_APEX=${INSTALL_APEX:-1}
USE_TURBO=${USE_TURBO:-auto}
# Probe 2026-11-26: without acceleration github/pypi.org/pytorch.org/anaconda.org/
# crates.io all time out and aliyun answers 403; with /etc/network_turbo every
# source answers in <3 s. So by default the whole install runs under turbo
# (GLOBAL_TURBO=1) against the official indexes.
# 11:30 update (decision D4): turbo collapsed to ~25 KB/s; huaweicloud PyPI mirror
# (~1.8 MB/s) is the only usable index, and all wheels are pre-fetched by
# prefetch_autodl.sh into $WHEELS, so installs are offline-first.
GLOBAL_TURBO=${GLOBAL_TURBO:-0}
PIP_INDEX_URL=${PIP_INDEX_URL:-https://repo.huaweicloud.com/repository/pypi/simple}
WHEELS=${WHEELS:-$ARL_ROOT/env_cache/wheels}
OFFLINE_FIRST=${OFFLINE_FIRST:-1}
SGLANG_MODE=${SGLANG_MODE:-auto}   # auto: source if the clone exists, else the PyPI wheel + patches into site-packages
PIP_EXTRA_INDEX=${PIP_EXTRA_INDEX:-}
CONDA_FORGE=${CONDA_FORGE:-conda-forge}
CUDA_CONDA_SPEC=${CUDA_CONDA_SPEC:-"cuda-nvcc=13.0.* cuda-libraries-dev=13.0.* cuda-nvtx-dev=13.0.* cuda-cudart-dev=13.0.*"}

STAGES=(preflight micromamba env_create cuda_toolkit env_hooks pip_setup torch sgl_wheels
        sources tms sglang sglang_extras transformer_engine apex megatron slime pins patches
        asserts cleanup)

mkdir -p "$STATE/logs" "$STATE/stamps" "$CACHE_ROOT"/{pip,tmp,xdg,cargo,wheels} "$ENV_ROOT" "$SRC"
MAIN_LOG="$STATE/install_main.log"
say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$MAIN_LOG"; }

status_json() {  # stage status note
  local now; now=$(date -u +%FT%TZ)
  printf '{"stage":"%s","status":"%s","note":"%s","updated":"%s","pid":%s,"done":"%s","sys_disk_avail_gb":%s,"data_disk_avail_gb":%s}\n' \
    "$1" "$2" "${3//\"/\'}" "$now" "$$" "$(ls "$STATE/stamps" 2>/dev/null | tr '\n' ' ')" \
    "$(df -BG --output=avail / | tail -1 | tr -dc 0-9)" "$(df -BG --output=avail "$ARL_ROOT" | tail -1 | tr -dc 0-9)" \
    > "$STATE/status.json.tmp" && mv -f "$STATE/status.json.tmp" "$STATE/status.json"
}

# ------------------------------------------------------------------ helpers
turbo_on() {
  case "$USE_TURBO" in
    0) return 1 ;;
    1) return 0 ;;
    *) [ -f /etc/network_turbo ] ;;
  esac
}
# Run a command with AutoDL academic acceleration (GitHub/HF/pytorch.org/...).
with_turbo() {
  if turbo_on; then
    ( source /etc/network_turbo >/dev/null 2>&1; "$@" )
  else
    "$@"
  fi
}
retry() {  # retry N cmd...
  local n=$1 i; shift
  for ((i = 1; i <= n; i++)); do
    "$@" && return 0
    echo "retry $i/$n failed: $*" >&2
    sleep $((i * 10))
  done
  return 1
}
# Shallow fetch of one commit into DIR (idempotent; keeps local patches if
# HEAD is already the wanted commit).
git_fetch_commit() {  # url dir commit [recursive]
  local url=$1 dir=$2 commit=$3 rec=${4:-0}
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$commit" ]; then
    echo "$dir already at $commit"; return 0
  fi
  mkdir -p "$dir"
  git -C "$dir" init -q
  git -C "$dir" remote remove origin 2>/dev/null || true
  git -C "$dir" remote add origin "$url"
  retry 3 with_turbo git -C "$dir" -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=120 fetch --depth 1 origin "$commit" || return 1
  git -C "$dir" checkout -q -f FETCH_HEAD || return 1
  if [ "$rec" = 1 ] && [ -f "$dir/.gitmodules" ]; then
    retry 3 with_turbo git -C "$dir" submodule update --init --recursive --depth 1 || return 1
  fi
  [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ]
}

mm() { "$ENV_ROOT/bin/micromamba" -r "$MAMBA_ROOT_PREFIX" "$@"; }

cpu_quota() {
  local q p n
  n=$(nproc)
  if { read -r q p < /sys/fs/cgroup/cpu.max; } 2>/dev/null && [ "$q" != max ]; then
    n=$(( q / p )); [ "$n" -ge 1 ] || n=1
  fi
  echo "$n"
}
mem_limit_gb() {
  local m
  m=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
  if [ "$m" = max ] || [ -z "$m" ]; then m=$(awk '/MemTotal/{print $2*1024}' /proc/meminfo); fi
  echo $(( m / 1024 / 1024 / 1024 ))
}
NCPU=$(cpu_quota)
MEMGB=$(mem_limit_gb)
# ~4 GB per nvcc job for heavy CUDA TUs; leave headroom.
MAX_JOBS=${MAX_JOBS:-$(( NCPU < MEMGB / 4 ? NCPU : MEMGB / 4 ))}
[ "$MAX_JOBS" -ge 1 ] || MAX_JOBS=1

# Environment for every stage after env_create.
activate() {
  export CONDA_PREFIX="$PREFIX"
  export PATH="$PREFIX/bin:$ENV_ROOT/bin:$PATH"
  export CUDA_HOME="$PREFIX"
  export PIP_CACHE_DIR="$CACHE_ROOT/pip"
  export PIP_CONFIG_FILE="$ENV_ROOT/pip.conf"
  export PIP_CONSTRAINT="$PREFIX/slime-constraints.txt"
  export PIP_DISABLE_PIP_VERSION_CHECK=1
  export TMPDIR="$CACHE_ROOT/tmp"
  export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
  export CARGO_HOME="$CACHE_ROOT/cargo"
  [ -f "$ARL_ROOT/state/env/prefetch/cargo.done" ] && export CARGO_NET_OFFLINE=true
  export MAX_JOBS CMAKE_BUILD_PARALLEL_LEVEL=$MAX_JOBS
  export TORCH_CUDA_ARCH_LIST="$TORCH_ARCH"
  export NVTE_CUDA_ARCHS="${NVTE_CUDA_ARCHS:-${TORCH_ARCH//./}}"
  export SLIME_CUDA_COMPAT=0   # driver 595 >= 580: never use compat libs
  local sp="$PREFIX/lib/python3.12/site-packages"
  export LD_LIBRARY_PATH="$sp/nvidia/nccl/lib:$sp/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export CPATH="$PREFIX/include:$PREFIX/include/cccl:$sp/nvidia/nccl/include:$sp/nvidia/cudnn/include${CPATH:+:$CPATH}"
  export PYTHONNOUSERSITE=1
}

need_gb() {  # need_gb <path> <GB>: stop if the stage estimate exceeds 70% of free space
  local avail
  avail=$(df -BG --output=avail "$1" | tail -1 | tr -dc 0-9)
  if [ $(( $2 * 10 )) -gt $(( avail * 7 )) ]; then
    echo "DISK: stage needs ~${2}G on $1 but only ${avail}G free (70% rule)"; return 1
  fi
}

# Offline first: local wheel cache only; fall back to the index (+ local cache) on failure.
pipi() {
  if [ "$OFFLINE_FIRST" = 1 ] && [ -d "$WHEELS" ]; then
    python -m pip install --no-index --find-links "$WHEELS" "$@" && return 0
    echo "pipi: offline install failed, retrying with index $PIP_INDEX_URL (+ $WHEELS)"
  fi
  python -m pip install --find-links "$WHEELS" "$@"
}
sglang_from_source() {
  case "$SGLANG_MODE" in
    source) return 0 ;; wheel) return 1 ;;
    *) [ -d "$SGLANG_DIR/.git" ] && [ "$(git -C "$SGLANG_DIR" rev-parse HEAD 2>/dev/null)" = "$SGLANG_COMMIT" ] ;;
  esac
}

# ------------------------------------------------------------------ stages
st_preflight() {
  echo "ncpu(quota)=$NCPU mem_limit_gb=$MEMGB MAX_JOBS=$MAX_JOBS TORCH_ARCH=$TORCH_ARCH"
  nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.total --format=csv
  for t in git curl patch gcc g++ make tar bzip2; do command -v $t || { echo "missing tool $t"; return 1; }; done
  gcc --version | head -1
  df -h / "$ARL_ROOT"
  need_gb / 18 || return 1
  need_gb "$ARL_ROOT" 15 || return 1
  local drv; drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  [ "${drv%%.*}" -ge 580 ] || { echo "driver $drv < 580: CUDA 13 needs compat libs (not handled)"; return 1; }
}

st_micromamba() {
  mkdir -p "$ENV_ROOT/bin"
  if [ -x "$ENV_ROOT/bin/micromamba" ] && "$ENV_ROOT/bin/micromamba" --version; then return 0; fi
  local tmp="$CACHE_ROOT/tmp/micromamba.bin"
  if retry 2 with_turbo curl -fL --max-time 600 -o "$tmp" \
       https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64; then
    :
  else
    echo "github failed; trying micro.mamba.pm (tar.bz2)"
    retry 2 with_turbo curl -fL --max-time 600 -o "$tmp.tar.bz2" https://micro.mamba.pm/api/micromamba/linux-64/latest || return 1
    tar -xjf "$tmp.tar.bz2" -C "$CACHE_ROOT/tmp" bin/micromamba && mv "$CACHE_ROOT/tmp/bin/micromamba" "$tmp"
  fi
  install -m 755 "$tmp" "$ENV_ROOT/bin/micromamba"
  "$ENV_ROOT/bin/micromamba" --version
}

st_env_create() {
  # Own rc file: no ~/.condarc, no 'nodefaults', mirror channel only.
  cat > "$MAMBA_ROOT_PREFIX.condarc" <<EOF
channels: []
channel_priority: strict
EOF
  mkdir -p "$MAMBA_ROOT_PREFIX"
  if [ -x "$PREFIX/bin/python" ]; then "$PREFIX/bin/python" --version; return 0; fi
  retry 2 mm create -y -p "$PREFIX" --rc-file "$MAMBA_ROOT_PREFIX.condarc" --override-channels \
    -c "$CONDA_FORGE" python=3.12 pip || return 1
  "$PREFIX/bin/python" --version
}

st_cuda_toolkit() {
  need_gb / 6 || return 1
  # conda-forge (mirror) carries the CUDA 13.0 packages; fall back to the
  # NVIDIA label channel used by build_conda.sh via turbo if the mirror lacks them.
  # shellcheck disable=SC2086
  if ! retry 2 mm install -y -p "$PREFIX" --rc-file "$MAMBA_ROOT_PREFIX.condarc" --override-channels \
        -c "$CONDA_FORGE" $CUDA_CONDA_SPEC rust elfutils; then
    echo "mirror install failed; trying nvidia label channel through turbo"
    with_turbo mm install -y -p "$PREFIX" --rc-file "$MAMBA_ROOT_PREFIX.condarc" --override-channels \
      -c nvidia/label/cuda-13.0.3 -c nvidia -c conda-forge \
      cuda-nvcc=13.0.88 cuda-libraries-dev=13.0.3 cuda-nvtx-dev=13.0.85 rust elfutils || return 1
  fi
  "$PREFIX/bin/nvcc" --version | tail -2
  "$PREFIX/bin/nvcc" --version | grep -q "release 13.0" || { echo "nvcc is not 13.0"; return 1; }
  "$PREFIX/bin/rustc" --version; "$PREFIX/bin/cargo" --version
}

st_env_hooks() {
  # Conventional toolkit layout (as build_conda.sh does).
  [ -e "$PREFIX/lib64" ] || ln -s lib "$PREFIX/lib64"
  local h n
  for h in "$PREFIX/targets/x86_64-linux/include/"*; do
    [ -e "$h" ] || continue
    n=$(basename "$h")
    [ -e "$PREFIX/include/$n" ] || ln -s "../targets/x86_64-linux/include/$n" "$PREFIX/include/$n"
  done
  # Cargo: crates.io via a mirror (sglang builds a Rust extension).
  mkdir -p "$CACHE_ROOT/cargo"
  if [ "$GLOBAL_TURBO" = 1 ] || [ -f "$ARL_ROOT/state/env/prefetch/cargo.done" ]; then
    # crates.io source: must match the source the prefetch cache was filled from (registry key)
    printf '[net]\nretry = 5\n' > "$CACHE_ROOT/cargo/config.toml"
  else
    cat > "$CACHE_ROOT/cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = "tuna-sparse"
[source.tuna-sparse]
registry = "sparse+https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/"
[net]
retry = 5
EOF
  fi
  # activate.sh used by verify/run scripts (no micromamba shell hook needed).
  cat > "$ENV_ROOT/activate.sh" <<EOF
# source $ENV_ROOT/activate.sh   -- slime environment (generated by install_slime_autodl.sh)
export CONDA_PREFIX="$PREFIX"
export PATH="$PREFIX/bin:\$PATH"
export CUDA_HOME="$PREFIX"
export SLIME_CUDA_COMPAT=0
_sp="$PREFIX/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="\$_sp/nvidia/nccl/lib:\$_sp/nvidia/cudnn/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export CPATH="$PREFIX/include:$PREFIX/include/cccl:\$_sp/nvidia/nccl/include:\$_sp/nvidia/cudnn/include\${CPATH:+:\$CPATH}"
unset _sp
export PYTHONNOUSERSITE=1
export SLIME_DIR="$SLIME_DIR" MEGATRON_DIR="$MEGATRON_DIR" SGLANG_DIR="$SGLANG_DIR"
export PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR\${PYTHONPATH:+:\$PYTHONPATH}"
# keep big caches off the 30G system disk
export XDG_CACHE_HOME="$ARL_ROOT/cache/xdg" TRITON_CACHE_DIR="$ARL_ROOT/cache/triton" TORCH_EXTENSIONS_DIR="$ARL_ROOT/cache/torch_ext"
export FLASHINFER_WORKSPACE_BASE="$ARL_ROOT/cache/flashinfer" TMPDIR="$ARL_ROOT/cache/tmp"
mkdir -p "\$XDG_CACHE_HOME" "\$TRITON_CACHE_DIR" "\$TORCH_EXTENSIONS_DIR" "\$FLASHINFER_WORKSPACE_BASE" "\$TMPDIR"
export WANDB_MODE=disabled
# SGLang's default unified radix "rust" tree core is JIT-built with cargo at first server start and needs the
# tch crate, which is not in the offline crate cache -> use the Python tree core (SGLang's own fallback).
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
# AutoDL images also expose /usr/local/cuda-12.8 (libcudart.so.12); make cuDNN frontend use the CUDA 13 runtime.
export CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13
EOF
  echo "wrote $ENV_ROOT/activate.sh"
}

st_pip_setup() {
  local host; host=$(echo "$PIP_INDEX_URL" | sed -E 's#^https?://([^/]+)/.*#\1#')
  cat > "$ENV_ROOT/pip.conf" <<EOF
[global]
index-url = $PIP_INDEX_URL
${PIP_EXTRA_INDEX:+extra-index-url = $PIP_EXTRA_INDEX}
trusted-host = $host
timeout = 120
retries = 8
EOF
  cat > "$PREFIX/slime-constraints.txt" <<'REQ'
torch==2.13.0
torchvision==0.28.0
torchaudio==2.11.0
cuda-python==13.4.1
cuda-bindings==13.4.3
sglang-kernel==0.4.7
sgl-deep-gemm==0.2.0
flash-attn-4==4.0.0b19
tilelang==0.1.12
numpy==2.3.5
scipy==1.18.1
pyarrow==25.0.1
kernels<0.15.0
setuptools<82
REQ
  pipi "pip>=25" && pipi cmake ninja wheel scikit-build-core "setuptools>=80.0.0" pybind11 "packaging>=24.2"
}

torch_ok() {
  python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())
assert torch.__version__.split("+")[0] == "2.13.0"
assert torch.version.cuda == "13.0", torch.version.cuda
assert "sm_120" in torch.cuda.get_arch_list()
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16); y = x @ x
torch.cuda.synchronize(); print("gpu matmul ok", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY
}

st_torch() {
  need_gb / 8 || return 1
  # 1) PyPI mirror: PyPI's default torch wheel is the CUDA 13.0 build since 2.11.
  if pipi torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 && torch_ok; then return 0; fi
  echo "mirror torch is not cu130 (or failed); fetching cu130 wheels from download.pytorch.org via turbo"
  python -m pip uninstall -y torch torchvision torchaudio
  local wd="$CACHE_ROOT/wheels/torch"; mkdir -p "$wd"
  retry 3 with_turbo python -m pip download --no-deps -d "$wd" --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.13.0+cu130 torchvision==0.28.0+cu130 torchaudio==2.11.0+cu130 || return 1
  pipi "$wd"/torch-2.13.0*.whl "$wd"/torchvision-*.whl "$wd"/torchaudio-*.whl && torch_ok
}

st_sgl_wheels() {
  pipi --no-deps sglang-kernel==0.4.7 sgl-deep-gemm==0.2.0 || return 1
  python - <<'PY'
import importlib.metadata as m, glob, os
for p in ("sglang-kernel", "sgl-deep-gemm"):
    print(p, m.version(p))
PY
}

st_sources() {
  need_gb / 3 || return 1
  # slime: prefer the uploaded tarball (exact commit 79aa41a8), else GitHub.
  if [ ! -f "$SLIME_DIR/.arl_commit" ]; then
    if [ -f "$SLIME_TARBALL" ]; then
      mkdir -p "$SLIME_DIR" && tar -xzf "$SLIME_TARBALL" -C "$SLIME_DIR" && echo "$SLIME_COMMIT" > "$SLIME_DIR/.arl_commit"
    else
      git_fetch_commit https://github.com/THUDM/slime.git "$SLIME_DIR" "$SLIME_COMMIT" && echo "$SLIME_COMMIT" > "$SLIME_DIR/.arl_commit"
    fi || return 1
  fi
  if [ "$SGLANG_MODE" != wheel ]; then
    git_fetch_commit https://github.com/sgl-project/sglang.git "$SGLANG_DIR" "$SGLANG_COMMIT" \
      || { [ "$SGLANG_MODE" = source ] && return 1; echo "sglang clone failed: will use the PyPI wheel"; }
  fi
  git_fetch_commit https://github.com/NVIDIA/Megatron-LM.git "$MEGATRON_DIR" "$MEGATRON_COMMIT" 1 || return 1
  git_fetch_commit https://github.com/zhuzilin/torch_memory_saver.git "$SRC/torch_memory_saver" "$TMS_COMMIT" || return 1
  if [ "$INSTALL_APEX" = 1 ]; then
    git_fetch_commit https://github.com/NVIDIA/apex.git "$SRC/apex" "$APEX_COMMIT" 1 || return 1
  fi
  mkdir -p "$WHEELS"
  local w="$WHEELS/$(basename "$ROUTER_WHEEL_URL")"
  [ -s "$w" ] || retry 2 with_turbo curl -fL --max-time 900 -o "$w" "$ROUTER_WHEEL_URL" \
    || { rm -f "$w"; echo "WARN: router fork wheel not fetched; pins stage keeps PyPI sglang-router"; }
  du -sh "$SRC"/* 2>/dev/null
}

st_tms() {
  TMS_CUDA_MAJOR=$(python -c 'import torch; print(torch.version.cuda.split(".")[0])')
  export TMS_CUDA_MAJOR
  pipi -v --no-build-isolation --no-cache-dir "$SRC/torch_memory_saver" || return 1
  python - <<'PY'
import os, glob, torch_memory_saver
sp = os.path.dirname(os.path.dirname(torch_memory_saver.__file__))
libs = glob.glob(os.path.join(sp, "torch_memory_saver_hook_mode_preload*.so"))
print("preload libs:", libs)
assert libs, "torch_memory_saver preload hook .so missing"
PY
}

st_sglang() {
  need_gb / 6 || return 1
  # Rust extension may need protoc (prost/tonic build scripts).
  if grep -rqsE "tonic_build|prost_build|tonic-build|prost-build" "$SGLANG_DIR"/python "$SGLANG_DIR"/sgl-router 2>/dev/null \
     && ! command -v protoc >/dev/null; then
    mm install -y -p "$PREFIX" --rc-file "$MAMBA_ROOT_PREFIX.condarc" --override-channels -c "$CONDA_FORGE" libprotobuf || true
  fi
  if sglang_from_source; then
    # pyproject build-requires torch==2.13.0 + setuptools-rust/scm: build in the env
    # (no isolation) so the installed torch is reused; shallow clone has no tags,
    # so pin the version setuptools-scm reports.
    pipi "setuptools-rust>=1.11" "setuptools-scm>=8.0" || return 1
    # sglang's deps minus cuda-tile: its only distribution is an NVIDIA wheel-stub sdist
    # (needs pypi.nvidia.com at build time) and no sglang module imports it (grep, e00930c5).
    python - "$SGLANG_DIR/python/pyproject.toml" > "$CACHE_ROOT/sglang_deps.txt" <<'PY'
import sys, tomllib
deps = tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"]
print("\n".join(d for d in deps if not d.replace("_", "-").lower().startswith("cuda-tile")))
PY
    pipi -r "$CACHE_ROOT/sglang_deps.txt" || return 1
    # Rust exts: grpc, multimodal, server. The optional "rust" tree-core backend (sglang-radix-tree)
    # needs the tch crate (not in the prefetched crate cache) and is not the default; skip it.
    (cd "$SGLANG_DIR" && SGLANG_BUILD_RUST_EXTS=${SGLANG_BUILD_RUST_EXTS:-grpc,multimodal,server} \
       SETUPTOOLS_SCM_PRETEND_VERSION=0.5.21 pipi --no-build-isolation --no-deps -e python) || return 1
  else
    echo "SGLANG_MODE: installing sglang==0.5.21 wheel (patches go into site-packages)"
    pipi "sglang==0.5.21" || return 1
  fi
  python -c "import sglang, importlib.metadata as m; print('sglang', m.version('sglang'))"
}

st_sglang_extras() {
  pipi flash-linear-attention==0.5.2 tilelang==0.1.12
  # Skipped on purpose (see INSTALL_PLAN.md): mooncake (PD disaggregation only),
  # flash-attn-3 (Hopper sm_90 only).
}

st_transformer_engine() {
  need_gb / 4 || return 1
  python -m pip uninstall -y transformer-engine transformer-engine-cu12 transformer-engine-cu13 transformer-engine-torch
  NVTE_WITH_NCCL_EP=0 pipi -v --no-build-isolation "transformer_engine[pytorch,core_cu13]==${TRANSFORMER_ENGINE_VERSION}" || return 1
  python -c "import transformer_engine.pytorch as te, importlib.metadata as m; print('TE', m.version('transformer-engine'))"
}

st_apex() {
  if [ "$INSTALL_APEX" != 1 ]; then echo "INSTALL_APEX=0: skipped"; return 0; fi
  NVCC_APPEND_FLAGS="--threads 2" pipi -v --disable-pip-version-check --no-cache-dir --no-build-isolation \
    --config-settings "--build-option=--cpp_ext --cuda_ext --parallel ${MAX_JOBS}" "$SRC/apex" || return 1
  python -c "import torch, fused_weight_gradient_mlp_cuda; print('apex fused_weight_gradient_mlp_cuda ok')"
}

st_megatron() {
  (cd "$MEGATRON_DIR" && pipi -e . --no-build-isolation) || return 1
  # 0.7.0 has no wheel usable on Ubuntu 22.04/cp312 (mirrors list <=0.4.1): build the v0.7.0 tag from source.
  if ! python -c "import importlib.metadata as m; assert m.version('nvidia-resiliency-ext')=='0.7.0'" 2>/dev/null; then
    pipi --no-deps nvidia-resiliency-ext==0.7.0 || {
      [ -d "$SRC/nvidia-resiliency-ext" ] || (cd "$SRC" && with_turbo git clone --depth 1 --branch v0.7.0 https://github.com/NVIDIA/nvidia-resiliency-ext.git) || return 1
      (cd "$SRC/nvidia-resiliency-ext" && POETRY_DYNAMIC_VERSIONING_BYPASS=0.7.0 python -m pip install --no-deps --find-links "$WHEELS" .) || return 1
    }
  fi
  PYTHONPATH="$MEGATRON_DIR" python -c "from megatron.core import parallel_state; import megatron.training; print('megatron ok')"
}

st_slime() {
  # no "sglang==0.5.21" here (build_conda.sh has it): re-resolving sglang would pull the cuda-tile stub again
  (cd "$SLIME_DIR" && pipi -r requirements.txt && pipi -e . --no-deps) || return 1
  # Skipped on purpose: int4_qat kernel (INT4 QAT export only; import is guarded).
}

st_pins() {
  pipi "numpy==2.3.5" "scipy==1.18.1" "pyarrow==25.0.1" "kernels<0.15.0" || return 1
  local w="$WHEELS/$(basename "$ROUTER_WHEEL_URL")"
  if [ -s "$w" ]; then
    pipi --no-deps --force-reinstall "$w" || return 1
  else
    echo "WARN: zhuzilin router fork wheel missing; using PyPI sglang-router (only wandb_utils checks the fork)"
  fi
  pipi --no-deps "nvidia-nccl-cu13==${SLIME_NCCL_VERSION}" || return 1
  python -c "import sglang_router; print('sglang_router', sglang_router.__version__)"
}

st_patches() {
  local pd="$SLIME_DIR/docker/patch/$PATCH_VERSION" p
  [ -d "$pd" ] || { echo "missing $pd"; return 1; }
  # Same list as docker/Dockerfile (build_conda.sh applies the first five).
  # Source mode: apply in the clone. Wheel mode: apply only the python/sglang/* hunks
  # to site-packages (-p2 strips a/python/; all sglang patches are Python-only).
  local ga=(git apply)
  if sglang_from_source; then
    cd "$SGLANG_DIR" || return 1
  else
    cd "$(python -c 'import sglang,os;print(os.path.dirname(os.path.dirname(sglang.__file__)))')" || return 1
    ga=(git apply -p2 --include='sglang/*')
  fi
  for p in sglang.patch sglang-top_p.patch sglang-release_hicache.patch sglang-pull_weights.patch \
           sglang-deterministic.patch sglang-radio_layerscale.patch sglang-nemotron-multi-image.patch; do
    [ -f "$pd/$p" ] || { [ "$p" = sglang.patch ] && return 1; continue; }
    if "${ga[@]}" --check "$pd/$p" 2>/dev/null; then "${ga[@]}" "$pd/$p" && echo "applied $p" || return 1
    elif "${ga[@]}" --reverse --check "$pd/$p" 2>/dev/null; then echo "$p already applied"
    else echo "$p does not apply cleanly"; "${ga[@]}" --check -v "$pd/$p"; return 1; fi
  done
  cd "$MEGATRON_DIR" || return 1
  for p in megatron.patch megatron-sglang-aligned.patch; do
    [ -f "$pd/$p" ] || { [ "$p" = megatron.patch ] && return 1; continue; }
    if git apply --reverse --check "$pd/$p" 2>/dev/null; then echo "$p already applied"; continue; fi
    git update-index --refresh >/dev/null || true
    git apply --3way "$pd/$p" || { echo "$p failed"; return 1; }
    if git grep -n '^<<<<<<< ' -- . ; then echo "$p left conflicts"; return 1; fi
    echo "applied $p"
  done
}

st_asserts() {
  cd "$SLIME_DIR" || return 1
  PYTHONPATH="$MEGATRON_DIR:$SLIME_DIR" python - <<'PY'
from importlib.metadata import version
import ctypes
import torch, torchvision, torchaudio, pyarrow
import sglang, sgl_kernel
import transformer_engine.pytorch
from megatron.core import parallel_state
import megatron.training.arguments
import torch_memory_saver, ray, sglang_router
import slime
from slime.utils.arguments import parse_args  # noqa
assert torch.__version__.split("+")[0] == "2.13.0"
assert torch.version.cuda == "13.0"
assert "sm_120" in torch.cuda.get_arch_list()
n = ctypes.c_int(); assert ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(n)) == 0
print("nccl", n.value); assert n.value == 23007
checks = {"sglang": "0.5.21", "numpy": "2.3.5", "scipy": "1.18.1", "tilelang": "0.1.12",
          "transformer-engine": "2.18.0", "flash-linear-attention": "0.5.2", "cuda-python": "13.4.1"}
for k, v in checks.items():
    print(k, version(k)); assert version(k) == v, (k, version(k))
for k in ("sglang-kernel", "sgl-deep-gemm", "megatron-core", "flash-attn-4", "flashinfer-python", "ray", "transformers"):
    try: print(k, version(k))
    except Exception as e: print(k, "MISSING", e)
assert version("megatron-core").split("+")[0] == "0.20.0"
assert hasattr(torch.ops.torchvision, "nms")
print("ASSERTS OK")
PY
}

st_cleanup() {
  du -sh "$CACHE_ROOT"/* 2>/dev/null
  python -m pip cache purge || true
  rm -rf "$CACHE_ROOT/tmp"/* "$CACHE_ROOT/wheels/torch" "$CACHE_ROOT/xdg"/*
  mm clean -a -y || true
  find "$SRC/apex" -name build -maxdepth 1 -type d -exec rm -rf {} + 2>/dev/null || true
  du -sh "$ENV_ROOT" "$PREFIX" "$SRC"/* "$CACHE_ROOT" 2>/dev/null
  df -h / "$ARL_ROOT"
}

# ------------------------------------------------------------------ driver
in_list() { local x=$1; shift; for y in $*; do [ "$x" = "$y" ] && return 0; done; return 1; }

if [ "${PLAN_ONLY:-0}" = 1 ]; then
  for s in "${STAGES[@]}"; do
    flag=run
    [ -f "$STATE/stamps/$s.done" ] && flag=done
    [ -n "${ONLY:-}" ] && ! in_list "$s" "${ONLY:-}" && flag=not-selected
    in_list "$s" "${SKIP:-}" && flag=skip
    in_list "$s" "${FORCE:-}" && flag=force
    echo "$s: $flag"
  done
  echo "ENV_ROOT=$ENV_ROOT PREFIX=$PREFIX CACHE_ROOT=$CACHE_ROOT STATE=$STATE MAX_JOBS=$MAX_JOBS PIP_INDEX_URL=$PIP_INDEX_URL"
  exit 0
fi

if [ "$GLOBAL_TURBO" = 1 ] && [ -f /etc/network_turbo ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo >/dev/null 2>&1
  export http_proxy https_proxy HTTP_PROXY="${http_proxy:-}" HTTPS_PROXY="${https_proxy:-}"
  export no_proxy="localhost,127.0.0.1" NO_PROXY="localhost,127.0.0.1"
  say "GLOBAL_TURBO: proxy enabled for this install run"
fi
say "=== install start pid=$$ ENV_ROOT=$ENV_ROOT MAX_JOBS=$MAX_JOBS TORCH_ARCH=$TORCH_ARCH"
for s in "${STAGES[@]}"; do
  if [ -n "${ONLY:-}" ] && ! in_list "$s" "$ONLY"; then continue; fi
  if in_list "$s" "${SKIP:-}"; then say "skip $s (SKIP)"; continue; fi
  if [ -f "$STATE/stamps/$s.done" ] && ! in_list "$s" "${FORCE:-}"; then say "skip $s (stamped)"; continue; fi
  log="$STATE/logs/$s.log"
  say "--> $s (log $log)"
  status_json "$s" running ""
  t0=$(date +%s)
  (
    set -o pipefail
    [ "$s" = preflight ] || [ "$s" = micromamba ] || [ "$s" = env_create ] || activate
    "st_$s"
  ) >> "$log" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  if [ $rc -ne 0 ]; then
    say "FAILED $s rc=$rc after ${dt}s; last lines:"
    tail -25 "$log" | tee -a "$MAIN_LOG"
    status_json "$s" failed "rc=$rc after ${dt}s; see $log"
    exit $rc
  fi
  echo "$(date -u +%FT%TZ) ${dt}s" > "$STATE/stamps/$s.done"
  say "<-- $s ok (${dt}s) sys_avail=$(df -BG --output=avail / | tail -1 | tr -d ' ') data_avail=$(df -BG --output=avail "$ARL_ROOT" | tail -1 | tr -d ' ')"
  status_json "$s" ok "${dt}s"
done
status_json all succeeded ""
say "=== install finished"
