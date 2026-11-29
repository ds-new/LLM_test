#!/bin/bash
# prefetch_autodl.sh -- GPU-less phase: download everything the install needs,
# install/compile NOTHING (decision D4). Resumable, idempotent, logs to disk.
#
#   setsid nohup bash prefetch_autodl.sh all > /dev/null 2>&1 &
#   parts: torch_resume | wheels | te_sdist | git | router | cargo | report | all
#   (all = wheels line and git line run in parallel; see $LOG_DIR)
#
# Results:
#   $WHEELS (/root/autodl-tmp/arl/env_cache/wheels)       wheels + selected sdists
#   /root/arl_env/src/{slime,Megatron-LM,torch_memory_saver,apex,sglang}   shallow clones
#   $CACHE/cargo                                           crates for sglang's Rust ext
#   $STATE/prefetch/{*.log,*.done,report.txt}
set -uo pipefail
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
ENV_ROOT=${ENV_ROOT:-/root/arl_env}
CACHE=${CACHE:-$ARL_ROOT/env_cache}
WHEELS=${WHEELS:-$CACHE/wheels}
STATE=${STATE:-$ARL_ROOT/state/env/prefetch}
LOG_DIR=$STATE
SRC=${SRC:-$ENV_ROOT/src}
PY=${PY:-$ENV_ROOT/mamba/envs/slime/bin/python}      # python 3.12, same as the target env
# TURBO_ALL=1: route everything (PyPI, GitHub, crates.io) through /etc/network_turbo.
# 11:51 measurement: turbo->files.pythonhosted.org 10.9 MB/s while huaweicloud gave 0 B in 10 s.
TURBO_ALL=${TURBO_ALL:-0}
if [ "$TURBO_ALL" = 1 ]; then
  INDEX=${INDEX:-https://pypi.org/simple}
else
  INDEX=${INDEX:-https://repo.huaweicloud.com/repository/pypi/simple}
fi
INDEX_HOST=$(echo "$INDEX" | sed -E 's#^https?://([^/]+)/.*#\1#')
USE_TURBO_GIT=${USE_TURBO_GIT:-1}
mkdir -p "$WHEELS" "$STATE" "$SRC" "$CACHE/tmp" "$CACHE/cargo"
export TMPDIR=$CACHE/tmp PIP_CACHE_DIR=$CACHE/pip PIP_DISABLE_PIP_VERSION_CHECK=1
if [ "$TURBO_ALL" = 1 ] && [ -f /etc/network_turbo ]; then
  source /etc/network_turbo >/dev/null 2>&1
  export http_proxy https_proxy HTTP_PROXY="${http_proxy:-}" HTTPS_PROXY="${https_proxy:-}"
else
  # PyPI mirror is reached directly; never through turbo.
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
fi

SLIME_COMMIT=79aa41a884ab0bf65222c94418f6357d3c31192b
SGLANG_COMMIT=e00930c5489053f26d86b179cee0d087f846acbb
MEGATRON_COMMIT=ae76c60e6c35d913867d6dd7bad0f30b128b54e7
TMS_COMMIT=bdab8c55f490a00a746ec34e301391617f5ca878
APEX_COMMIT=10417aceddd7d5d05d7cbf7b0fc2daad1105f8b4
ROUTER_WHEEL_URL=https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-9daabcd/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
pipdl() { "$PY" -m pip download --dest "$WHEELS" -i "$INDEX" --trusted-host "$INDEX_HOST" --timeout 120 --retries 10 "$@"; }

# Same pins as install_slime_autodl.sh (slime build_conda.sh constraints).
write_constraints() {
  cat > "$STATE/constraints.txt" <<'REQ'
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
  # One resolve for the whole runtime set = what the install stages will ask for.
  # slime requirements.txt @79aa41a8 inlined (the checkout may not exist yet).
  cat > "$STATE/runtime_reqs.txt" <<'REQ'
torch==2.13.0
torchvision==0.28.0
torchaudio==2.11.0
sglang==0.5.21
sglang-kernel==0.4.7
sgl-deep-gemm==0.2.0
flash-linear-attention==0.5.2
tilelang==0.1.12
numpy==2.3.5
scipy==1.18.1
pyarrow==25.0.1
kernels<0.15.0
accelerate
anthropic
blake3
blobfile
datasets
e2b
httpx[http2]
mcp[cli]
memray
numba
omegaconf
openai
openai-agents
pillow
pylatexenc
pyyaml
qwen_vl_utils
ray[default]
safetensors
sglang-router>=0.3.0
straw-queue>=0.1.5
sunabako>=0.1.2
tensorboard
transformers
wandb
xxhash
zstandard
jinja2
psutil
pytest
REQ
  # Build-time requirements (installs use --no-build-isolation or isolated builds of these).
  cat > "$STATE/build_reqs.txt" <<'REQ'
pip
setuptools>=80,<82
wheel
cmake
ninja
scikit-build-core
pybind11
packaging>=24.2
setuptools-rust
setuptools-scm
hatchling
flit-core
poetry-core
Cython
REQ
}


# Parallel ranged download (several TCP connections get a larger share of the
# 2.4 MB/s link that the model download also uses). Resumable: each part file
# is appended until it has its expected size. A pre-existing prefix (e.g. pip's
# half-downloaded torch) is kept and only the rest is fetched.
pget() {  # url out [parts] [sha256]
  local url=$1 out=$2 n=${3:-6} sha=${4:-} size have a b i len chunk pf got
  [ -s "$out" ] && [ -n "$sha" ] && echo "$sha  $out" | sha256sum -c --quiet - 2>/dev/null && { log "ok (cached) $(basename "$out")"; return 0; }
  size=$(curl -sIL --max-time 60 "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  [ -n "$size" ] && [ "$size" -gt 0 ] || { log "no content-length for $url"; return 1; }
  have=0; [ -f "$out.prefix" ] && have=$(stat -c %s "$out.prefix")
  [ "$have" -gt "$size" ] && { rm -f "$out.prefix"; have=0; }
  len=$(( size - have )); chunk=$(( (len + n - 1) / n ))
  log "pget $(basename "$out"): size=$size prefix=$have parts=$n"
  for ((i = 0; i < n; i++)); do
    a=$(( have + i * chunk )); b=$(( a + chunk - 1 )); [ $b -ge $size ] && b=$(( size - 1 ))
    [ $a -gt $b ] && continue
    (
      pf="$out.part$i"; touch "$pf"
      for t in $(seq 1 200); do
        got=$(stat -c %s "$pf"); [ $got -ge $(( b - a + 1 )) ] && exit 0
        curl -sfL --max-time 900 --speed-limit 1000 --speed-time 120 --range "$(( a + got ))-$b" "$url" >> "$pf" || sleep 10
      done
      exit 1
    ) &
  done
  wait
  : > "$out.tmp"; [ -f "$out.prefix" ] && cat "$out.prefix" >> "$out.tmp"
  for ((i = 0; i < n; i++)); do [ -f "$out.part$i" ] && cat "$out.part$i" >> "$out.tmp"; done
  [ "$(stat -c %s "$out.tmp")" = "$size" ] || { log "size mismatch for $(basename "$out")"; return 1; }
  if [ -n "$sha" ] && ! echo "$sha  $out.tmp" | sha256sum -c --quiet -; then log "sha256 mismatch $(basename "$out")"; rm -f "$out.tmp" "$out".part*; return 1; fi
  mv -f "$out.tmp" "$out"; rm -f "$out".part* "$out.prefix"; log "done $(basename "$out") ($size bytes)"
}

# Resolve a file on the simple index: prints "url sha256"
index_url() {  # project filename
  local href base
  href=$(curl -s --max-time 120 "$INDEX/$1/" | grep -o "href=\"[^\"]*$2[^\"]*\"" | head -1 | sed 's/^href="//; s/"$//')
  [ -n "$href" ] || return 1
  base=$(echo "$INDEX" | sed -E 's#^(https?://[^/]+).*#\1#')
  case "$href" in http*) ;; /*) href="$base$href" ;; ../*|*) href="$INDEX/$1/$href" ;; esac
  echo "${href%%#*} $(echo "$href" | grep -o 'sha256=[0-9a-f]*' | cut -d= -f2)"
}

part_torch_resume() {
  # torch: keep pip's half-downloaded prefix (379 MB of 527 MB), fetch the rest in parallel ranges.
  local name=torch-2.13.0-cp312-cp312-manylinux_2_28_x86_64.whl u sha part
  read -r u sha < <(index_url torch "$name") || { log "torch link not found on $INDEX"; return 1; }
  if [ ! -f "$WHEELS/$name.prefix" ] && [ ! -s "$WHEELS/$name" ]; then
    part=$(find "$CACHE/tmp" -name "$name" -size +100M 2>/dev/null | head -1)
    [ -n "$part" ] && { log "reusing partial download $part ($(stat -c %s "$part") bytes)"; cp "$part" "$WHEELS/$name.prefix"; }
  fi
  [ -s "$WHEELS/$name" ] && [ ! -f "$WHEELS/$name.prefix" ] && mv "$WHEELS/$name" "$WHEELS/$name.prefix"   # earlier curl -C - attempt
  pget "$u" "$WHEELS/$name" 8 "$sha" && touch "$STATE/torch_resume.done"
}

# Large pinned wheels fetched up front with pget so pip later finds them in --dest.
part_big() {
  local spec proj file u sha
  for spec in "sglang-kernel sglang_kernel-0.4.7-" "transformer-engine-cu13 transformer_engine_cu13-2.18.0-" \
              "nvidia-nccl-cu13 nvidia_nccl_cu13-2.30.7-" ; do
    proj=${spec%% *}; file=${spec#* }
    read -r u sha < <(index_url "$proj" "$file[^\"]*x86_64[^\"]*\.whl") || { log "not found: $file"; continue; }
    pget "$u" "$WHEELS/$(basename "$u")" 6 "$sha"
  done
  touch "$STATE/big.done"
}

part_wheels() {
  write_constraints
  # 1) runtime set, wheels preferred; small pure-python sdists are allowed
  #    (their metadata build is cheap). Heavy CUDA sdists are not in this list.
  log "pip download runtime set (prefer-binary) from $INDEX"
  for i in 1 2 3 4 5; do
    pipdl --prefer-binary -c "$STATE/constraints.txt" -r "$STATE/runtime_reqs.txt" && { touch "$STATE/wheels_runtime.done"; break; }
    log "runtime resolve/download attempt $i failed; retry in 60s"; sleep 60
  done
  # 2) build tools
  pipdl --prefer-binary -c "$STATE/constraints.txt" -r "$STATE/build_reqs.txt" && touch "$STATE/wheels_build.done"
  # 3) TE: core wheel + metapackage wheel without deps; torch-binding sdist fetched without building
  pipdl --no-deps --only-binary=:all: "transformer_engine_cu13==2.18.0" "transformer_engine==2.18.0" && touch "$STATE/wheels_te.done"
  part_te_sdist
  # 3b) Megatron-core's own dependencies (best effort; the commit is installed from source)
  pipdl --prefer-binary -c "$STATE/constraints.txt" "megatron-core==0.20.0" && touch "$STATE/wheels_megatron_deps.done" \
    || log "megatron-core==0.20.0 not resolvable on the mirror; its deps will come from the index in the GPU phase"
  # 4) singles that the install pins with --no-deps
  pipdl --no-deps --only-binary=:all: "nvidia-resiliency-ext==0.7.0" "sgl-deep-gemm==0.2.0" "sglang-kernel==0.4.7" "nvidia-nccl-cu13==2.30.7" \
    && touch "$STATE/wheels_singles.done"
}

# Download an sdist file from the simple index without running its build.
fetch_sdist() {  # project filename-prefix
  local proj=$1 pre=$2 href url
  href=$(curl -s --max-time 60 "$INDEX/$proj/" | grep -o "href=\"[^\"]*${pre}[^\"]*\.tar\.gz[^\"]*\"" | head -1 | sed 's/^href="//; s/"$//')
  [ -n "$href" ] || { log "sdist $pre not found under $INDEX/$proj/"; return 1; }
  case "$href" in http*) url=$href ;; /*) url="$(echo "$INDEX" | sed -E 's#^(https?://[^/]+).*#\1#')$href" ;; *) url="$INDEX/$proj/$href" ;; esac
  url=${url%%#*}
  local f="$WHEELS/$(basename "$url")"
  curl -fL -C - --retry 5 -o "$f" "$url" && log "fetched $(basename "$f")"
}
part_te_sdist() {
  fetch_sdist transformer-engine-torch transformer_engine_torch-2.18.0 && touch "$STATE/te_sdist.done"
}

# Resolve the whole set once with pip's dry-run report (fast-deps = metadata via
# HTTP range requests, no full wheel downloads), then fetch every file with pget.
part_plan() {
  local D=$CACHE/plan; mkdir -p "$D/tmp"
  STATE_SAVE=$STATE; write_constraints; cp "$STATE"/{constraints,runtime_reqs,build_reqs}.txt "$D/" 2>/dev/null
  local f
  for f in runtime build; do
    [ -s "$D/report_$f.json" ] && continue
    TMPDIR=$D/tmp "$PY" -m pip install --dry-run --ignore-installed --use-feature=fast-deps --prefer-binary \
      --report "$D/report_$f.json" -i "$INDEX" --trusted-host "$INDEX_HOST" --timeout 120 --retries 10 \
      -c "$D/constraints.txt" -r "$D/${f}_reqs.txt" > "$D/plan_$f.log" 2>&1 || { log "plan $f failed (see $D/plan_$f.log)"; return 1; }
  done
  python3 - "$D" > "$D/files.txt" <<'PY'
import json, sys, os
d = sys.argv[1]; seen = set()
for f in ("report_runtime.json", "report_build.json"):
    for it in json.load(open(os.path.join(d, f)))["install"]:
        di = it["download_info"]; url = di["url"]
        if url in seen: continue
        seen.add(url)
        sha = (di.get("archive_info", {}).get("hashes", {}) or {}).get("sha256", "")
        print(url, sha or "-", it["metadata"]["name"], it["metadata"]["version"])
PY
  log "plan: $(wc -l < "$D/files.txt") files"; touch "$STATE/plan.done"
}
part_fetchplan() {
  local D=$CACHE/plan url sha name ver n=0
  [ -s "$D/files.txt" ] || { log "no plan"; return 1; }
  while read -r url sha name ver; do
    local out="$WHEELS/$(basename "${url%%#*}" | sed "s/%2B/+/g")"
    [ "$sha" = - ] && sha=""
    if [ -s "$out" ] && { [ -z "$sha" ] || echo "$sha  $out" | sha256sum -c --quiet - 2>/dev/null; }; then continue; fi
    pget "${url%%#*}" "$out" 4 "$sha" &
    n=$((n + 1)); if [ $((n % 3)) = 0 ]; then wait; fi
  done < "$D/files.txt"
  wait
  local miss=0
  while read -r url sha name ver; do [ -s "$WHEELS/$(basename "${url%%#*}" | sed "s/%2B/+/g")" ] || { miss=$((miss+1)); log "missing $name $ver"; }; done < "$D/files.txt"
  log "fetchplan: missing=$miss"; [ $miss = 0 ] && touch "$STATE/fetchplan.done"
}

turbo() { if [ "$USE_TURBO_GIT" = 1 ] && [ -f /etc/network_turbo ]; then ( source /etc/network_turbo >/dev/null 2>&1; "$@" ); else "$@"; fi; }
git_fetch_commit() {  # url dir commit [recursive]
  local url=$1 dir=$2 commit=$3 rec=${4:-0}
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$commit" ]; then log "$dir already at $commit"; return 0; fi
  mkdir -p "$dir"; git -C "$dir" init -q
  git -C "$dir" remote remove origin 2>/dev/null; git -C "$dir" remote add origin "$url"
  local i
  for i in 1 2 3 4 5 6; do
    turbo git -C "$dir" -c http.lowSpeedLimit=500 -c http.lowSpeedTime=300 fetch --depth 1 origin "$commit" && break
    log "fetch $url attempt $i failed; retry in 60s"; sleep 60
  done
  git -C "$dir" checkout -q -f FETCH_HEAD || return 1
  if [ "$rec" = 1 ] && [ -f "$dir/.gitmodules" ]; then
    turbo git -C "$dir" submodule update --init --recursive --depth 1 || return 1
  fi
  [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ] && log "$dir @ $commit ($(du -sh "$dir" | cut -f1))"
}
part_git() {
  # smallest / most needed first; sglang last (a PyPI wheel is the fallback for it)
  git_fetch_commit https://github.com/THUDM/slime.git "$SRC/slime" "$SLIME_COMMIT" && echo "$SLIME_COMMIT" > "$SRC/slime/.arl_commit" && touch "$STATE/git_slime.done"
  git_fetch_commit https://github.com/zhuzilin/torch_memory_saver.git "$SRC/torch_memory_saver" "$TMS_COMMIT" && touch "$STATE/git_tms.done"
  git_fetch_commit https://github.com/NVIDIA/Megatron-LM.git "$SRC/Megatron-LM" "$MEGATRON_COMMIT" 1 && touch "$STATE/git_megatron.done"
  part_router
  git_fetch_commit https://github.com/NVIDIA/apex.git "$SRC/apex" "$APEX_COMMIT" 1 && touch "$STATE/git_apex.done"
  git_fetch_commit https://github.com/sgl-project/sglang.git "$SRC/sglang" "$SGLANG_COMMIT" && touch "$STATE/git_sglang.done"
  [ -f "$STATE/git_sglang.done" ] && part_cargo
}

part_router() {
  local f="$WHEELS/$(basename "$ROUTER_WHEEL_URL")" i
  [ -f "$STATE/router.done" ] && return 0
  for i in 1 2 3 4 5 6; do
    turbo curl -fL -C - --retry 3 --speed-limit 500 --speed-time 300 -o "$f" "$ROUTER_WHEEL_URL" && { touch "$STATE/router.done"; log "router wheel ok"; return 0; }
    log "router attempt $i failed; retry in 60s"; sleep 60
  done
  return 1
}

part_cargo() {
  # Pre-fetch crates for SGLang's Rust extension (tuna crates mirror, reachable directly).
  export CARGO_HOME=$CACHE/cargo
  if [ "$TURBO_ALL" = 1 ]; then printf '[net]\nretry = 10\n' > "$CARGO_HOME/config.toml"; else
  cat > "$CARGO_HOME/config.toml" <<'EOF'
[source.crates-io]
replace-with = "tuna-sparse"
[source.tuna-sparse]
registry = "sparse+https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/"
[net]
retry = 10
EOF
  fi
  # sglang/python/setup.py builds the Rust extensions of the ../rust workspace only.
  export PATH="$ENV_ROOT/mamba/envs/slime/bin:$PATH"   # cargo needs rustc on PATH
  local m="$SRC/sglang/rust/Cargo.toml" ok=1
  log "cargo fetch $m"
  cargo fetch --manifest-path "$m" || ok=0
  [ $ok = 1 ] && touch "$STATE/cargo.done"
}

part_report() {
  {
    echo "== prefetch report $(date '+%F %T')"
    echo "-- stamps: $(cd "$STATE" && ls *.done 2>/dev/null | tr '\n' ' ')"
    echo "-- wheels dir: $(ls "$WHEELS" | wc -l) files, $(du -sh "$WHEELS" | cut -f1)"
    ls -laS "$WHEELS" | awk 'NR>1 && $5>20000000 {printf "   %8.1f MB  %s\n", $5/1048576, $9}'
    echo "-- sdists (need building in the GPU phase):"; ls "$WHEELS" | grep -E '\.tar\.gz$|\.zip$' | sed 's/^/   /'
    echo "-- sources:"; for d in "$SRC"/*; do [ -d "$d/.git" ] && echo "   $(basename "$d") $(git -C "$d" rev-parse --short HEAD 2>/dev/null) $(du -sh "$d" | cut -f1)"; done
    echo "-- cargo cache: $(du -sh "$CACHE/cargo" 2>/dev/null | cut -f1)"
    echo "-- torch check: $(unzip -p "$WHEELS"/torch-2.13.0-*.whl 'torch-2.13.0.dist-info/METADATA' 2>/dev/null | grep -m3 -E 'cuda-toolkit|nvidia-cuda-runtime' | tr '\n' ' ')"
    echo "-- disk: $(df -h / "$ARL_ROOT" | tail -2 | awk '{print $6" avail "$4}' | tr '\n' ' ')"
  } | tee "$STATE/report.txt"
}

case "${1:-all}" in
  torch_resume) part_torch_resume ;;
  big) part_big ;;
  plan) part_plan ;;
  fetchplan) part_fetchplan ;;
  wheels_v2) part_torch_resume; part_big; part_plan && part_fetchplan; part_te_sdist
             pipdl --no-deps --only-binary=:all: "transformer_engine_cu13==2.18.0" "transformer_engine==2.18.0" "nvidia-resiliency-ext==0.7.0"; part_report ;;
  wheels) part_wheels ;;
  te_sdist) part_te_sdist ;;
  git) part_git ;;
  router) part_router ;;
  cargo) part_cargo ;;
  report) part_report ;;
  all)
    ( part_torch_resume; part_big; part_wheels; part_report ) > "$LOG_DIR/wheels_line.log" 2>&1 &
    ( part_git ) > "$LOG_DIR/git_line.log" 2>&1 &
    wait
    part_report > /dev/null
    log "prefetch all finished" >> "$LOG_DIR/wheels_line.log"
    ;;
  *) echo "unknown part $1"; exit 2 ;;
esac
