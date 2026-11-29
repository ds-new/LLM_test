#!/bin/bash
# machine_probe.sh -- first thing to run on the AutoDL instance (read-only).
# Prints ONE JSON object on stdout (and writes it to $OUT if set); progress
# messages go to stderr. Changes nothing on the machine except $OUT.
#
#   bash machine_probe.sh > /root/autodl-tmp/arl/state/probe.json 2> /root/autodl-tmp/arl/state/probe.err
#   PROBE_TIMEOUT=8 PROBE_NET=0 bash machine_probe.sh     # skip network probes
#
# Network probes: each URL is fetched (small request, --max-time PROBE_TIMEOUT)
# directly and, if /etc/network_turbo exists, again inside a subshell that
# sourced it. Nothing is downloaded beyond a few KB.
set -u
PROBE_TIMEOUT=${PROBE_TIMEOUT:-10}
PROBE_NET=${PROBE_NET:-1}
DATA_DISK=${DATA_DISK:-/root/autodl-tmp}
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}

js() {  # json string
  local s=${1-}
  s=${s//\\/\\\\}; s=${s//\"/\\\"}; s=${s//$'\n'/\\n}; s=${s//$'\r'/}; s=${s//$'\t'/\\t}
  s=$(printf '%s' "$s" | tr -d '\000-\010\013\014\016-\037')
  printf '"%s"' "$s"
}
jn() { [[ "${1-}" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] && printf '%s' "$1" || printf 'null'; }
jb() { [ "${1-}" = 1 ] && printf true || printf false; }
have() { command -v "$1" >/dev/null 2>&1; }
run() { timeout 20 "$@" 2>&1; }
say() { echo "[probe] $*" >&2; }

J=()   # top-level "key":value fragments
add() { J+=("$(js "$1"):$2"); }

# ---------------------------------------------------------------- basics
say "basics"
add hostname "$(js "$(hostname 2>/dev/null)")"
add time_utc "$(js "$(date -u +%Y-%m-%dT%H:%M:%SZ)")"
add kernel "$(js "$(uname -r)")"
add arch "$(js "$(uname -m)")"
add os_release "$(js "$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}")")"
add user "$(js "$(id -un 2>/dev/null)")"
add in_container "$(jb "$( [ -f /.dockerenv ] || grep -qa -E 'docker|containerd|kubepods' /proc/1/cgroup 2>/dev/null && echo 1)")"
add pid1 "$(js "$(tr '\0' ' ' < /proc/1/cmdline 2>/dev/null | cut -c1-200)")"
add systemd "$(jb "$( [ -d /run/systemd/system ] && echo 1)")"
add shutdown_cmd "$(js "$(command -v shutdown 2>/dev/null; ls -l "$(command -v shutdown 2>/dev/null)" 2>/dev/null)")"

# ---------------------------------------------------------------- GPU
say "gpu"
GPUS="[]"
if have nvidia-smi; then
  q=$(run nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,driver_version,compute_cap,pcie.link.gen.max,pcie.link.width.max,power.limit,persistence_mode,mig.mode.current --format=csv,noheader,nounits)
  items=()
  while IFS=, read -r idx name uuid mt mu drv cc pg pw pl pm mig; do
    [ -n "$idx" ] || continue
    items+=("{\"index\":$(jn "${idx// /}"),\"name\":$(js "$(echo $name)"),\"uuid\":$(js "$(echo $uuid)"),\"mem_total_mib\":$(jn "${mt// /}"),\"mem_used_mib\":$(jn "${mu// /}"),\"driver\":$(js "$(echo $drv)"),\"compute_cap\":$(js "$(echo $cc)"),\"pcie_gen\":$(js "$(echo $pg)"),\"pcie_width\":$(js "$(echo $pw)"),\"power_limit_w\":$(js "$(echo $pl)"),\"persistence\":$(js "$(echo $pm)"),\"mig\":$(js "$(echo $mig)")}")
  done <<< "$q"
  GPUS="[$(IFS=,; echo "${items[*]}")]"
  add gpu_count "$(jn "${#items[@]}")"
  add gpus "$GPUS"
  add nvidia_smi_header "$(js "$(run nvidia-smi | head -4 | tail -2)")"
  add cuda_version_driver "$(js "$(run nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | head -1)")"
  add gpu_topology "$(js "$(run nvidia-smi topo -m)")"
  add nvlink_refs "$(jn "$(run nvidia-smi topo -m | grep -o 'NV[0-9][0-9]*' | wc -l)")"
  add gpu_processes "$(js "$(run nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)")"
  add cuda_visible_devices "$(js "${CUDA_VISIBLE_DEVICES-<unset>}")"
else
  add gpu_count 0
  add gpus "[]"
  add nvidia_smi_error "$(js "nvidia-smi not found")"
fi
add nvidia_driver_libs "$(js "$(ls /usr/lib/x86_64-linux-gnu/libcuda.so* 2>/dev/null | tr '\n' ' ')")"

# ---------------------------------------------------------------- CPU / memory / limits
say "cpu/mem"
add nproc "$(jn "$(nproc 2>/dev/null)")"
add nproc_all "$(jn "$(nproc --all 2>/dev/null)")"
add cpu_model "$(js "$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')")"
add cgroup_cpu_max "$(js "$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)")"
add mem_total_kb "$(jn "$(awk '/MemTotal/{print $2}' /proc/meminfo)")"
add mem_available_kb "$(jn "$(awk '/MemAvailable/{print $2}' /proc/meminfo)")"
add swap_total_kb "$(jn "$(awk '/SwapTotal/{print $2}' /proc/meminfo)")"
cg_mem=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
add cgroup_memory_max "$(js "$cg_mem")"
add cgroup_memory_current "$(js "$(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null)")"
add ulimit_n "$(js "$(ulimit -n)")"
add ulimit_l_memlock "$(js "$(ulimit -l)")"
add ulimit_u "$(js "$(ulimit -u)")"
add ulimit_s "$(js "$(ulimit -s)")"
add pids_max "$(js "$(cat /sys/fs/cgroup/pids.max 2>/dev/null)")"

# ---------------------------------------------------------------- disks
say "disks"
DISKS=()
for p in / /root "$DATA_DISK" /root/autodl-fs /root/autodl-pub /tmp /dev/shm "$ARL_ROOT"; do
  [ -e "$p" ] || { DISKS+=("{\"path\":$(js "$p"),\"exists\":false}"); continue; }
  read -r fs size used avail pct mnt < <(df -kP "$p" 2>/dev/null | tail -1)
  DISKS+=("{\"path\":$(js "$p"),\"exists\":true,\"fs\":$(js "$fs"),\"size_kb\":$(jn "$size"),\"used_kb\":$(jn "$used"),\"avail_kb\":$(jn "$avail"),\"use_pct\":$(js "$pct"),\"mount\":$(js "$mnt"),\"writable\":$(jb "$( [ -w "$p" ] && echo 1)")}")
done
add disks "[$(IFS=,; echo "${DISKS[*]}")]"
add mounts "$(js "$(grep -E ' (/|/root[^ ]*|/dev/shm|/tmp) ' /proc/mounts | cut -c1-200)")"
add data_disk_listing "$(js "$(ls -la "$DATA_DISK" 2>/dev/null | head -50)")"
add arl_root_listing "$(js "$(ls -la "$ARL_ROOT" 2>/dev/null | head -50)")"
add root_listing "$(js "$(ls -la /root 2>/dev/null | head -60)")"
add home_cache_du "$(js "$(du -sh /root/.cache 2>/dev/null)")"

# ---------------------------------------------------------------- software
say "software"
add docker "$(js "$(command -v docker 2>/dev/null) $(docker --version 2>/dev/null) socket=$( [ -S /var/run/docker.sock ] && echo yes || echo no)")"
for t in git curl wget patch gcc g++ make cmake ninja python3 python pip pip3 conda micromamba mamba nvcc ldconfig dpkg-deb tar bzip2 zstd setsid flock jq rsync tmux screen unzip; do
  add "tool_$t" "$(js "$(command -v $t 2>/dev/null)")"
done
add gcc_version "$(js "$(gcc --version 2>/dev/null | head -1)")"
add glibc "$(js "$(ldd --version 2>/dev/null | head -1)")"
add git_version "$(js "$(git --version 2>/dev/null)")"
add python3_version "$(js "$(python3 --version 2>&1)")"
add which_python_all "$(js "$(which -a python python3 2>/dev/null | tr '\n' ' ')")"
add conda_info "$(js "$(have conda && run conda info 2>/dev/null | head -30)")"
add conda_envs "$(js "$(have conda && run conda env list 2>/dev/null)")"
add conda_dirs "$(js "$(ls -d /root/miniconda3 /root/anaconda3 /opt/conda /usr/local/miniconda3 2>/dev/null | tr '\n' ' ')")"
add condarc "$(js "$(cat /root/.condarc 2>/dev/null)")"
add usr_local_cuda "$(js "$(ls -ld /usr/local/cuda* 2>/dev/null; cat /usr/local/cuda/version.json 2>/dev/null | head -5; /usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -2)")"
add pip_config "$(js "$(pip config list 2>/dev/null; cat /etc/pip.conf /root/.pip/pip.conf /root/.config/pip/pip.conf 2>/dev/null)")"
add sys_torch "$(js "$(timeout 60 python3 -c 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list() if torch.cuda.is_available() else "")' 2>&1 | tail -1)")"
add network_turbo_file "$(js "$(ls -l /etc/network_turbo 2>/dev/null; cat /etc/network_turbo 2>/dev/null | sed -E 's#(://)[^:@/]+:[^@/]+@#\1***:***@#g' | head -10)")"
add proxy_env "$(js "$(env | grep -i '_proxy=' | sed -E 's#(://)[^:@/]+:[^@/]+@#\1***:***@#g')")"
add resolv_conf "$(js "$(grep -v '^#' /etc/resolv.conf 2>/dev/null)")"

# ---------------------------------------------------------------- processes / ports
say "processes"
add processes_top "$(js "$(ps -eo pid,ppid,pgid,user,etimes,pcpu,rss,args --sort=-rss 2>/dev/null | head -40 | cut -c1-220)")"
add jupyter_processes "$(js "$(ps -eo pid,pgid,args 2>/dev/null | grep -i jupyter | grep -v grep | cut -c1-220)")"
add ray_processes "$(js "$(ps -eo pid,pgid,args 2>/dev/null | grep -E 'raylet|gcs_server|ray::' | grep -v grep | cut -c1-200)")"
add python_processes "$(js "$(ps -eo pid,pgid,args 2>/dev/null | grep -E '[p]ython' | cut -c1-200 | head -30)")"
add listening_ports "$(js "$( (ss -ltnp 2>/dev/null || netstat -ltnp 2>/dev/null) | head -60)")"
add crontab "$(js "$(crontab -l 2>/dev/null)")"

# ---------------------------------------------------------------- network
NET=()
probe_url() {  # name url
  local name=$1 url=$2 r_direct r_turbo
  r_direct=$(curl -sS -o /dev/null -L --max-time "$PROBE_TIMEOUT" -r 0-2047 \
    -w '%{http_code} %{time_total} %{speed_download}' "$url" 2>/dev/null || echo "000 - -")
  r_turbo='"n/a"'
  if [ -f /etc/network_turbo ]; then
    r_turbo=$( ( source /etc/network_turbo >/dev/null 2>&1
      curl -sS -o /dev/null -L --max-time "$PROBE_TIMEOUT" -r 0-2047 \
        -w '%{http_code} %{time_total} %{speed_download}' "$url" 2>/dev/null || echo "000 - -" ) )
    r_turbo=$(js "$r_turbo")
  fi
  NET+=("{\"name\":$(js "$name"),\"url\":$(js "$url"),\"direct\":$(js "$r_direct"),\"turbo\":$r_turbo}")
  say "net $name direct=[$r_direct] turbo=[$r_turbo]"
}
if [ "$PROBE_NET" = 1 ] && have curl; then
  say "network (each probe <= ${PROBE_TIMEOUT}s, direct and with network_turbo)"
  # GitHub (source clones, release wheel)
  probe_url github_repo        "https://github.com/THUDM/slime"
  probe_url github_git_smart   "https://github.com/sgl-project/sglang.git/info/refs?service=git-upload-pack"
  probe_url github_release     "https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-9daabcd/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl"
  probe_url github_raw         "https://raw.githubusercontent.com/THUDM/slime/main/README.md"
  probe_url micromamba_gh      "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64"
  probe_url micromamba_api     "https://micro.mamba.pm/api/micromamba/linux-64/latest"
  # PyPI and mirrors
  probe_url pypi_org           "https://pypi.org/simple/pip/"
  probe_url pypi_files         "https://files.pythonhosted.org/"
  probe_url pypi_aliyun        "https://mirrors.aliyun.com/pypi/simple/pip/"
  probe_url pypi_tuna          "https://pypi.tuna.tsinghua.edu.cn/simple/pip/"
  probe_url pypi_ustc          "https://mirrors.ustc.edu.cn/pypi/simple/pip/"
  probe_url pypi_tencent       "https://mirrors.cloud.tencent.com/pypi/simple/pip/"
  probe_url pypi_aliyun_sglang_kernel "https://mirrors.aliyun.com/pypi/simple/sglang-kernel/"
  probe_url pypi_tuna_sglang_kernel   "https://pypi.tuna.tsinghua.edu.cn/simple/sglang-kernel/"
  probe_url pypi_aliyun_torch  "https://mirrors.aliyun.com/pypi/simple/torch/"
  # PyTorch cu130 wheels
  probe_url pytorch_cu130      "https://download.pytorch.org/whl/cu130/torch/"
  probe_url sjtu_pytorch_cu130 "https://mirror.sjtu.edu.cn/pytorch-wheels/cu130/"
  probe_url aliyun_pytorch_cu130 "https://mirrors.aliyun.com/pytorch-wheels/cu130/"
  # conda
  probe_url conda_forge        "https://conda.anaconda.org/conda-forge/noarch/repodata.json"
  probe_url conda_nvidia       "https://conda.anaconda.org/nvidia/label/cuda-13.0.3/linux-64/repodata.json"
  probe_url tuna_conda_forge   "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json"
  probe_url aliyun_conda_forge "https://mirrors.aliyun.com/anaconda/cloud/conda-forge/noarch/repodata.json"
  probe_url ustc_conda_forge   "https://mirrors.ustc.edu.cn/anaconda/cloud/conda-forge/noarch/repodata.json"
  # NVIDIA
  probe_url nvidia_download    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/"
  # Rust crates (sglang's Rust extension)
  probe_url crates_index       "https://index.crates.io/config.json"
  probe_url crates_static      "https://static.crates.io/"
  probe_url rsproxy_index      "https://rsproxy.cn/index/config.json"
  probe_url ustc_crates_index  "https://mirrors.ustc.edu.cn/crates.io-index/config.json"
  probe_url tuna_crates_index  "https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/config.json"
  # models / data
  probe_url modelscope         "https://www.modelscope.cn/api/v1/models/Qwen/Qwen3-4B-Instruct-2507"
  probe_url huggingface        "https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507"
  probe_url hf_mirror          "https://hf-mirror.com/api/models/Qwen/Qwen3-4B-Instruct-2507"
fi
add network "[$(IFS=,; echo "${NET[*]}")]"
add network_note "$(js "fields: http_code time_total_s speed_bytes_per_s; 000 = unreachable/timeout; 206/200/30x = reachable")"

# ---------------------------------------------------------------- output
OUTJSON="{$(IFS=,; echo "${J[*]}")}"
if [ -n "${OUT:-}" ]; then printf '%s\n' "$OUTJSON" > "$OUT"; fi
printf '%s\n' "$OUTJSON"
if have python3; then
  printf '%s' "$OUTJSON" | python3 -I -c 'import json,sys; json.load(sys.stdin)' 2>/dev/null \
    && say "JSON ok" || say "WARNING: JSON did not parse"
fi
