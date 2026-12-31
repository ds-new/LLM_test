#!/usr/bin/env bash
# AutoDL 环境安装（verl 0.6.1 + vLLM 0.11.0，D2）。只在目标机由用户运行；本容器不执行安装/下载。
#
# 推荐方案 B（磁盘与风险最小）：在系统盘建一个 --system-site-packages venv 叠加层，
#   复用 base conda（/root/miniconda3）已装的 torch 2.8.0+cu128、verl 0.6.1、transformers、flash_attn、peft、ray；
#   只把 vllm==0.11.0 及其缺的依赖装进 venv；base 环境一字节不改，回滚 = rm -rf "$R2_VENV"。
#   方案对比与磁盘估计见 CHANGELOG_PHASE1_verl.md「D2」与 README_AUTODL.md「安装和数据」。
#
# 环境变量（都有默认值）：
#   R2_BASE_PYTHON  base 解释器（/root/miniconda3/bin/python）
#   R2_VENV         venv 位置（/root/r2-venv，系统盘；数据盘留给检查点）
#   R2_ENV_RECORD_DIR  pins/constraints/pip check 记录（/root/autodl-tmp/r2-env，随结果回传）
#   R2_VENV_MIN_FREE_GB  venv 所在盘最少空余（6）
#   R2_INSTALL_CLANG=1   缺 clang 时显式用 apt 安装（root；默认不装，只报错并给出命令）
#   R2_SKIP_CLANG_CHECK=1  只装 Python 依赖、跳过 clang 检查（L3 判分仍需要 clang，之后的 --cpu-check 会失败）
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/env${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-} == --cpu-check ]]; then
  : "${R2_SECRET_PATH:?由环境指定测试密钥来源}" "${R2_CACHE_DIR:?}"
  export R2_RUNTIME_DIR="${R2_RUNTIME_DIR:-$PWD/runtime}"   # 必须在 trusted 根内（rl/harness/runtime.py）
  python -m rl.autodl.cpu_check
  exit
fi
BASE_PY=${R2_BASE_PYTHON:-/root/miniconda3/bin/python}
VENV=${R2_VENV:-/root/r2-venv}
RECORD=${R2_ENV_RECORD_DIR:-/root/autodl-tmp/r2-env}
MIN_FREE_GB=${R2_VENV_MIN_FREE_GB:-6}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RECORD"

echo "== 0. clang（冻结 C 仿真 env/fidelity/native.py:72 需要）"
if command -v clang >/dev/null; then
  clang --version | head -1
elif [[ ${R2_INSTALL_CLANG:-0} == 1 ]]; then
  [[ $(id -u) == 0 ]] || { echo '安装 clang 需要 root' >&2; exit 1; }
  apt-get update && apt-get install -y --no-install-recommends clang
  clang --version | head -1
elif [[ ${R2_SKIP_CLANG_CHECK:-0} == 1 ]]; then
  echo '警告：缺 clang，已按 R2_SKIP_CLANG_CHECK=1 跳过；L3 判分与 --cpu-check 会失败' >&2
else
  echo '缺 clang。显式安装：R2_INSTALL_CLANG=1 bash rl/autodl/setup.sh（等价 apt-get install -y --no-install-recommends clang）；' >&2
  echo '或只装 Python 依赖：R2_SKIP_CLANG_CHECK=1 bash rl/autodl/setup.sh' >&2
  exit 1
fi

echo "== 1. 核对 base conda（不修改）"
"$BASE_PY" - <<'PY'
import importlib.metadata as m, importlib.util, sys
from packaging.version import Version
v = lambda p: m.version(p)
problems = []
if sys.version_info[:2] != (3, 12): problems.append(f'Python {sys.version.split()[0]} ≠ 3.12')
import torch
if Version(v('torch')).base_version != '2.8.0' or torch.version.cuda != '12.8':
    problems.append(f'torch {v("torch")} / CUDA {torch.version.cuda}；需要 2.8.0+cu128（vllm 0.11.0 锁 torch==2.8.0）')
if v('verl') != '0.6.1': problems.append(f'verl {v("verl")} ≠ 0.6.1')
if Version(v('numpy')) >= Version('2'): problems.append(f'numpy {v("numpy")}；verl 0.6.1 要求 <2')
if Version(v('transformers')) < Version('4.55.2'): problems.append(f'transformers {v("transformers")} < 4.55.2（vllm 0.11.0）')
if v('transformers') != '4.57.1':  # 裁决 R7：用 base 的 4.57.1，不降级/不升级
    problems.append(f'transformers {v("transformers")} ≠ 4.57.1（裁决 R7 要求沿用 base 4.57.1；版本不同需总控重新裁决）')
if importlib.util.find_spec('flash_attn') is None: problems.append('缺 flash_attn（verl actor 硬编码 flash_attention_2）')
try:  # v6.1（V95）：peft ≥0.21 下 verl 0.6.1 的 layered_summon 取不到 LoRA 张量（空 adapter）；已验证 0.17–0.20
    if not Version('0.17') <= Version(v('peft')) < Version('0.21'):
        problems.append(f'peft {v("peft")} 不在已验证范围 [0.17, 0.21)（≥0.21 时 LoRA 不同步到 vLLM、导出空 adapter）；pip install "peft==0.17.1"')
except m.PackageNotFoundError: problems.append('缺 peft')
for p in ('torch', 'verl', 'numpy', 'transformers', 'tokenizers', 'peft', 'ray', 'tensordict', 'flash_attn', 'pyarrow'):
    try: print(f'  base {p} {v(p)}')
    except m.PackageNotFoundError: print(f'  base {p} 未安装')
try: print('  base vllm', v('vllm'), '（base 已有 vllm，叠加层仍按 requirements 锁定 0.11.0）')
except m.PackageNotFoundError: print('  base vllm 未安装（预期）')
if problems:
    sys.exit('base 环境不符：\n  ' + '\n  '.join(problems))
PY

echo "== 2. 磁盘"
parent=$(dirname "$VENV"); mkdir -p "$parent"
free_gb=$(df -Pk "$parent" | awk 'NR==2{print int($4/1048576)}')
df -h / /root/autodl-tmp 2>/dev/null || true
if [[ ! -d $VENV ]] && (( free_gb < MIN_FREE_GB )); then
  echo "$parent 所在盘空余 ${free_gb}GB < ${MIN_FREE_GB}GB；设 R2_VENV 到其他盘" >&2; exit 1
fi

echo "== 3. venv 叠加层 $VENV"
[[ -x $VENV/bin/python ]] || "$BASE_PY" -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
# base 关键包按当前版本写成约束：pip 只能"使用"它们，不能在 venv 内升级/降级/重装。
"$BASE_PY" -m pip freeze --all > "$RECORD/base-freeze-$STAMP.txt"
python - "$RECORD/base-freeze-$STAMP.txt" "$RECORD/base-pins.txt" <<'PY'
import re, sys
keep = re.compile(r'^(torch|torchvision|torchaudio|triton|numpy|transformers|tokenizers|safetensors|flash[-_]attn|verl|peft|ray|'
                  r'tensordict|accelerate|datasets|pyarrow|huggingface[-_]hub|nvidia-[a-z0-9-]+)$', re.I)
pins = [line for line in open(sys.argv[1]).read().splitlines()
        if '==' in line and not line.startswith('-e') and keep.match(line.split('==')[0].strip())]
open(sys.argv[2], 'w').write('\n'.join(pins) + '\n')
print(f'  {len(pins)} 个 base 包写入 base-pins.txt')
PY
python -m pip install --no-cache-dir -c "$RECORD/base-pins.txt" -r rl/autodl/requirements.txt

echo "== 4. pip check（--system-site-packages 下 base 自带冲突也会列出：只对运行时包失败即停）"
set +e; python -m pip check > "$RECORD/pip-check-$STAMP.txt" 2>&1; set -e
python - "$RECORD/pip-check-$STAMP.txt" <<'PY'
import re, sys
runtime = {'vllm','verl','torch','torchvision','torchaudio','triton','transformers','tokenizers','peft','ray','tensordict',
           'flash-attn','flash_attn','xformers','numpy','accelerate','datasets','pyarrow','numba','xgrammar','safetensors',
           'compressed-tensors','outlines-core','outlines_core','jsonschema','hydra-core','omegaconf'}
lines = [l for l in open(sys.argv[1]).read().splitlines() if l.strip() and not l.startswith('No broken')]
fatal = [l for l in lines if re.split(r'\s', l.strip())[0].lower().replace('_','-') in {r.replace('_','-') for r in runtime}]
for l in lines: print(('  致命 ' if l in fatal else '  容忍 ') + l)
if fatal: sys.exit('运行时依赖冲突，停止')
print('  运行时包无冲突' + ('（其余为 base 自带包如 sglang 的冲突，未使用）' if lines else ''))
PY

echo "== 5. 版本与接口探测（venv）"
python - <<'PY'
import importlib.metadata as m, inspect, os, sys
import torch, vllm, verl
from packaging.version import Version
for p in ('vllm','verl','torch','transformers','peft','numpy','xformers','flash_attn','ray','tensordict','pyarrow'):
    try: print(' ', p, m.version(p))
    except m.PackageNotFoundError: sys.exit(f'缺 {p}')
# F6：modelscope 只用于第 3 步下载模型（base 清单里没有它），不是运行时依赖：缺失只提示。
try: print('  modelscope', m.version('modelscope'))
except m.PackageNotFoundError: print('  modelscope 未安装（可选）：第 3 步改用 hf-mirror，或 pip install --no-cache-dir modelscope')
assert m.version('vllm') == '0.11.0' and verl.__version__ == '0.6.1'
assert Version(m.version('numpy')) < Version('2')
# 裁决 R7：transformers 必须仍是 base 的 4.57.1（未被 venv 重装），且满足已安装 vllm 0.11.0 元数据声明的范围；冲突即停。
import transformers
from packaging.requirements import Requirement
assert m.version('transformers') == '4.57.1', f'transformers {m.version("transformers")} ≠ 4.57.1'
assert os.path.realpath(transformers.__file__).startswith(os.path.realpath(sys.base_prefix)), 'transformers 必须来自 base（未被 venv 重装）'
declared = [Requirement(r) for r in (m.requires('vllm') or []) if Requirement(r).name.lower() in ('transformers', 'tokenizers')]
for req in declared:
    if req.marker is not None and not req.marker.evaluate({'extra': ''}):
        continue
    installed = m.version(req.name)
    assert req.specifier.contains(installed, prereleases=True), f'vllm 0.11.0 声明 {req}，已安装 {req.name} {installed}：冲突，停止'
    print(f'  vllm 声明 {req} ← 已安装 {installed}：满足')
assert any(r.name.lower() == 'transformers' for r in declared), 'vllm 元数据里找不到 transformers 声明，需人工核对'
# R6：numpy<2 兼容模块在本环境生效（冻结代码用 np.trapezoid）
sys.path.insert(0, os.getcwd())
from rl.harness import numpy_compat
import numpy
assert hasattr(numpy, 'trapezoid'), 'numpy 兼容别名未生效'
print('  numpy', numpy.__version__, 'trapezoid 别名' if numpy_compat.INSTALLED_ALIAS else '原生 trapezoid')
assert os.path.realpath(torch.__file__).startswith(os.path.realpath(sys.base_prefix)), 'torch 必须来自 base（未被 venv 重装）'
import vllm._C  # noqa: F401  编译扩展与 torch ABI 匹配
import flash_attn  # noqa: F401
from verl.utils.vllm import TensorLoRARequest, VLLMHijack  # verl LoRA→vLLM 张量同步所用的 vllm.lora 接口
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout  # noqa: F401
from verl.workers.reward_manager.batch import BatchRewardManager
assert 'extra_infos=extras' in inspect.getsource(BatchRewardManager), 'batch reward API changed'
print('  CUDA', torch.version.cuda, 'GPU', torch.cuda.device_count())
PY

echo "== 6. 配置键存在性（V5）、global_steps 行为探测（D3/O4）与 LoRA 取数探测（V95）（CPU）"
python -m rl.autodl.config_check --probe-keys --probe-step-patch --probe-lora-collect
python -m rl.autodl.hardware
nvidia-smi topo -m || true

echo "== 7. 记录 constraints（随结果回传）"
python -m pip freeze --all > "$RECORD/constraints-$STAMP.txt"
cp "$RECORD/constraints-$STAMP.txt" "$RECORD/constraints.txt"
du -sh "$VENV" 2>/dev/null || true
printf '%s\n' "venv: source $VENV/bin/activate ；记录目录 $RECORD" \
  '安装探测通过不等于 GPU 上 LoRA 同步通过；先执行 run_condition.sh --check 和冒烟。'
