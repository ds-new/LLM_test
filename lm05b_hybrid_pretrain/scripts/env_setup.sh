#!/usr/bin/env bash
# Environment agent, once per instance: a venv on the data disk that reuses the image's torch / flash-attn / wandb,
# plus the packages lm05b needs on top (fla Gated DeltaNet / KDA kernels, transformers 5 for the Qwen3.5 export).
# Caches go to the data disk: the AutoDL system disk is 30 GB and usually nearly full.
#   bash scripts/env_setup.sh && source /root/autodl-tmp/lm05b_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=${ROOT:-/root/autodl-tmp}
VENV=${VENV:-$ROOT/envs/lm05b}
[ -x "$VENV/bin/python" ] || python -m venv --system-site-packages "$VENV"
"$VENV/bin/python" -m pip install --no-cache-dir -q "flash-linear-attention==${FLA_VERSION:-0.6.2}" einops pytest pyyaml
cat > "$ROOT/lm05b_env.sh" <<ENV
source $VENV/bin/activate
export PYTHONPATH=$(pwd)
export TRITON_CACHE_DIR=$ROOT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
export HF_HOME=$ROOT/hf_home
export MODELSCOPE_CACHE=$ROOT/cache/modelscope
export HF_ENDPOINT=\${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false
ENV
mkdir -p "$ROOT/cache/triton" "$ROOT/cache/inductor" "$ROOT/hf_home" "$ROOT/cache/modelscope" "$ROOT/logs"
source "$ROOT/lm05b_env.sh"
python - <<'PY'
import torch, transformers, fla, triton
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
print("transformers", transformers.__version__, "fla", fla.__version__, "triton", triton.__version__)
try:
    import flash_attn
    print("flash_attn", flash_attn.__version__)
except ImportError:
    print("flash_attn missing: attention falls back to FlexAttention")
PY
