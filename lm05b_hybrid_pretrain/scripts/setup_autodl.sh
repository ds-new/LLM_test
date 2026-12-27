#!/usr/bin/env bash
# One-time environment setup on an AutoDL A800 instance.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f /etc/network_turbo ] && source /etc/network_turbo || true   # AutoDL academic acceleration, if present
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
python -c "import torch; v=tuple(int(x) for x in torch.__version__.split('.')[:2]); assert v>=(2,5), torch.__version__; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
pip install -r requirements.txt
pip install flash-attn --no-build-isolation || echo "[setup] flash-attn not installed: attention falls back to FlexAttention"
python -c "import fla; print('fla', getattr(fla, '__version__', '?'))"
python -m pytest -q tests                                    # CPU + GPU checks (GPU tests run when CUDA is visible)
python -m lm05b.tools.bench --model configs/model/main_hybrid.yaml --micro_bsz 8 --steps 10   # tok/s, MFU, memory
