#!/bin/bash
# The one environment of every 2026-12-31 cloze-path process (rt_check_0930 important 2 and 3, minor 2): the export
# check, the CPU pre-checks and the lm-eval CLI all start through this file, from an empty environment (env -i), so they
# see the same variables. Triton compiles into its own fresh cache, with full-fp32 dot products (TRITON_F32_DEFAULT and
# fla's FLA_TRIL_PRECISION); NVIDIA_TF32_OVERRIDE=0 turns TF32 off in cuBLAS and cuDNN for every model alike.
# usage: bash env_0900.sh 0|1|cpu COMMAND [ARGS...]
set -u
R=/root/autodl-tmp
G=${1:-}
case $G in 0|1) CVD=$G ;; cpu) CVD= ;; *) echo "refused: the first argument must be 0, 1 or cpu"; exit 2 ;; esac
shift
[ $# -ge 1 ] || { echo "refused: no command"; exit 2; }
mkdir -p "$R/tmp/triton_0900" || exit 2
exec env -i PATH=$R/envs/lm05b_eval/bin:/root/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  HOME=/root LANG=C.UTF-8 LC_ALL=C.UTF-8 TMPDIR=$R/tmp HF_HOME=$R/hf_home HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  HF_HUB_DISABLE_XET=1 USE_HUB_KERNELS=NO TRITON_F32_DEFAULT=ieee FLA_TRIL_PRECISION=ieee NVIDIA_TF32_OVERRIDE=0 \
  TRITON_CACHE_DIR=$R/tmp/triton_0900 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  CUDA_VISIBLE_DEVICES=$CVD "$@"
