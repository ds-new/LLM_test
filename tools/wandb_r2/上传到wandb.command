#!/bin/bash
# 双击运行：把路线 ② 的全部训练传到 wandb，并开实时转发。
cd "$(dirname "$0")/../.." && bash tools/wandb_r2/r2_wandb.sh
echo; echo "（可以关闭这个窗口；实时转发在后台继续）"
