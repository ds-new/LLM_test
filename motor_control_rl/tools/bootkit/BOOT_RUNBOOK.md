# 开机后操作手册（2026-12-16 定稿；决策智能体）

工具包解到 `/root/autodl-tmp/r2-kit/`。全部脚本只读（两个打包脚本只在 /root/autodl-tmp 下新建 tar.gz）。
盲法：RL 检查点的探测只用 `probe_view.py --rl` 与 `robust_rows.py` 读（只含 L3 列）；不 cat 这些探测目录的 progress.log / probe.log；不读 C-lo 的回答。

## 第一步（不用 GPU，约 10 分钟）
```
K=/root/autodl-tmp/r2-kit
bash $K/r2_diag.sh sys; bash $K/r2_diag.sh guard; bash $K/r2_diag.sh queue      # 关机原因、队列各项结局
bash $K/r2_diag.sh arm; bash $K/r2_diag.sh probe; bash $K/r2_diag.sh wandb       # A/B 臂产物（只看自身奖励与 L3）
python3 $K/ledger_view.py /root/autodl-tmp/r2-sft/runs/rl-hi --block 5 --slope   # R5：C-hi（L3）F-TUN 组均 u 斜率
python3 $K/ledger_view.py /root/autodl-tmp/r2-sft/runs/rl-lo --block 5 --slope   # R5：C-lo（L1h，自身奖励）
source /root/autodl-tmp/r2-env61.sh && python $K/sft_consistency.py /root/autodl-tmp/r2-sft/probe/sft-hi /root/autodl-tmp/r2-sft/probe/sft-lo /root/autodl-tmp/r2-sft/probe/sft-mf   # R4(b)(c)(g)
bash $K/wandb_pack.sh /root/autodl-tmp/motor-r2-v61-sft-explore-wandb.tar.gz /root/autodl-tmp/r2-sft /root/autodl-tmp/r2-sft2
bash $K/results_pack.sh /root/autodl-tmp/motor-r2-v61-sft-explore-results.tar.gz
```
然后经浏览器把两个 tar.gz 下载到 Mac `~/Downloads`；把 SFT adapter 与 A 臂 final_adapter 复制到 `/root/autodl-fs/`（若已开通文件存储）。

## 第二步（需要 GPU，合计 ≤ 40 分钟；每项先有用户同意）
见 EXPLORE_LEDGER.md 的 M1–M3。启动前先挂 90 分钟保险关机：
`nohup bash -c 'sleep 5400; [ -e /root/autodl-tmp/HOLD_SHUTDOWN ] || /bin/sh /usr/bin/shutdown' >/dev/null 2>&1 &`
M1（π_SFT 与基座的 T=0 稳健探测）：
```
S=/root/autodl-tmp/r2-sft; T=/root/autodl-tmp/r2-sft3/t0; mkdir -p $T; for d in tools merged data; do ln -sfn $S/$d $T/$d; done
ROOT=$T PROBE_ARGS="--temperature 0 --samples 3" nohup bash $S/tools/run_explore.sh probe > $T/nohup.log 2>&1 &
python3 $K/robust_rows.py $T/probe/classical $T/probe/base-hi $T/probe/sft-hi $T/probe/sft-lo $T/probe/sft-mf
```
M2/M3（A 臂第 50 步模型；仅当 final_adapter 与合并目录存在）：
```
P=/root/autodl-tmp/r2-sft2/lr3e-5-probe
ROOT=$P BASE=$S/merged nohup bash $S/tools/run_explore.sh probe > $P/nohup.log 2>&1 &          # M2：T=1×8
python3 $K/probe_view.py --rl $P/probe/sft-hi
T2=/root/autodl-tmp/r2-sft3/t0-lr3e-5; mkdir -p $T2; ln -sfn $S/tools $T2/tools; ln -sfn $S/data $T2/data; ln -sfn $P/merged $T2/merged
ROOT=$T2 BASE=$S/merged PROBE_ARGS="--temperature 0 --samples 3" nohup bash $S/tools/run_explore.sh probe > $T2/nohup.log 2>&1 &   # M3：T=0 稳健
python3 $K/robust_rows.py $T2/probe/sft-hi
```
## 结束
确认无本项目进程后手动 `shutdown`；关机后不再约定时检查。
