# relay_mac.sh：在 Mac 上实时看 r2 训练曲线（wandb）

**原理**：训练机上 `run_finrl.sh` 会把各类指标合并写成一个文件 `$OUT/metrics_all.jsonl`，每个 rollout 步一行，字段分为 `train/* rollout/* eval/* perf/* credit/*` 几组（字段表见 DESIGN_R2.md §12）。Mac 上的 `relay_mac.sh` 用 ssh 跟读这个文件，追加到本地副本 `~/.wandb_kit/relay/<run>.jsonl`；wandb_kit 的 `sidecar.py --jsonl` 再把本地副本增量推到 wandb。训练机不需要连 wandb，也不需要密钥。

> **还没有真实测试过。** 云端没有 ssh 目标，也连不上 wandb，所以只做了本地模拟（`relay/test_relay.py`）：“远端”是一个本地文件，ssh 用 `timeout 1.3 bash -c` 代替并且强制反复断线，sidecar 用 wandb_kit 自带的假 wandb 模块。在模拟里验证过：断线重连后本地副本与远端逐字节相同；半行不会被写进副本；脚本重启后从第 N+1 行接着读；推到 wandb 的步是 0…29，没有重复也没有缺失。第一次真正使用时请按第 4 节先试一遍。

## 1. 一次性准备（人来做）

1. 让 ssh 免密登录训练机。脚本不处理密码，也不接受密码；它用 `BatchMode=yes` 连接，没配好会立刻报错，不会卡住。
   ```bash
   ssh-keygen -t ed25519            # 已有密钥就跳过
   ssh-copy-id -p <端口> root@<主机>   # 这里按提示输入一次训练机密码（只由你自己输入）
   ssh -p <端口> root@<主机> 'echo ok'  # 能直接打印 ok 就好了
   ```
2. wandb 环境：与 wandb_kit README 相同，`source ~/.venvs/wandb/bin/activate`，然后自己执行一次 `wandb login`。可以先用 `python ~/LLM_test/tools/wandb_kit/sidecar.py --check` 做预检，它不会显示密钥。

## 2. 每次训练启动后

```bash
source ~/.venvs/wandb/bin/activate
bash relay_mac.sh -H <主机> -p <端口> \
     -r /root/autodl-tmp/arl/r2/ckpt/<RUN_NAME>/metrics_all.jsonl \
     -n <RUN_NAME> -P finrl-r2 -g r2-k3
```

- `RUN_NAME` 就是训练的 `RUN_NAME`，例如 `finrl_train_SP_k3_s1`；它同时用作 wandb 的 run id。run id 只能含字母、数字、`-`、`_`。
- 主机、端口、远端路径、run 名也可以用环境变量传：`RELAY_HOST RELAY_PORT RELAY_REMOTE RELAY_RUN RELAY_PROJECT RELAY_GROUP`。sidecar.py 的位置用 `-k` 或 `WANDB_KIT` 指定，默认 `~/LLM_test/tools/wandb_kit`。
- 远端文件还没生成也可以先启动：`tail -F` 会一直等到文件出现。
- 三组对比（T / S / SP）各开一个终端，每组跑一份 relay，`-n` 写各自的 RUN_NAME，`-g` 写同一个 group，wandb 上就能叠在一起看。
- 横轴是 `step`，即 rollout 步。训练端的 `train/*` 已经按 rollout 步对齐（每步更新一次）。

## 3. 断线、重启、停止

- **断线**（网络抖动、合盖休眠、训练机重启 ssh）：每隔 `RELAY_RETRY_SECS`（默认 10 秒）自动重连，重连后从“本地已有行数 + 1”接着读，所以不重复也不丢。只有带换行的完整行才会写进本地副本，断线时读了一半的行会在重连后整行重读。
- **重启脚本**：直接再运行一遍同样的命令。本地副本在原处保留；sidecar 的进度保存在 `~/.wandb_kit/sidecar/<run>.json`，已经推过的步不会再推。
- **停止**：按 Ctrl-C。sidecar 会先把缓冲推完再退出。
- **没网 / 连不上 wandb**：sidecar 默认 `--mode auto`，连不上时自动写离线目录，结束时会打印 `wandb sync …` 命令，之后在能上网时补传。
- **只想拷文件、不推 wandb**：设置 `RELAY_NO_SIDECAR=1`。
- **想先看看会推什么**：另开一个终端执行 `python ~/LLM_test/tools/wandb_kit/sidecar.py --jsonl ~/.wandb_kit/relay/<run>.jsonl --dry-run`。

## 4. 第一次真用的建议步骤

1. 先只拷文件：`RELAY_NO_SIDECAR=1 bash relay_mac.sh …`，然后在训练机上执行 `wc -l metrics_all.jsonl`，确认本地副本行数与它一致。
2. 再用测试项目推一次：`-P test-finrl-r2`。在 wandb 上看到 `rollout/fin_acc` 和 `train/loss` 的曲线后，换成正式项目名重新运行（换项目会新建 run）。

## 5. 已知限制

- 训练端某一步的值如果在该步已经写出之后才到（很少见，例如某次 eval 写得晚），会单独写成一行并带 `t_late=1`。sidecar 会丢弃已推过的步，并把它计入“丢弃过时”。这些值在训练机的 TensorBoard 和 metrics.jsonl 里仍然都有。
- 训练如果用同一个 RUN_NAME 从头重跑（步数回退），sidecar 默认丢弃回退的步；如果要另起一个 run，给 sidecar 加 `RELAY_SIDECAR_ARGS="--on-rewind newrun"`。
- 脚本兼容 macOS 自带的 bash 3.2，用到了 `mkfifo`、`ssh`、`wc`，都是系统自带的。
