# ScienceWorld 第二步（机器说明）

## 放置
```
cd <sw1 解包目录>  && for p in sw2a sw2b; do tar -xJf $p.tar.xz; done && md5sum -c MD5_SW2A.txt MD5_SW2B.txt   # 与 sw1 同一层：解出 swrl/*，覆盖 swrl/sw_env.py，其余新增
```
依赖：`r2/finrl_v11/`（fin_sft.py、fin_loss_reducer.py、fin_metrics_export.py，只读引用）、`r2/algo/sqlrl2/`（stepcredit.py、step_slime.py）、
`r2/sw_jdk`、`r2/sw_env`、`r2/data/sw/{sw_train,sw_dev,sw_demos}.jsonl`（目录不同则设 DATA=…）、`r2/bench/serve_run.sh`。

## 文件
| 文件 | 作用 |
|---|---|
| sw_env.py | 增加 stop() / assistant_text() / tool_response_suffix()；SHOW_SCORE=False 不变 |
| sw_generate.py | slime custom generate（逐步记录、rollout_log_probs、截断统计） |
| sw_rewards.py | custom rm、reward_post_process（SW_CREDIT=traj→T，step→S 相位基线）、rollout/eval 日志、macro |
| sw_sft.py | demos → SFT token（与 generate 逐 token 一致，template_equal 校验） |
| sw_eval.py / posteval_sw.sh | dev 确定性评测（greedy），rows.jsonl + summary.json；拒绝 test |
| sw_pool.sh | 环境池启停（setsid 自有进程组，只杀自己，不 pkill） |
| sw_launch.sh / run_swrl.sh / run_swsft.sh | 训练入口，环境变量风格同 run_finrl / run_finsft |

## 1. SFT 数据（arl_env，无 GPU）
```
cd swrl && nice -n 19 python3 sw_sft.py --demos $R2/data/sw/sw_demos.jsonl --out $R2/data/sw/sw_sft_tok.jsonl \
  --model /root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507
```
回传 stdout 的 stats（accepted / template_equal / rejected / tokens p50 p95 max）。要求 template_equal == accepted。

## 2. DRY（无 GPU，不起任何进程）
```
cd swrl && DRY=1 MODE=smoke bash run_swrl.sh
DRY=1 MODE=smoke CREDIT=step bash run_swrl.sh
DRY=1 MODE=smoke bash run_swsft.sh
DRY=1 MODELS="base=/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507" bash posteval_sw.sh
```
检查：命令中有 `sw_generate.generate`、`sw_rewards.*`；CREDIT=step 时有 `step_slime.token_advantages`；池命令含 `--workers N --fast 1`。

## 3. Smoke（需 GPU，由总控决定时机）
```
MODE=smoke NUM_ROLLOUT=2 ROLLOUT_BATCH=1 N_SAMPLES=8 RUN_NAME=sw_smoke_T bash run_swrl.sh             # 8 局，2 步
MODE=smoke NUM_ROLLOUT=2 ROLLOUT_BATCH=1 N_SAMPLES=8 CREDIT=step RUN_NAME=sw_smoke_S bash run_swrl.sh
MODE=smoke RUN_NAME=sw_sft_smoke   # 默认 TRAIN_DATA=$R2/data/sw/sw_sft_tok.jsonl bash run_swsft.sh
```
回传：`grep SW_SPEED` 的输出（每个 rollout 一行 + 结束汇总；判据 slowdown = 1+env/gen ≤ 2×）、`sw pool memory`、
`ckpt/<run>/metrics.jsonl` 末两行、`ckpt/<run>/trace/trace.jsonl` 第一行（截 2000 字符）、status 文件。
SW_WORKERS 默认 = ROLLOUT_BATCH×N_SAMPLES（上限 128；SFT 默认 32 供 eval）。

## 4. 资源估计（128 并行局）【估】
- 每 worker 一个 JVM + 一个 python 进程：JVM 常驻约 0.3–0.5 GB，python 约 0.1 GB → 128 个约 50–75 GB RAM。启动后 `sw_pool_mem` 打印实测值，请回传。
- CPU：fast 模式下单步约数毫秒到数十毫秒；127 局同时 step 时约需 16–32 核才能使 env 时间 ≪ gen 时间。若核数不足，可设 SW_WORKERS=64（排队，env/gen 上升，看 SW_SPEED）。
- 端口：环境池 8765（SW_PORT 可改），Ray 端口同 run_finrl 隔离段。

## 5. Dev 评测
```
MODELS="base=/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507 sft=$R2/ckpt/sw_sft_s1" bash posteval_sw.sh
```
输出 `r2/eval/sw_dev/<name>/{rows.jsonl,summary.json}`；已完成的模型自动跳过。
