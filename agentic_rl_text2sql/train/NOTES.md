# arl_train NOTES（第 1 步 ReTool 安装检查；被打断后以此为准）

## 13:58 开始（新机器 3c7k-d131a3e7）
- 机器脚本与云端 work/env 的 md5 一致（sft_smoke/retool_smoke/slime_launch_lib/run_job/stop_job/job_status/lib_arl）。
- 实际数据路径（与脚本默认值不同，用环境变量传入）：
  - SFT_DATA=/root/autodl-tmp/arl/data/retool/ReTool-SFT/ReTool-SFT.parquet
  - PROMPT_DATA=/root/autodl-tmp/arl/data/retool/dapo-math-17k/dapo-math-17k.jsonl
  - EVAL_DATA=/root/autodl-tmp/arl/data/retool/aime-2024/aime-2024.jsonl
- ReTool-SFT token 长度（Qwen 模板，实测）：2000 条，均值 1955，p50 1496，p95 4855，最大 15622（<16384），总 3.91M token/epoch。
- 13:59 启动 SFT 冒烟 job sft3-20261126-135924-22147（NUM_ROLLOUT=3，OUT_DIR=ckpt/retool_sft_smoke3；含 HF->torch_dist 转换）。

## 双重聊天模板分析（代码阅读）
- dapo jsonl 的 prompt 是 [{"role":"user",...}] 列表。generate_with_retool.generate 自己用 TOOL_TEMPLATE 把 sample.prompt 当 user 内容再套一层模板。
  - APPLY_CHAT_TEMPLATE=1：sample.prompt 已是 "<|im_start|>user..." 字符串 → 套两层（上游示例本身的问题）。
  - APPLY_CHAT_TEMPLATE=0：sample.prompt 是列表 → 被渲染成 Python 列表的 repr，也不对。
- 处理：不改数据、不改 slime 源码，加一个适配模块 work/env/retool_adapter.py（列表 prompt → 取 user 文本，再调原 generate），retool_smoke.sh 用 APPLY_CHAT_TEMPLATE=0 + 该模块。上机后用实际 prompt 文本确认只有一层模板。

## 14:05 SFT 冒烟（NUM_ROLLOUT=3）通过 —— job sft3-20261126-135924-22147
- HF->torch_dist 转换 20 s（models/Qwen3-4B-Instruct-2507_torch_dist，7.6G）。
- 启动到首步约 3.5 min（ray + actor 初始化）；train.py 全程 318 s。
- step0 loss 0.719 gn 12.5（38 s，含预热）；step1 0.713 / 27.4 s / 10.6k tok/s；step2 0.575 / 25.1 s / 10.5k tok/s，约 137-141 TFLOPS(slime 计)。
- 显存（nvidia-smi）每卡约 54 GB（max_tokens_per_gpu 16384，TP1 DP2，full recompute，optimizer CPU offload）。
- 存盘：sft_dist 7.6G（torch_dist 存盘 ~15 s），sft_hf 7.6G（16 分片，13 s）。结尾的 "Stack (most recent call first)" 是拆除时 ray worker 的栈转储，exit=0，无害。
- 14:06 启动完整 SFT job sft-20261126-140606-29204（OUT_DIR=ckpt/retool_sft，3 epoch）。预计 47×~30 s ≈ 24 min + 启动 4 min。

## 脚本修改（云端 work/env 与机器 scripts/env 同步，md5 已核对）
- 新增 retool_adapter.py（md5 c0d4cd77…）。
- retool_smoke.sh（md5 2eb57e9c…）：APPLY_CHAT_TEMPLATE 默认 0；GEN_MODULE=retool_adapter；PYTHONPATH 加 $SELF_DIR；PROMPT_DATA/EVAL_DATA 默认改为 data/retool/ 下的实际路径。
- sft_smoke.sh（md5 5ee478ad…）：SFT_DATA 默认改为 data/retool/ReTool-SFT/ReTool-SFT.parquet。
- 机器上用 state/train/patch_smoke.py 原子替换（运行中的 bash 脚本不能原地改写）。
- 模板核对（state/train/tmpl_check.py，实测）：适配后 prompt 只有 1 个 system + 1 个 user + assistant 起始，共 3 个 <|im_start|>。注意上游 TOOL_TEMPLATE 的 {%- 去掉了角色后的换行（"<|im_start|>systemYou are..."），且 SFT 用的是 Qwen 原生模板 + ReTool 指令，RL 用的是示例自带模板 + DAPO 指令——这是上游示例本身的不一致，未改。

## 14:06 问题 1：第二次启动 ray 失败（已修）
- 现象：sft-20261126-140606-29204 在 `ray start` 处 AssertionError "Session name ... does not match persisted value"——上一个作业的 gcs_server（pid 22652，带本项目 ARL_RAY_TAG）还活着占着 26379 端口。
- 原因：lib_arl.sh 的 arl_is_protected_pid 用整条命令行匹配 `*autodl*agent*`；gcs_server 的参数里有 `--log_dir=/root/autodl-tmp/...` 和 `--metrics-agent-port`，被误判成 AutoDL 服务而跳过，stop_ray / stop_job 都杀不掉它。
- 修复：lib_arl.sh 只对 argv[0..1] 匹配 autopanel / autodl*agent（jupyter、sshd 仍按整行保护）。md5 ccc35cd7…，云端与机器一致；云端 tests/test_jobs.sh 32/32 通过；机器上验证 gcs 不再受保护、jupyter-lab(920) 与 autopanel(919) 仍受保护。
- 残留的 gcs_server 22652 核对 environ 中的本项目标签后单独 kill -TERM（只此一个 pid）。
- 14:09 重新启动完整 SFT：job sft-20261126-140942-30222。

## 14:34 完整 SFT 通过 —— job sft-20261126-140942-30222（实测）
- 45 步（2000×3/128，step 0..44），train.py 1486 s（24.8 min，含启动约 4 min、3 次存盘）。
- 每步：均值 28.2 s，最大 58.9 s（含长样本的步）；actor_train 吞吐均值 10.7k tok/s（slime 统计，2 卡合计），约 137-141 TFLOPS。
- loss：0.719(0) → 0.646(3) → 0.478(6) → 0.424(9) → 0.395(13) → 0.344(20) → 0.353(28) → 0.329(36) → 0.318(43) → 0.350(44)；grad_norm 12.5 → 0.6。下降正常，无 NaN。
- 显存：nvidia-smi 每卡约 54 GB；clear_memory 前 rank1 reserved 52.2 GB / allocated 23.6 GB。
- 存盘：每个 epoch 末存一次（iter 14/29/44），sft_dist 共 23G（每个 iter 约 7.6G，latest=44）；sft_hf 7.6G（最终导出覆盖）。数据盘用 67G / 剩 134G。
- ray 清理干净（修复后的 stop_ray 生效，无残留 gcs/raylet）。
- 14:36 启动 RL 冒烟 job retool-20261126-143651-43582（默认 NUM_ROLLOUT=30, SAVE_INTERVAL=10, EVAL_INTERVAL=20, dp2, 8 prompt×8 样本, GLOBAL_BATCH=64, MAX_RESP_LEN=8192, max_tokens_per_gpu 16384, sglang mem 0.7）。

## 14:46 RL 冒烟前 3 步（实测）
- 训练端加载 sft_dist iter44 正常；2 个 SGLang 引擎（各 1 卡，mem 0.7）起来，CUDA graph 正常。
- step0/1/2：rollout 181/216/235 s，整步 251/281/300 s；train 约 66 s（ref_logprob 12 s + actor_train 53 s，7.7k tok/s）。
- raw_reward 均值 -0.417/-0.365/-0.364（得分规则：答对 1，错 -1 加工具次数补偿、上限 -0.6）；truncated 0.08/0.17/0.20；响应长度均值 6.0k/6.8k/6.9k；train_rollout_logprob_abs_diff 0.012/0.009/0.008；grad_norm 0.29/0.25/0.24；无 NaN。
- 显存 nvidia-smi 每卡约 74 GB（colocate：SGLang 0.7 + 训练时 Megatron）。
- 数据现象：DAPO prompt 中有 "\x0crac"（\f 被当成换页符），来自数据本身，报给数据智能体，未改。
- 首轮未开 --save-debug-rollout-data，前 10 步的轨迹无法事后抽查（sandbox 临时目录用完即删）；轨迹抽查改用恢复后的 dump（同一代码通路）。

## 14:57 D9（决策智能体）：缩到 20 步
- 机器上 state/train/chain_resume.sh（setsid 后台）：等 dist/latest_checkpointed_iteration.txt == 9（slime 以 rollout_id 编号存盘，rollout 9 = 第 10 步）→ stop_job.sh 停 retool-20261126-143651-43582 → 启动 retool_resume：NUM_ROLLOUT=20 SAVE_INTERVAL=10 EVAL_INTERVAL=20 N_EVAL_SAMPLES=1，EXTRA_ARGS=--save-debug-rollout-data ckpt/retool_rl_smoke/debug/rollout_{rollout_id}.pt。日志 state/train/chain_resume.log。

## 15:33 前 10 步完成并停机做恢复（实测）
- rollout 9（第 10 步）存盘：dist/iter_0000009，7.6G，save_model 21.7 s；chain 脚本 15:32:48 用 stop_job.sh 停掉旧作业（68 个进程，干净，无 GPU 进程残留）。
- 10 步指标表：raw_reward -0.417,-0.365,-0.364,-0.210,-0.356,-0.132,+0.202,-0.393,-0.726,-0.488；resp 均值 5.4k-7.5k，max ~15.7k；truncated 0.03-0.20；entropy 0.36-0.50；grad_norm 0.24-0.46；pg_clipfrac 0；train/rollout logprob 差 0.008-0.012；step 241-301 s，第 9 步（rollout 8）618 s（rollout 550 s，原因未查清，可能是工具执行超时或长尾）。日志里 "nan" 21 处均为参数名/文本，非数值 NaN。
## 问题 2：--save-debug-rollout-data 与只存模型的检查点冲突（已绕开）
- 15:34 首次恢复 job retool_resume-20261126-153329-72213 在参数校验失败："Trainer fault tolerance requires optimizer and RNG state"。slime 只要设了 --save-debug-rollout-data 就进入训练容错模式，要求存优化器+RNG，与 --no-save-optim 冲突。
- 处理：不用该参数；retool_adapter.py 增加可选轨迹记录（环境变量 RETOOL_TRACE_PATH，包装 reward_func，把 prompt/response/得分/工具次数写 jsonl）。md5 7c1ee63a…，云端与机器一致。
- 15:34:55 重新启动恢复：job retool_resume-20261126-153455-74233，RETOOL_TRACE_PATH=ckpt/retool_rl_smoke/trace_resume.jsonl，NUM_ROLLOUT=20 SAVE_INTERVAL=10 EVAL_INTERVAL=20 N_EVAL_SAMPLES=1。

## 15:40-15:47 恢复结果（实测）
- 加载 dist iter 9（训练权重）+ sft_dist iter 44（ref）；第一步编号 rollout 10 / step 10，与停机前连续。
- step10：raw_reward +0.016，resp 5.8k，entropy 0.41，grad_norm 0.31，logprob 差 0.0097，rollout 313 s，整步 375 s——与前 10 步同一量级（新优化器，因只存模型）。
- 无害报错：一个 SGLang 引擎（:15000）启动时 /freeze_gc 预热请求被拒（ConnectionRefused，竞态），两个引擎随后都正常服务 /generate。
- 轨迹抽查（trace_resume.jsonl 前 26 条，rollout 10）：得分 1.0×17、负分×9；工具调用次数 0:8,1:10,2:5,4:1,8:1,10:1；全部 COMPLETED；26/26 含 "Answer: \boxed"；payload 只有 3 个 <|im_start|>（system/user/assistant）——模板只套一次（实测确认）。
  例 index 648（label 280）：模型写 <code>…</code> → 沙箱执行，<interpreter> Output: Effective rate: 0.28 … </interpreter> 拼回 → 最终 Answer: \boxed{280}，判 1.0。
  例 index 666（label 90）：调用 1 次工具，答 99，判 -1.05（错答 + 工具补偿规则）。
  观察（上游示例行为，未改）：每轮以 <|im_end|> 结束，观测直接拼接、不加新的 user 轮；模型有时自己伪造 "Output:" 块；不合格式时环境回 "My previous action is invalid..."。

## 16:34 第 1 步完成（实测）—— job retool_resume-20261126-153455-74233 succeeded
- 第 10-19 步：raw_reward +0.016,-0.195,-0.334,-0.490,-0.448,-0.183,-0.234,-0.783,-0.277,-0.084；整步 243-390 s（均值约 296 s）；rollout 185-326 s；训练 47-59 s，actor_train 10.2-10.5k tok/s；生成约 0.6-1.1k tok/s/卡；logprob 差 0.0094-0.0110；grad_norm 0.24-0.31。
- 第 20 步（rollout 19）存盘 iter_0000019 7.6G（18.4 s）。AIME 评测（30 题×1，响应上限 8192）4 分 23 秒：eval/aime 平均分 -0.662，答对 5/30，截断 8/30。
- 轨迹统计（trace 640 条训练样本，第 10-19 步）：答对 33.4%，平均工具调用 2.34 次（最多 15），41% 没调工具，COMPLETED 575 / TRUNCATED 65。
- 结束：train.py 3523 s；stop_ray SIGTERM 40 个进程，2 个 30 s 后 SIGKILL（同一标签集合）；GPU 无进程，ray/sglang 无残留。
- 磁盘：数据盘已用 82G / 剩 119G；系统盘剩 13G（没变）。本项目检查点：models/..._torch_dist 7.6G、retool_sft_smoke3 15G、retool_sft 31G、retool_rl_smoke 15G + trace 58M。
- 机器状态：state/train/STATUS.txt、final_stats.txt。

# 第 2 步：Text-to-SQL 三组正式训练（D11/D12）

## 17:15 腾盘（决策智能体指定，均为本项目训练智能体生成的中间产物，逐个核对后删除）
- 删：ckpt/retool_sft_smoke3（16G）、ckpt/retool_sft/sft_dist/iter_0000014 与 iter_0000029（各 7.6G）、ckpt/retool_rl_smoke/dist/iter_0000009（7.6G）。
- 保留：sft_dist/iter_0000044（latest=44）、retool_rl_smoke/dist/iter_0000019（latest=19）、sft_hf、trace。
- 数据盘：已用 45G，剩 156G。

## 17:19 链式作业与看门狗
- 脚本：云端 work/train/chain_sqlrl.sh = 机器 /root/autodl-tmp/arl/state/train/chain_sqlrl.sh（md5 e362edbd…）。云端单测：遗留进程识别（环境标签/命令行/cwd/打开的 fd 指向本次 Ray 临时目录）4/4 命中、诱饵不误杀；状态文件写入正常。
- 两个评测集：run_sql_rl.sh 只支持一个 VAL_DATA，改用 slime 自带的 --eval-config（覆盖 --eval-prompt-data），YAML state/train/chain/eval_val_dev.yaml：val=val_nonempty.jsonl(696)、dev=dev.jsonl(1034)。其余字段（input/label/metadata key、温度 0、reward key correct）沿用命令行参数。没有改奖励/生成代码。
- 公共设置：SEED=1234 NUM_ROLLOUT=150 ROLLOUT_BATCH=32 N_SAMPLES=8（global batch 256）LR=2e-6 MAX_TOKENS_PER_GPU=12288 SAVE_INTERVAL=30 EVAL_INTERVAL=10，EXTRA_ARGS=--sglang-enable-deterministic-inference --eval-config …；SQLRL_TRACE_DIR=ckpt/sqlrl_<G>_s1234/trace；不加 --skip-eval-before-train（第 0 步评测）。
- DRY=1 三组核对（state/train/chain/dryrun_{A,B,C}.txt/.args，167 个参数）：只差 --load/--save 路径、custom-config 路径、tb 路径、run 名；hook YAML 只差 sqlrl_group。
- 17:19:40 启动链式作业 job sqlrl_chain-20261126-171940-138916；A 组 attempt1 tag=arl-sqA1-1126171940，ray_tmp=ray/sqA11719，日志 ckpt/sqlrl_A_s1234/train.attempt1.log，显存采样 gpumem.log。
- 链式状态：state/train/chain/{chain_status.txt, group_<G>.json, CHAIN_FAILED|CHAIN_DONE}；touch state/train/chain/CHAIN_STOP 可在下一组开始前停链。
- 看门狗：先 DRY_RUN=1 --idle --grace 6 自检（6 s 后只输出 "shutdown" 并退出），再 DRY_RUN=1 --job 链式作业 自检（state=watching_job）；然后正式 DRY_RUN=0 --job sqlrl_chain-20261126-171940-138916 --grace 1800（pid 140532，setsid），watchdog.json 心跳 state=watching_job, dry_run=0。HOLD 未放。

## 17:29 A 组前 2 步（实测，已给决策智能体发简报）
- 第 0 步评测：val 0.4167，dev 0.4130（截断 0.14% / 0）。
- step0 173 s（含第 0 步评测和启动，约 100 s），step1 73 s = 采样 23 s + 训练 38 s（13.2k tok/s）+ 其它约 12 s。
- 显存峰值 82.8 / 81.1 GB。片段数/训练 token：538/45.1 万，548/50.0 万，524/45.3 万。
- acc 0.414→0.590→0.754，submitted 0.539→0.629→0.910。grad_norm 3.47/1.54。
- 推算：约 3.6 h/组，三组约 11 h（估）。报错只有已知的 /freeze_gc。
- 巡检脚本：state/train/sq_stats.py <log>（各步指标与评测）。
- 17:50 巡检：A step16，近 5 步均 84 s/步，acc 0.93 submitted 0.99，eval@9（第 10 步后）val 0.756 dev 0.767，NaN 0，峰值 82.7/84.9 GB，盘剩 156G，看门狗 watching_job。实际约 109 s/步（含评测），每组估 ~4.5 h。
- 18:10 巡检：A step28，均 88 s/步，acc 0.92 submitted 1.0，eval@19 val 0.816 dev 0.806，NaN 0，峰值 83.0 GB，盘 156G，看门狗正常。第 30 步存盘即将发生。
- 18:30 巡检：A step39，均 93 s/步（含评测约 110 s/步），acc 0.80（单批波动）submitted 1.0，eval@29 val 0.832 dev 0.813，NaN 0，峰值 83.2 GB；iter_0000029 已存 7.6G；trace 5M；盘 149G。
- 18:50 巡检：A step49，近 5 步 106 s/步，eval@49 val 0.846 dev 0.826，NaN 0，峰值 83.0 GB。趋势（每 5 步取样）：平均轮数 2.10→2.70，训练 token 45 万→69-79 万，采样 23→34 s，训练 40→55 s——行为变化（多执行几次再提交）带来步时上升，A 组可能需要约 5 h。
- 19:10 巡检：A step59，均 99 s/步，eval@59 val 0.838 dev 0.821，NaN 0，峰值 83.2 GB，iter 59 已存（盘 141G），看门狗正常。
- 19:30 巡检：A step69，均 102 s/步，eval@69 val 0.858 dev 0.826，NaN 0，峰值 83.9 GB，盘 141G。
- 19:50 巡检：A step79，均 104 s/步，eval@79 val 0.852 dev 0.825，NaN 0，峰值 83.5 GB，盘 141G。val 自 step49 起在 0.84-0.86 之间平台。
- 20:10 巡检：A step90，近 5 步 119 s/步（含存盘），eval@89 val 0.845 dev 0.824，NaN 0，峰值 83.6 GB，iter 89 已存，盘 134G（三组全部 15 个检查点后预计剩约 42G）。
- 20:30 巡检：A step100，普通步 98-129 s（采样 31-51 s、训练 47-65 s，训练 token 67-94 万，轮数 2.3-2.9），带评测/存盘的步 228-241 s；eval@99 val 0.852 dev 0.810，NaN 0，峰值 83.7 GB，盘 134G。预计 A 组 22:10 前后结束。
