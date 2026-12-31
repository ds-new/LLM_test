# 红队审查：patch v3（2026-12-27 08:47–09:02，独立子智能体，只读）

下面是子智能体交回的报告原文，只去掉了转交时加的缩进。处理结果见 reports/2026-12-27_0925_patch_v3.md。

v3 红队审查（2026-12-27）。实验放在 /tmp/rt，CPU 上跑，部署版和 v3 各一份。脚本是 /tmp/rt/v3/tests/test_rt_redteam.py 和 /tmp/rt/ddp_wrap.py。三个只读目录没有改动。

结论：没有硬阻塞。正确的退火命令能通过，三种错误写法都能拦住。第 1、2 条改动很小，建议部署前一起改，否则护栏触发后的后果不好。

部署前应修
1. 护栏拒绝时退出码是 1（train.py:166，SystemExit(msg)；两个 rank 实测 exit 1）。run_train.sh 会把它当成崩溃：等 30 秒重试，共重试 2 次，然后在 AUTO_SHUTDOWN=1 下关机（run_train.sh:25-33，读代码）。所以退火命令一旦写错，机器大约 1–2 分钟后就关了，AutoDL 重开时 GPU 可能已被别人占走。建议护栏用专用退出码（如 4），run_train.sh 遇到 4 既不重试也不关机。
2. 重复写 --set 时只保留最后一个（train.py:117-118）。实测：--set z_loss=1e-4 --set allow_config_change=true 解析后只剩 allow_config_change=true。如果照提示把 override 写成第二个 --set，z_loss 会被悄悄丢掉，而 override 又会放行（train.py:165-168）。smoke_test.sh:15-18 有同样的问题：调用方在 "$@" 里带 --set，会冲掉冒烟测试自己的 run_name 和 max_steps，冒烟测试就变成真跑。修法：给这两个参数加 action="extend"。

建议修改
3. 找不到 config.json 时，z_loss 检查会静默跳过（train.py:64-69）。实测：把 checkpoint 拷到 run 目录之外，用 acap 配置、不带 z_loss 分支，能直接通过。long_ctx.yaml:6 的 init_from（runs/avg6）就是这种布局，而 avg_ckpt.py:45-49 复制的是最后一个 meta。建议来源 z_loss 不明时拒绝，或至少大声警告。
4. 关于问题 7：config.json 只记录该 run 最近一次启动。比这次启动更早的 checkpoint 会被对错，例如 7671 和里程碑 5000，训练时 z_loss=0，文件里却是 1e-4。实测回滚到部署版代码造的无补丁 checkpoint：
   - acap 加 z_loss：被拒，但漏列了 z_loss；
   - 忠实回滚（plain、z_loss=0）：被误拒；
   - plain 加 z_loss=1e-4：静默通过。
   另外读代码可知：带 override 改了 z_loss 的启动，如果在第一个 checkpoint 之前崩溃，config.json 也会和 checkpoint 对不上。这对退火没有影响：22889 全程在 08:05 之后训练，文件值 1e-4 是对的，前提是退火前不再用别的 z_loss 启动 stage 1。建议放行时也打印 z_loss 的来源。
5. gdn_decay_stats 外面没有 try/except（train.py:285-290）。按现有模型它不会抛异常（gdn.py:259-260，A_log 和 dt_bias 总是存在）。但它跑在 rank 0 的主循环里，一旦抛异常就会杀掉 run、退回上一个 checkpoint，stage 1 最多丢约 4 小时。建议包一层，出错时打印一次然后停用。
6. 监控口径：l0 h0 的原始 A 已经在 cap 之上（633.7 > 620），cap 以上没有梯度（gdn.py:290-291）。所以 gdn_l0/A_h0 和 gdn_A_max/l0 会一直停在约 634，告警应看其它 head 和其它层。
7. launch_stage1.sh:12-14 的默认值仍是 main_hybrid.yaml、不带 z_loss。v3 下用它续 stage 1 会被拒，这是对的，但会触发第 1 条的重试加关机，建议改默认值。long_ctx 计划改 rope_theta（long_ctx.yaml:2），到时需要 override，建议写进注释。

检查过、没问题
8. 问题 1（实测）：先用部署版代码训一段无补丁的，再按 08:05 的方式加 cap、--set z_loss=1e-4 续训，得到不含 train_config 的 checkpoint。v3 从它分支：
   - plain 配置：被拒（gdn_a_max、gdn_g_floor）；
   - 不带 z_loss：被拒（z_loss，来源 config.json）；
   - 两者都错：三项全部列出。
9. 问题 2（实测）：
   - 正确的退火能通过，z_loss 写成 1e-4 或 1.0e-4、init_from 带尾斜杠都行；
   - 显式写 allow_config_change=false 仍被拒；
   - 中途部署 v3 后的崩溃重试能续上；
   - 调大 seq_len 能通过（max_seq_len 在检查前被抬高，train.py:135，它属于 _EXEC_ONLY）。
   只有 tests/test_train_e2e.py 调用 train.main（watchdog.py:22,140 只匹配进程名）。全套测试 109 passed、12 skipped。读代码确认：--set 的数字由 _as_number 转换（config.py:304），to_dict 经过 JSON 往返（config.py:310-311），_same 能处理 int 和 float（train.py:44-48），旧 meta 缺的字段按默认值处理（train.py:60）。
10. 问题 3（读代码）：_EXEC_ONLY 划分正确。
   - max_seq_len 只决定 RoPE 缓存，是非持久 buffer（layers.py:65-72）；
   - init_std 和 out_proj_init 只用于初始化（model.py:140-143）；
   - cap 和 floor 在 gdn_core 之前施加，两种后端看到的 g 一样（gdn.py:289-298）；
   - 两条 CE 路径都含 z-loss（model.py:203-222）。
   其余字段都会改变计算或形状，不会无谓拒绝。唯一例外是 layer_pattern 只差大小写时会被误判（config.py:82）。
11. 问题 4（实测两个 gloo rank）：两个 rank 都打印了拒绝信息，4.6 秒内 exit 1，没有挂起。检查发生在任何 collective 之前，loader 线程是 daemon（loader.py:161）。
12. 问题 5（实测）：正则在以下情况都正常：compile_blocks、torch.compile 的 _orig_mod. 前缀、DDP 的 module. 前缀、channel decay（dt 按 K 求均值）、没有 GDN 层（返回 {}）、只有一个 GDN 层（nan）、参数为 NaN。main_hybrid 共命中 36 个参数、18 层，产生 50 个指标。开销：CPU 上每次 0.16 ms；GPU 上每 50 步在 rank 0 做一次 D2H 同步，正好落在已有 .item() 同步的日志步（train.py:260），可以忽略。
13. 问题 6（实测）：同一配置先训 20 步、再续到 30 步，部署版和 v3（每 5 步统计一次）的权重逐位相同，loss 和 grad_norm 记录也相同。
14. 运行中替换文件不影响正在跑的 stage 1 进程。之后的重试会走 v3，已实测能通过。
