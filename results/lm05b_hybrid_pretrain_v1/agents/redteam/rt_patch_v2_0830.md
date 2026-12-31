# 红队审查：衰减补丁 v2 与续训（2026-12-27 08:01–08:20，独立子智能体，只读）

按子智能体交回的报告记录（13 条，编号同原报告）。核实结果见 reports/2026-12-27_0830_redteam.md。

结论：代码里没有阻断问题，旧检查点可以用新配置续训。风险在操作和监测上。数值核算在云端容器的 Claude Science 内核里做；fla 依据的是本地 0.6.2 参考副本，假定和训练机一致。

1. 【启动前】上限能不能卡住 head 0，取决于从哪个检查点续训。train.py:81-85 取最新的带 DONE 和 optim.pt 的目录，没有配置哈希，也不读 meta 里的配置（train.py:87-96）。只有从 step_00007671（A=633.7）续训，620 才卡住 head 0；如果回落到 7000（A=581.2），上限对 head 0 不起作用，只剩下限。日志必须出现 "resumed from …step_00007671"（train.py:102），config.json 里必须是 620 / 20 / z_loss 1e-4（train.py:126-128）。decay_patch_v2.diff 和 launch_stage1_v3.sh:2 里还写着 400：照本地树部署，不要用 diff 打补丁。
2. 【启动前】给 7671 打 KEEP。不打的话，第 9000 步写盘时它失去 optim.pt，第 10000 步时被删（a800x2_stage1.yaml:35-37；train_utils.py:86-97）。还要确认旧外壳已经退出：run_train.sh:25-28 遇到退出码 1 会用旧配置重启。
3. 兼容性：
   - 新字段是 float 属性，不进 state_dict（gdn.py:251-252），strict 加载照常（train.py:90）。
   - 优化器参数组不变，超参取当前配置（build.py:89-94）。
   - ZClip 状态和数据游标从 meta 恢复（train.py:93-94）；"1e-4" 能正确转成浮点（config.py:229-237,302）。
   - v3 跳过了数据闸门，而数据排列依赖 n_windows（loader.py:56-61），所以要确认数据的 meta.json 没变过。
4. 一致性：g 只在 gdn.py:289-298 算一次，全程 fp32；fla 不会在内核里另算门（fla chunk.py:409，默认 False）。评测、诊断、generate 走同一个前向，并从 meta 读配置（train_utils.py:104-111）。导出时截了 A_log（export_hf.py:92-95）；HF/vLLM 没有 −20 下限，差别不超过 e⁻²⁰，可以忽略。
5. 反向：clamp 让被截的 token 不再给 A_log、dt_bias、a_proj 梯度，上限让 A_log[0] 的梯度为 0。但 fla 的 dg 是块内反向累加（common/gate.py:352-353），没被截的 token 仍带着同一块后面饱和 token 的抵消残差，只是乘数从几百到上千降到 ≤20。fla 在 chunk_bwd_wy.py:322 注明强衰减下 QK/KK 的抵消会被舍入破坏。我推测这就是病因，未验证。
6. tests/test_gdn_amax.py:56-79 只测 torch 参考实现。那里 exp(−5000) 本来就是 0，不加下限梯度也是 0，所以这个测试区分不了有没有补丁，fla 路径没有验证过。可以趁两张卡空着，用同一个 micro-batch 跑一次新旧配置的分组梯度对比，约 5 分钟。
7. z-loss：
   - 1e-4·E[lse²] 约 0.026–0.030 nats/token（logZ 16.2–17.1）。
   - train/loss 不含这一项：ce_sum = obj − z·Z（model.py:206-209），日志记的是 ce_sum（train.py:158,181），含 z 的 loss 只进 backward（train.py:156）。所以重启后 train/loss 直接和停机前比，不用扣偏移；z-loss 的效果看 train/logz。
   - CE 按 token 分块、对整个词表算 lse（model.py:56-66,94-99），和 z-loss 不冲突。
   - 嵌入是共享的，模型只能靠嵌入的公共方向来降 logZ，要盯 diag/embed_row_norm_mean。
8. 【之后会悄悄失效】a800x2_anneal.yaml:4 的启动命令用的是 main_hybrid.yaml，配置里也没有 z_loss；train.py 又不比对 meta。结果是退火降学习率时，head 0 的原始 A（≥633）和放大通路都会回来。以后所有启动都要用 acap.yaml，并加上 z_loss。
9. 下限把告警信号也去掉了。失控可能转到 dt_bias 上（head 0 的 softplus(dt_bias) 已从 0.078 涨到 1.176），或转到 head 4/5（第 7000→7671 步：26.1→35.0、67.4→75.3），而梯度范数看不出来。以后每个检查点都要看原始 A 和 dt_bias。
10. 遗留的优化器和 ZClip 状态不会造成问题：
    - A_log[0] 梯度归零后，Adam 最多再走 0.048×(m/√v)。要跨回 620 以下需要 m/√v < −0.45，模拟概率约 1%；7671 的 optim.pt 里可以直接读出这个值。
    - ZClip 停机前的状态约为均值 0.63、阈值 1.0。如果梯度范数降到中位 0.15，阈值大约 50 步后才离开 1.0，+100 步约 0.54。只会少裁，不会多裁。
11. 前 30 步（4 条记录）：
    - 日志里要有 "GDN backend fla"（model.py:180）。
    - train/grad_norm 全部 <0.5 算起效；出现 ≥1.0 就观察；≥2 条 ≥1.0 说明没切中源头，先查分组梯度，不急着回滚。
    - train/loss 和停机前 100 步均值差 ≤0.03 正常。超过 +0.1 或出现非有限值：停机，查续训点和配置。
12. 300 步：
    - train/grad_norm 的 100 步均值 ≤0.3 起效，0.3–0.6 观察；>0.6 或单条 >6 算无效，转 3e-3 备用方案（需要用户批准）。
    - train/clip_threshold 到 +300 步仍是 1.0，也说明梯度范数没降下来。
    - train/loss 的 100 步均值比停机前高 0.03 以上，就是回滚候选。
    - train/logz 降了 ≥0.2，说明 z-loss 生效。
13. 1000 步（含 8000 检查点）：
    - gdn_scalar 组的 sqrt(Σv) 从 0.708 降到 ≤0.02 算起效，0.02–0.1 观察，>0.1 说明梯度转移到了别处。
    - head 4/5 的 A 涨幅 <5% 是好的；>15% 说明这是学习信号，几千步后也会顶到 620。
    - 第 8000 步验证 BPB 离拟合线 ≤0.0038 正常，>0.006 告警，到第 9000 步再下结论。
    - 这次同时上了 z-loss，会混淆归因：梯度范数的变化归补丁，logZ 的变化归 z-loss。

部署前必须改的：无代码改动；启动前必须给 step_00007671 打 KEEP，照本地树部署 620 版，确认旧外壳已退出、日志显示从 7671 续训。
