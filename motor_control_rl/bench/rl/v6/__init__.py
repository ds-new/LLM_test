"""训练包 v6 适配（任务集 r2m1-v6）。

由 R2_TASKSET=v6 选择；默认仍走 v5（rl/autodl、rl/harness 原有路径，行为不变，裁决 V34）。
模块：
- fidelity  各保真级的控制器/模型说明表与低保真级参数 lo_level（V45/V46：现 L1，阶梯 v2 落地后切 L1h）
- tasks     任务集适配层（S1）：可信引用、只读缓存的重建、种子分区与 train-val、评测清单
- prompt    按条件的提示 v6（S2，V7/V33）；parse 提交长度上限（V33）
- reward    奖励 v6（S3；V63）：r=(1+u/(|u|+c))/2（不饱和）、训练期单角度轮换、topk 按低保真 u_min
- ledger    账本 schema v2（S3）
- gate      先导判据 v6（S6）：扣除格式学习（H13 H-b）
- prereg    预注册 PREREG_v6（S6，V12/V30/H-c）
- audit     预算审计 v6（S6）：K 角度、35% 报警、F-DES 平台比例
"""
TASKSET = 'v6'
