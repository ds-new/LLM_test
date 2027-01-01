import sys
# 2026-12-30 01:40 check: update REPORT.md and README.md of the upload package (exact one-time replacements; asserts each
# target once). argv: RT (red-team sentence for the REPORT bullets), UPT (upload time, 12-30 HH:MM)
B = '/home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/'
RT = sys.argv[1] if len(sys.argv) > 1 else '【红队】'
UPT = sys.argv[2] if len(sys.argv) > 2 else '03:00'
r = open(B + 'REPORT.md', encoding='utf-8').read()
ITEM15 = ('\n15. **退火前 A/B 对照的头两个臂和 201 篇参照（12-30 01:40，第 12 节）。** A 臂（配置里的退火配比，400 步把学习率从 4e-3 降到 0）让平均验证 '
          '0.9519 → 0.9286，32 篇干净英文 0.8547 → 0.8406（降 1.65%），去副本英文 0.8240 → 0.8082；B 臂（英文高质量减半）平均 0.9284，但英文、代码比 A 差，'
          '去副本英文 0.8120。两个臂里代码验证都几乎不动（退火的代码源和代码验证集分布不同，只作描述）。在 201 篇干净英文文档上，阶段 1 结束时我们 0.8276、'
          'DataDecide-300M 最终版 0.8117，差 1.96% ± 0.28%，与 32 篇上的 1.94% 一致；按两个臂在 32 篇上的降幅外推，若选 A 退火后约差 0.28%，若规则选 B 约差 0.58%（都是外推，不是测量）。'
          '选 A 还是 B 照登记的规则看 A_rep 臂决定、不事后改；退火期间验证的判法已在退火开始前登记。')
I14 = r.find('\n14. **阶段 1 已结束'); assert I14 >= 0 and r.count('\n14. **阶段 1 已结束') == 1
E14 = r.find('\n', I14 + 1); assert E14 > I14
r = r[:E14] + ITEM15 + r[E14:]
REP = [
 ('更新时间：2026-12-30 01:05（北京时间）', '更新时间：2026-12-30 %s（北京时间）' % UPT),
 ('（最近一次 12-29 22:40，阶段 1 结束）', '（最近一次 12-30 01:40）'),
 ('接力 v2 随后自动部署 patch v3.1，开始退火前的 A/B 对照（A、B、A_rep 三个 400 步的臂，各约 1 小时 40 分），之后选配比、跑 5,723 步退火（6B token，约 23.5 小时，约 12-31 凌晨结束）',
  '接力 v2 随后自动部署 patch v3.1，跑退火前的 A/B 对照：A、B 两个 400 步的臂已跑完（12-30 00:23、02:04 打完分），A_rep 臂在跑（约 03:46 打完分），'
  '之后选配比、跑 5,723 步退火（6B token，约 23.5 小时，约 12-31 凌晨结束）'),
 ('（2026-12-27 01:30 起，12-29 22:40 更新）', '（2026-12-27 01:30 起，12-30 01:40 更新）'),
]
for a, b in REP:
    assert r.count(a) == 1, a[:60]
    r = r.replace(a, b)
anchor = '- **第 22889 步（12-29 22:40，阶段 1 结束）**：'
i = r.find(anchor); assert i >= 0 and r.count(anchor) == 1
j = r.find('\n', i)
bullet = ('\n- **A、B 两个臂（12-30 01:40）**：A 臂（anneal_mix.yaml）00:22:57 跑完，第 23289 步平均验证 0.92859（英文 0.83111、中文 1.02851、代码 0.93302、数学 0.73065、'
          '维基 1.11965），32 篇 0.84062（相对第 22889 步降 1.65%，没低于 1.0% 的线），去副本英文 0.80820；B 臂（anneal_ab_B.yaml，英文高质量 0.30 → 0.165）02:03 跑完，'
          '平均 0.92843（英文 0.83467、中文 1.02747、代码 0.93481、数学 0.73181、维基 1.11338），32 篇 0.84315，去副本英文 0.81199；A_rep 臂 02:04:55 开跑（02:39 到第 23020 步）。'
          '两个臂的训练日志都没有 Traceback 和非有限值，warnings 里没有键，compute-apps 表里一直只有接力的 worker。按数据源的训练 loss 里代码只有 0.70–0.82 nats/token，'
          '代码验证在 A 臂只降 0.0009、在 B 臂还升 0.0009。201 篇干净英文文档（check_0140_dd201.py，CPU fp32，与 12-28 同一条路径，前 32 篇逐项复现）：阶段 1 结束时我们 '
          '0.8276、DataDecide-300M 最终版 0.8117，差 +0.0159 ± 0.0023 bits/byte（1.96%）；DataDecide-530M 最终版（上界，只作描述）0.7645。退火期间验证的判法登记为：'
          '第 23000 步只记录（非有限值或比第 22889 步高 0.01 以上照样报警），从第 23500 步起和上一次比，平均升 0.0016 以上、连续两次升或比此前最低高 0.0016 以上算报警，报警只告诉用户、不自动停。' + RT + '。不改训练。')
r = r[:j] + bullet + r[j:]
open(B + 'REPORT.md', 'w', encoding='utf-8').write(r)
m = open(B + 'README.md', encoding='utf-8').read()
REPM = [
 ('最近一次上传（2026-12-30 01:05 前后）时，阶段 1（24B token，22,889 步）已于 12-29 22:35 结束（22:40 检查时；第 22889 步已评测并存盘），接力 v2 正在跑退火前的 A/B 对照（A 臂）',
  '最近一次上传（2026-12-30 %s 前后）时，阶段 1（24B token，22,889 步）已于 12-29 22:35 结束，接力 v2 正在跑退火前的 A/B 对照（A、B 两个臂已跑完，A_rep 臂在跑）' % UPT),
 ('红队原文 `agents/redteam/rt_check_2240.md`。 |',
  '红队原文 `agents/redteam/rt_check_2240.md`。12-30 01:40 检查：`check_0140_dd201.py`（DataDecide 最终版在 did201 的 201 篇干净文档上的 CPU fp32 逐篇打分，'
  '转换部分原样执行 `check_1415_ddconv.py`）和 `run_dd201_0140.sh`；报告 `agents/reports/2026-12-30_0140.md`，红队原文 `agents/redteam/rt_check_0140.md`。 |'),
 ('12-29 02:35、06:40、10:45、14:50、19:00、22:40（阶段 1 结束） |', '12-29 02:35、06:40、10:45、14:50、19:00、22:40（阶段 1 结束），12-30 01:40 |'),
]
for a, b in REPM:
    assert m.count(a) == 1, a[:60]
    m = m.replace(a, b)
open(B + 'README.md', 'w', encoding='utf-8').write(m)
print('REPORT.md and README.md updated; RT =', RT[:40], '| upload time', UPT)
