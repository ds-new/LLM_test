import sys
# 2026-12-30 04:30 check: update REPORT.md and README.md of the upload package (exact one-time replacements; asserts each
# target once). argv: RT (red-team clause for the REPORT bullet), UPT (upload time, HH:MM)
B = '/home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/'
RT = sys.argv[1] if len(sys.argv) > 1 else '【红队】'
UPT = sys.argv[2] if len(sys.argv) > 2 else '06:00'
r = open(B + 'REPORT.md', encoding='utf-8').read()
ITEM16 = ('\n16. **A/B 决定和退火开始（12-30 04:30，第 12 节）。** A 的配比重跑一次（A_rep），英文去副本比 A 差 0.0038、五领域平均差 0.0022，和 A、B 之间的差一样大：'
          '400 步的臂本身就有这么大的波动。按登记的规则（A_rep 和 A 的英文去副本差超过 0.002 时，看五领域平均和领域护栏）选了 B 配比'
          '（英文高质量 0.165、中文 0.24、代码 0.23、数学 0.16、维基 0.205）。退火 12-30 03:46 开始，到第 28612 步；第 23000 步（退火开始后 111 步）'
          '平均验证比阶段 1 末高 0.0016（英文 +0.008、代码 +0.021、维基 −0.020，和换配比的方向一致），按登记的判法只记录、不报警。按 B 臂外推，'
          '退火后在 201 篇上约比 DataDecide-300M 差 0.58%（外推、偏保守）。')
A15 = '\n15. **退火前 A/B 对照的头两个臂和 201 篇参照'
i = r.find(A15); assert i >= 0 and r.count(A15) == 1
j = r.find('\n', i + 1); assert j > i
r = r[:j] + ITEM16 + r[j:]
REP = [
 ('更新时间：2026-12-30 02:46（北京时间）', '更新时间：2026-12-30 %s（北京时间）' % UPT),
 ('（最近一次 12-30 01:40）', '（最近一次 12-30 04:30）'),
 ('接力 v2 随后自动部署 patch v3.1，跑退火前的 A/B 对照：A、B 两个 400 步的臂已跑完（12-30 00:23、02:04 打完分），A_rep 臂在跑（约 03:46 打完分），'
  '之后选配比、跑 5,723 步退火（6B token，约 23.5 小时，约 12-31 凌晨结束）',
  '接力 v2 随后自动部署 patch v3.1，跑完退火前的 A/B 对照（A、B、A_rep 三个 400 步的臂，12-30 03:46 打完分），按登记的规则选了 B 配比，'
  '12-30 03:46 开始 5,723 步退火（6B token，约 23.5 小时，约 12-31 03:15 结束）'),
 ('（2026-12-27 01:30 起，12-30 01:40 更新）', '（2026-12-27 01:30 起，12-30 04:30 更新）'),
]
for a, b in REP:
    assert r.count(a) == 1, a[:60]
    r = r.replace(a, b)
anchor = '- **A、B 两个臂（12-30 01:40）**：'
i = r.find(anchor); assert i >= 0 and r.count(anchor) == 1
j = r.find('\n', i)
bullet = ('\n- **A_rep、A/B 决定和退火开头（12-30 04:30）**：A_rep 臂 03:45:19 跑完，第 23289 步平均 0.93080（英文 0.83508、中文 1.02905、代码 0.93754、'
          '数学 0.73214、维基 1.12019），英文去副本 0.81205、32 篇 0.84407；A_rep − A 在英文去副本上 +0.00385（评测抽样标准误 0.00015），五个领域全都差一点。'
          'ab_decide_v2.py 03:46:12 按规则 3 选 B（E 差 +0.0038 > 0.002；B 的五领域平均最低，最差的领域英文比 A 差 0.0036，不到 0.010），自己重算结果相同。'
          '退火同时开始（a800x2_anneal.yaml c8ba592c3156aaba 加 anneal_ab_B.yaml，从 step_00022889 接着跑，wandb run 4rr19ewx）；第 23000 步 lr/scale 0.86073'
          '（1-sqrt），平均验证 0.95351（比第 22889 步高 0.00157），只记录。数据盘剩 17.85 GiB，整段退火最低约 7.8 GiB。第一次退火测量检查（N = 24000）的'
          '派生程序 mk_anneal.py 和它生成的 28 个文件写好，' + RT + '，约 08:35 那次运行。不改训练。')
r = r[:j] + bullet + r[j:]
open(B + 'REPORT.md', 'w', encoding='utf-8').write(r)
m = open(B + 'README.md', encoding='utf-8').read()
REPM = [
 ('最近一次上传（2026-12-30 02:46 前后）时，阶段 1（24B token，22,889 步）已于 12-29 22:35 结束，接力 v2 正在跑退火前的 A/B 对照（A、B 两个臂已跑完，A_rep 臂在跑）',
  '最近一次上传（2026-12-30 %s 前后）时，阶段 1（24B token，22,889 步）已于 12-29 22:35 结束，A/B 对照按登记的规则选了 B 配比，退火 12-30 03:46 开始'
  '（到第 28612 步，约 12-31 03:15 结束）' % UPT),
 ('红队原文 `agents/redteam/rt_check_0140.md`。 |',
  '红队原文 `agents/redteam/rt_check_0140.md`。12-30 04:30 检查：退火测量的派生程序 `agents/derive_anneal/mk_anneal.py`（N 是参数；说明 NOTES.md、'
  '清单 MANIFEST.txt、容器测试 test_derive.py 在同一目录）和它为 N = 24000 生成的 28 个 `agents/check_a24000_*` 文件；报告 `agents/reports/2026-12-30_0430.md`，'
  '红队原文 `agents/redteam/rt_check_0430.md`。 |'),
 ('12-29 02:35、06:40、10:45、14:50、19:00、22:40（阶段 1 结束），12-30 01:40 |', '12-29 02:35、06:40、10:45、14:50、19:00、22:40（阶段 1 结束），12-30 01:40、04:30 |'),
]
for a, b in REPM:
    assert m.count(a) == 1, a[:60]
    m = m.replace(a, b)
open(B + 'README.md', 'w', encoding='utf-8').write(m)
print('REPORT.md and README.md updated; RT =', RT[:40], '| upload time', UPT)
