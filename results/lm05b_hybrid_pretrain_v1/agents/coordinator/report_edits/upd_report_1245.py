import sys
# 2026-12-30 12:45 check: update REPORT.md and README.md of the upload package (exact one-time replacements; asserts each
# target once). argv: RT (red-team clause for the REPORT bullet), UPT (upload time, HH:MM)
B = '/home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/'
RT = sys.argv[1] if len(sys.argv) > 1 else '【红队】'
UPT = sys.argv[2] if len(sys.argv) > 2 else '15:30'
r = open(B + 'REPORT.md', encoding='utf-8').read()
ITEM18 = ('\n18. **第二次退火测量（12-30 12:45，第 12 节）。** 第 24500、25000 步的平均验证各比上一次低 0.0042、0.0037，判法下正常，已比阶段 1 末低 0.0137；'
          '两次都没有领域高 0.003 以上。英文几乎回到阶段 1 末（只高 0.0011）；代码仍在升（比阶段 1 末高 0.059，按学习率归一的单位涨幅不再变小）。'
          '第 25000 步检查点的测量：0.95 程序第 5 次走、四条判据都满足；h11 回到它的线下；两段计入后第一次能判的几条都没触发；'
          'L03 的 11:15 贡献线连续第二次满足，登记的加测已在做（第 117 通道的分解放在 16:50 那次）。口径 (c) 代码、数学、中文那一半的对照方案写成草案交用户定。'
          '测量链让训练慢了约 0.04%。全部只测量，不改训练。')
A17 = '\n17. **第一次退火测量（12-30 08:35，第 12 节）。'
i = r.find(A17); assert i >= 0 and r.count(A17) == 1
j = r.find('\n', i + 1); assert j > i
r = r[:j] + ITEM18 + r[j:]
REP = [
 ('更新时间：2026-12-30 11:15（北京时间）', '更新时间：2026-12-30 %s（北京时间）' % UPT),
 ('（最近一次 12-30 08:35）', '（最近一次 12-30 12:45）'),
 ('（2026-12-27 01:30 起，12-30 08:35 更新）', '（2026-12-27 01:30 起，12-30 12:45 更新）'),
]
for a, b in REP:
    assert r.count(a) == 1, a[:60]
    r = r.replace(a, b)
anchor = '- **第一次退火测量（12-30 08:35）**：'
i = r.find(anchor); assert i >= 0 and r.count(anchor) == 1
j = r.find('\n', i)
bullet = ('\n- **第二次退火测量（12-30 12:45）**：第 24500 步平均 0.94194、第 25000 步 0.93820（各比上一次低 0.0042、0.0037），判法下正常；lr/scale 0.469、0.393，'
          '和 1-sqrt 一致。代码验证 0.98810 → 0.99087 → 0.99333（各高 0.0028、0.0025，没到记录线）；英文 0.85470 → 0.85182 → 0.84862。'
          '三条测量链 12:46:45–13:35:55、L03 的加测 13:38:39–13:46:08 跑完（只用 CPU，compute-apps 一直只有训练的两个 worker），结果由结果分析智能体整理：'
          '0.95 程序第 5 次走、四条判据都满足、只记录；单头基线跑了 h0、h5，h11 回到线下；汇聚、单头“千步涨幅更大”、heads (iii) 第一次按两段判，都没触发；'
          'L03 的 11:15 贡献线连续第二次满足，登记的 (24000, 25000) 一段 logit6 已低于 3% 的线；500 步那段的标记只作描述。'
          'N = 26000 那套派生文件和第 117 通道的分解（新代码）在容器和实例上核对一致，审过后放进 lm05b_agents。'
          '口径 (c) 代码、数学、中文那一半的对照方案（agents/proposal_c_code_1245.md）交用户定，定之前不打分。测量链期间吞吐慢约 0.04%。' + RT + '。不改训练。')
r = r[:j] + bullet + r[j:]
open(B + 'REPORT.md', 'w', encoding='utf-8').write(r)
m = open(B + 'README.md', encoding='utf-8').read()
REPM = [
 ('最近一次上传（2026-12-30 11:15 前后）时，', '最近一次上传（2026-12-30 %s 前后）时，' % UPT),
 ('第一次退火测量（第 24000 步）已做完：', '第一次、第二次退火测量（第 24000、25000 步）已做完：'),
 ('L03 的加测 `agents/check_a25000_l03x.sh`；红队原文 `agents/redteam/rt_check_0835.md`。 |',
  'L03 的加测 `agents/check_a25000_l03x.sh`；红队原文 `agents/redteam/rt_check_0835.md`。12-30 12:45 检查：第二次退火测量（N = 25000）的结果在报告 '
  '`agents/reports/2026-12-30_1245.md` 第 4 节；为 N = 26000 生成的 28 个 `agents/check_a26000_*` 文件和清单 `agents/derive_anneal/MANIFEST_a26000.txt`；'
  '第 117 通道的分解 `agents/check_a26000_l03.py`、`agents/check_a26000_l03c.sh`（派生程序 `agents/derive_anneal/mk_l03c117.py`）；'
  '口径 (c) 代码、数学、中文那一半的对照方案 `agents/proposal_c_code_1245.md`；红队原文 `agents/redteam/rt_check_1245.md`。 |'),
 ('12-30 01:40、04:30、08:35 |', '12-30 01:40、04:30、08:35、12:45 |'),
]
for a, b in REPM:
    assert m.count(a) == 1, a[:60]
    m = m.replace(a, b)
open(B + 'README.md', 'w', encoding='utf-8').write(m)
print('REPORT.md and README.md updated; RT =', RT[:40], '| upload time', UPT)
