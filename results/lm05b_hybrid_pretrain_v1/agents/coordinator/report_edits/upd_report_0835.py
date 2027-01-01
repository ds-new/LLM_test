import sys
# 2026-12-30 08:35 check: update REPORT.md and README.md of the upload package (exact one-time replacements; asserts each
# target once). argv: RT (red-team clause for the REPORT bullet), UPT (upload time, HH:MM)
B = '/home/claude/upload_pkg/results/lm05b_hybrid_pretrain_v1/'
RT = sys.argv[1] if len(sys.argv) > 1 else '【红队】'
UPT = sys.argv[2] if len(sys.argv) > 2 else '11:30'
r = open(B + 'REPORT.md', encoding='utf-8').read()
ITEM17 = ('\n17. **第一次退火测量（12-30 08:35，第 12 节）。** 第 23500、24000 步的平均验证都比上一次低约 0.0037，判法下正常，已比阶段 1 末低 0.0058'
          '（第 24500 步提前看又低 0.0042）；代码验证一路升（第 24000 步比阶段 1 末高 0.054，升幅在变小；很可能因为退火的代码源是合成代码，没有单独核实），'
          '按判法记下、单独看；英文在第 24000 步开始回落（第 24500 步仍比阶段 1 末高 0.0043）。用 04:30 写好的派生脚本测了第 24000 步的检查点：'
          '0.95 程序第 4 次走，前三条判据满足，第四条按均值满足、把代码的领域记录也算进去就不满足（两种读法都告诉用户，推荐接受，不改训练）；'
          'h11 到了单头基线的线；logit6 给 L03 标了 (4a)，照登记的 QK 加测内容写了 check_a25000_l03x.sh，红队审过，12:45 那次链跑完后跑。'
          '测量链让训练慢了约 0.09%（两条重链同时跑时约 0.16%）。全部只测量，不改训练。')
A16 = '\n16. **A/B 决定和退火开始（12-30 04:30'
i = r.find(A16); assert i >= 0 and r.count(A16) == 1
j = r.find('\n', i + 1); assert j > i
r = r[:j] + ITEM17 + r[j:]
REP = [
 ('更新时间：2026-12-30 06:20（北京时间）', '更新时间：2026-12-30 %s（北京时间）' % UPT),
 ('（最近一次 12-30 04:30）', '（最近一次 12-30 08:35）'),
 ('（2026-12-27 01:30 起，12-30 04:30 更新）', '（2026-12-27 01:30 起，12-30 08:35 更新）'),
]
for a, b in REP:
    assert r.count(a) == 1, a[:60]
    r = r.replace(a, b)
anchor = '- **A_rep、A/B 决定和退火开头（12-30 04:30）**：'
i = r.find(anchor); assert i >= 0 and r.count(anchor) == 1
j = r.find('\n', i)
bullet = ('\n- **第一次退火测量（12-30 08:35）**：第 23500 步平均 0.94982、第 24000 步 0.94616（各比上一次低 0.0037），判法下正常；lr/scale 0.67326、0.5594，'
          '和 1-sqrt 一致；第 24500 步（10:41 提前看）0.94194，又低 0.0042。代码验证 0.95503 → 0.97850 → 0.98810，两次都按判法记下（第 24500 步 0.99087，'
          '只高 0.0028）；英文 0.85592 → 0.85689 → 0.85470 → 0.85181。三条测量链 08:36:39–09:45:40 跑完（只用 CPU，compute-apps 一直只有训练的两个 worker），'
          '结果由结果分析智能体整理：0.95 程序第 4 次走，前三条满足，第四条按均值满足、按严的读法不满足，两种读法都告诉用户、推荐接受；h11 到了单头基线的线，'
          '加跑了它的基线；logit6 给 L03 标了 (4a)（p99.9 每千步 +4.15%），11:15 的贡献线对 L03 也满足，加测照登记内容写成 check_a25000_l03x.sh（红队审过），'
          '12:45 那次链跑完后跑，第 117 通道的分解放进 N = 26000 那套；别的都没触发。测量链期间吞吐慢约 0.09%（两条重链同时跑时约 0.16%）。'
          'N = 25000 那套派生文件在容器和实例上各生成一份，逐字节相同，10:42 放进了 lm05b_agents。' + RT + '。不改训练。')
r = r[:j] + bullet + r[j:]
open(B + 'REPORT.md', 'w', encoding='utf-8').write(r)
m = open(B + 'README.md', encoding='utf-8').read()
REPM = [
 ('最近一次上传（2026-12-30 06:20 前后）时，阶段 1（24B token，22,889 步）已于 12-29 22:35 结束，A/B 对照按登记的规则选了 B 配比，退火 12-30 03:46 开始'
  '（到第 28612 步，约 12-31 03:15 结束）',
  '最近一次上传（2026-12-30 %s 前后）时，阶段 1（24B token，22,889 步）已于 12-29 22:35 结束，A/B 对照按登记的规则选了 B 配比，退火 12-30 03:46 开始'
  '（到第 28612 步，约 12-31 03:25 结束），第一次退火测量（第 24000 步）已做完' % UPT),
 ('红队原文 `agents/redteam/rt_check_0430.md`。 |',
  '红队原文 `agents/redteam/rt_check_0430.md`。12-30 08:35 检查：第一次退火测量（N = 24000）的结果在报告 `agents/reports/2026-12-30_0835.md` 第 4 节；'
  '为 N = 25000 生成的 28 个 `agents/check_a25000_*` 文件和清单 `agents/derive_anneal/MANIFEST_a25000.txt`；L03 的加测 `agents/check_a25000_l03x.sh`；红队原文 `agents/redteam/rt_check_0835.md`。 |'),
 ('12-30 01:40、04:30 |', '12-30 01:40、04:30、08:35 |'),
]
for a, b in REPM:
    assert m.count(a) == 1, a[:60]
    m = m.replace(a, b)
open(B + 'README.md', 'w', encoding='utf-8').write(m)
print('REPORT.md and README.md updated; RT =', RT[:40], '| upload time', UPT)
