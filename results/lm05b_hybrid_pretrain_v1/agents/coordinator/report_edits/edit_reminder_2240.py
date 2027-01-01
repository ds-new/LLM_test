# Applies the 19:00 red team's findings (rt_check_1900.md: important 1-3, minor 1-8, 11-13) to the stage-1-end reminder
# draft; exact replacements, each must match once. Writes next_check_2240_draft2.txt.
import sys
s = open('next_check_2240_draft.txt').read()
R = [
 # header: sh2 echo check (minor 13) and the derivation first, validation first (important 2)
 ("先看 typeof sh2；丢了就照容器里 /home/claude/sync/browser_helpers.js 重建（JupyterLab 标签页若已关，按该文件开头的写法重新打开）。等链跑完时用容器里的 sleep，少用浏览器轮询。",
  "先看 typeof sh2，再跑一条只回显的命令（如 date）；JupyterLab 标签页上的“服务器连接错误”对话框 19:00 时一直在，但 sh2 和 contents API 都正常，不用点它；丢了或终端的 WebSocket 连不上，就照容器里 /home/claude/sync/browser_helpers.js 重建（JupyterLab 标签页若已关，按该文件开头的写法重新打开）。等链跑完时用容器里的 sleep，少用浏览器轮询。三件事都确认后，第一步就派生脚本，不用等部署：先核对实例上 mk_2240.sh、mk_2240_new.py 的 sha256 前 16 位是 @@MK2240@@、@@MK2240NEW@@（与上传包和决定单一致；占位都已填，两个脚本见到 @@ 都会拒绝运行），然后 bash mk_2240.sh HH:MM（HH:MM 取 metrics.jsonl 里第 22889 步验证记录的时刻）和 python3 mk_2240_new.py。这两个脚本只写文件，只用 sed、grep、bash -n 和 python3 的 ast，不 import lm05b、不碰 GPU；派生出的 check_2240_val.py、check_2240_rec.py、check_2240_tput.py 也只 import json、math、statistics、numpy、datetime。派生的 check_2240_* 与容器里照同样做法派生的逐个核对哈希。然后马上判验证（第 3 项：报警时要先结束接力的 bash 主进程，越早越好，最好在部署、打分和 A 臂之前），再做第 1、2、4 项；只有第 5 项起的链 A–F 和任何 import lm05b 的脚本要等第 5 项的条件。"),
 # item 1: adesc time (minor 11), red-team window, wandb (minor 12)
 ("20:22 另有一次轻量的只读描述脚本 check_1900_adesc.py", "20:23:32 另有一次轻量的只读描述脚本 check_1900_adesc.py"),
 ("红队只读 GET @@RT_START@@–@@RT_END@@（不进安静窗）", "红队只读 GET 20:33:15–20:48:40（不进安静窗）"),
 ("wandb 最后一包（时间晚于第 22889 步评测的那一包；打包每 30 分钟一次）。",
  "wandb 最后一包（时间晚于第 22889 步评测的那一包；打包每 30 分钟一次）；接力的 A/B 臂和退火也记到 wandb 的 lm05b 项目（relay_v2/configs/train/a800x2_anneal_ab_v2.yaml 的 wandb_project lm05b、wandb_mode auto），A 臂若已开始，看离线目录里有没有它的 run（wandb_pack.log 里 lm05b 的 run 数从 3 变 4 要等下一包）。"),
 # item 2: the idle check repeats while the relay runs (important 3); phase stays waiting while it waits (minor 1)
 ("最多等 GPU_FREE_WAIT_MIN = 30 分钟，超时就停在 stage1_done 之前）→ 查 2 张卡可见",
  "最多等 GPU_FREE_WAIT_MIN = 30 分钟，超时就停在 stage1_done 之前；等的时候接力只写 relay.log（“end of stage 1: GPUs or training not idle, waiting up to 30 min: …”），不改 relay_status.json，所以阶段 1 已结束而 phase 仍是 waiting、message 仍是 stage 1 running 的情况最长约 35 分钟，这时看 relay.log 最后几行）→ 查 2 张卡可见"),
 ("phase 若是 stopped：读 message 和 relay.log，写进报告、告诉用户，不自己重启接力，检查照做。",
  "phase 若是 stopped：读 message 和 relay.log，写进报告、告诉用户，不自己重启接力，检查照做（代码状态按第 5 项的哈希判）。同样的 GPU 空闲检查接力还会在给第 22889 步和每个臂打分前（relay_after_stage1_v2.sh 第 211 行 score()）、每个臂和退火开始前（第 143 行 run_stage）各做一次，deploy_v31_gated.py 不带 --no-gate 时也先查 busy_state；每次最多等 30 分钟，超时的后果：阶段 1 结束时接力停；打分时记 ok=no、A/B 决定按登记退回、A 臂在 32 篇上的降幅就没有了；臂开始时该臂失败。所以“检查只用 CPU、检查进程不能出现在 compute-apps 表里”在接力运行期间的每一次检查都适用（第 22889 步的打分和 A 臂开始很可能正落在这次链 A–F 刚开跑的几分钟里）。"),
 # item 3: val labels (minor 4)
 ("check_2240_val.py 由 mk_2240.sh 派生（S、P、P2 = 22889、22000、21000，N 留在 22889：之后是退火，阶段 1 的拟合不给下一步的线）。",
  "check_2240_val.py 由 mk_2240.sh 派生（S、P、P2 = 22889、22000、21000，N 留在 22889：之后是退火，阶段 1 的拟合不给下一步的线）；它印的 “1000-step drop … / 2000-step drop …” 实际是 889 步和 1889 步（22000 → 22889、21000 → 22889），末段 “lines for 22889 …”（N = S，预测降幅 0、线是 v + 0.0016）没有意义，不用。"),
 # item 4: preview of the next ALERT pair and the 22410 record (minor 7)
 ("22672–22889 只有约 22 条记录、不是完整段）",
  "22672–22889 只有约 22 条记录、不是完整段；预告：21772–22071、22072–22371 两段 19:00 之后都已完整，红队 20:48 按四位小数算是 2.6869、2.6883，都不低于 2.6860，所以这次会新印 (21772, 22071)/(22072, 22371) 这一对，按规则照报，提醒只是要看；第 22410 步有 1 条梯度 0.1663 超过裁剪阈值，规则 (3) 是每 100 步超过 2 条才提醒）"),
 # item 5: code state by hashes (minor 1), CPU-only readings (important 3), no mk step here (important 2), qkall (minor 2), norm (minor 5, 10)
 ("5. 读 step_00022889：先等接力部署完 v3.1 再跑任何 import lm05b 的脚本——检查脚本都是 sys.path.insert(0, '/root/autodl-tmp/lm05b')，部署中途 import 可能读到一半新一半旧的代码。条件：relay_status.json 的 phase 已到 deployed 或之后（preflight_ok、score、ab_A……）；若接力停在 deployed 之前（stopped），代码还是旧版，照做并写明。开跑前记下 /root/autodl-tmp/lm05b 里 lm05b/config.py、lm05b/model/gdn.py、lm05b/data/loader.py、lm05b/train.py 的 sha256 前 16 位，与 deploy_v31_gated.py 的表对照（v3.1：915b43eef8b31e5a、d135de36e2a4db15、700d1ff483b2a982、bc5f138b2b11ead7；阶段 1 用的旧版：02316aaab60162b1、84a7c82b24dfb958、e40eca674cdb92bc、95716f6396ca54bd）；v3.1 对 gdn.py 只加诊断分支、对 loader.py 只给 Batch 加 sources 字段、对 config.py 只加 qk_gain_wd（默认 0）和 source_loss_interval，前向和 TokenSource 不变，测量应不受影响。所有检查只用 CPU：开跑前和开跑后各看一次 nvidia-smi --query-compute-apps=pid,used_memory --format=csv，检查进程不能出现在里面（接力把表里任何进程都算作忙）；命令行里不能出现 -m lm05b.train、run_train.sh。然后 bash mk_2240.sh HH:MM（HH:MM 取 metrics.jsonl 里第 22889 步验证记录的时刻）和 python3 mk_2240_new.py（这两个脚本 19:00 已写好、红队看过、上传包里有一份；先核对实例上的哈希与上传包一致，并把 mk_2240.sh、mk_2240_new.py 里的 @@ 占位确认已填），派生的 check_2240_* 与容器里照同样做法派生的核对哈希。链 A–F 同 19:00：",
  "5. 读 step_00022889：链 A–F 和任何 import lm05b 的脚本要等代码状态清楚再跑——检查脚本都是 sys.path.insert(0, '/root/autodl-tmp/lm05b')，部署中途 import 可能读到一半新一半旧的代码。以四个文件的哈希为准，不以 phase 为准：记下 /root/autodl-tmp/lm05b 里 lm05b/config.py、lm05b/model/gdn.py、lm05b/data/loader.py、lm05b/train.py 的 sha256 前 16 位，与 deploy_v31_gated.py 的表对照（v3.1：915b43eef8b31e5a、d135de36e2a4db15、700d1ff483b2a982、bc5f138b2b11ead7；阶段 1 用的旧版：02316aaab60162b1、84a7c82b24dfb958、e40eca674cdb92bc、95716f6396ca54bd）。四个全是 v3.1 且 phase 已到 deployed 或之后（preflight_ok、score、ab_A……）→ 照做（v3.1 对 gdn.py 只加诊断分支、对 loader.py 只给 Batch 加 sources 字段、对 config.py 只加 qk_gain_wd（默认 0）和 source_loss_interval，前向和 TokenSource 不变，测量应不受影响）；接力已停（stopped）而四个全是阶段 1 版 → 旧代码，照做并写明；四个混合、或 deploy.log 里有 PARTIALLY（接力会停在 “PARTIALLY deployed, the code is mixed”）→ 不跑任何 import lm05b 的脚本，告诉用户（接力的提示是重跑 deploy_v31_gated.py 再重启接力，这要用户决定）；还没部署（phase waiting 或 stage1_done）→ 用容器里的 sleep 等，每 5 分钟看一次。stopped 不等于旧代码：部署后 preflight 失败也记 stopped，那时已是 v3.1。所有检查只用 CPU，这条在接力运行期间一直适用（见第 2 项）：开跑前看一次 nvidia-smi --query-compute-apps=pid,used_memory --format=csv；开跑后约 2 分钟（链 B 的 ablate3、链 A 的 ext_diag 已在做前向）再看一次；链 D 的 did201 开始后再看一次；检查进程不能出现在表里——一旦出现，立刻结束那条链（只停自己起的进程），记进报告，再看 relay.log 有没有在等 GPU 空闲；命令行里不能出现 -m lm05b.train、run_train.sh。链 A–F 同 19:00："),
 ("check_0600_qkall.py 21000 22000 22889、", "check_2240_qkall.py 21000 22000 22889（mk_2240.sh 派生：两段的涨幅按每千步折算后判 5%，打印的是原始涨幅）、"),
 ("norm 组 sqrt(sum v) 涨 11.3%，按 889 步折算的线是涨 25% × 0.889 ≈ 22.2%；100 步梯度均值线 0.2）。",
  "norm 组 sqrt(sum v) 涨 11.3%，按 889 步折算的线是涨 25% × 0.889 = 22.225%；100 步梯度均值线 0.2；19:00 那次 norm 组的上涨主要来自 final_norm（+13.6%）和 L23 input_norm（+35%，现排 norm 组第二），这次也看一下 L23 input_norm，只作测量）。"),
 # item 6: logit6 scales itself (important 1); exact lines (minor 5); extsum label (minor 4); heads flags; h5 below its line (minor 8)
 ("   - (4a)：某层 20 条序列 head-max 均值或 p99.9 这 889 步涨 > 2.667%（= 3% × 0.889），或全局最大涨 > 1.334（= 1.5 × 0.889），就加测。",
  "   - (4a)：check_0850_logit6.py 印的涨幅已经是按 1000/(b − a) 折算的每千步值（它的 per = 1000/(b − a)），它的 flag 列就是登记的判定（比 3%、1.5；> 5% 是 08:41 的采用线），不要再拿它印的数去比 2.667%；要按原始 889 步涨幅判，就用它印的两步水平值自己算，再比 2.667%（= 3% × 0.889）、1.3335（= 1.5 × 0.889）。两种算法结论相同；触发就加测。"),
 ("（第 22000 步 28.7，中文；20 条序列的全局最大 30.31 只并列报）。",
  "（第 22000 步 28.7，中文；20 条序列的全局最大 30.31 只并列报）。日志印的上界落在 9.356–9.357 或 7.102–7.103 时，用 check_2155_qkchan2.py 同样的算法从两个检查点取不四舍五入的上界，按比值 > 1.04445 判（第 22000 步的真实上界在 [8.9575, 8.9585)、[6.7995, 6.8005)，对应的线在 9.3557–9.3567、7.1017–7.1028）。"),
 ("   - 14:40 的线：固定序列最大值这 889 步涨 > 2.667，或水平 > 40（第 22000 步 34.3）。",
  "   - 14:40 的线：固定序列最大值这 889 步涨 > 2.667，或水平 > 40（第 22000 步 34.3）；extsum 印的 “largest 1000-step rise” 是 22000 → 22889 的原始变化，就按 2.667 比。"),
 ("第 22889 步按 889 步涨 ≥ 0.0267 算。", "第 22889 步按 889 步涨 ≥ 0.02667（= 0.03 × 0.889）算。"),
 ("（check_2240_heads.py 已把 (iii) 的两条按 1000/889 折算）。", "（check_2240_heads.py 已把 (iii) 的两条按 1000/889 折算后再比 0.03，它印的标记就是这条判定）。"),
 ("单头基线的线（head 0 0.8675、head 5 0.8665 都已越过，照跑；",
  "单头基线的线（head 0 0.8675、head 5 0.8665 都已越过，照跑；h5 第 22000 步 0.8670，只比线高 0.0005，第 22889 步很可能到线下，到线下也照跑：变量集保持 floorall_h0,zero_h0,floorall_h5,zero_h5，只是测量；"),
 # item 7
 ("ab6_2240_vars.txt 在链 C 读它之前写好（h11、h4、h14 到线才加）。",
  "ab6_2240_vars.txt 在链 C 读它之前写好（保持 floorall_h0,zero_h0,floorall_h5,zero_h5，h5 到线下也不删；h11、h4、h14 到线才加）。"),
 # item 8: which reread2 line (minor 6)
 ("（mk_2240_new.py 写好：(a) 改为在相邻的已打分检查点 (x, y)、y − x ≤ 1000 上做，所以 (22000, 22889) 这一对是登记的主检验）。",
  "（mk_2240_new.py 写好：(a) 改为在相邻的已打分检查点 (x, y)、y − x ≤ 1000 上做，所以 (22000, 22889) 这一对是登记的主检验）。读 reread2_2240.log 里 “==== as of 22889” 一节的 (22000 → 22889) 那一行；“as of 22000” 一节里 (21000 → 22000) 也会标成 registered primary test（b2 == S），那是 19:00 结果的复现，与 +0.1153 ± 0.0210 对一下，作为 replay 延长到 22889 后的一致性核对。"),
 # item 11: wandb for arm A (minor 12)
 ("那次核对：A 臂的降幅和 warnings、B 臂是否已开始、磁盘（退火最低点约 7.9 GiB）、接力的显存与吞吐；不改训练。",
  "那次核对：A 臂的降幅和 warnings、B 臂是否已开始、磁盘（退火最低点约 7.9 GiB）、接力的显存与吞吐、A 臂在 wandb 离线目录里有 run 并进了下一包（lm05b 的 run 数从 3 变 4；下载事项照旧告诉用户）；检查进程照样只用 CPU；不改训练。"),
]
for a, b in R:
    n = s.count(a)
    assert n == 1, (n, a[:80])
    s = s.replace(a, b)
open('next_check_2240_draft2.txt', 'w').write(s)
left = sorted({s[i:s.index('@@', i + 2) + 2] for i in range(len(s)) if s.startswith('@@', i) and (i == 0 or s[i - 1] != '@') and s.find('@@', i + 2) > 0})
print(len(s.encode()), 'placeholders:', s.count('@@') // 2, left)
