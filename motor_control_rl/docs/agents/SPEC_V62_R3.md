# v6.2 第三轮规格：三件补充（决策智能体，2026-12-17 19:25）

依据：验收智能体第二轮交付说明 `DELIVERY_verify_r2.md` §9、§10，计划审查 `REVIEW_V62.md` §C（S5）、M9。规则与第二轮相同（测试密钥、无 GPU、不连服务器、`-B`、不留 `__pycache__`、只删自己本次新生成的 `rl/releases` 文件、预注册保持草稿、改判据的条目标"待用户确认"并列入 `pending_human`）。文件归属与第二轮相同：`rl/autodl/` 归框架智能体；`rl/v6/{gate,collect,stages,outputs,stats62,stats,settings,prereg,audit}.py` 与对应测试归验收智能体；`rl/v6/{eval,dist,diag,prepilot,rejudge}.py`、`rl/harness/client.py` 归评测智能体。跨文件的接口经 main 转达。交付说明各写一节追加到自己的第二轮交付说明末尾（标题"第三轮"）。

## R3-1 链路保真检查要能查出"adapter 没挂上"（待用户确认）

问题：现在的判定只看"服务端贪心输出 对 带 adapter 的参考"的总一致率。adapter 没挂上时，服务端输出的是起点模型的回答；在这段回答上做教师强制，带 adapter 的参考只在少数决策位置（例如倍率那几个 token）与它不同，总一致率仍会很高。先导 failed 不可重跑，而 adapter 没挂上时 post = pre，G1 必然 failed。

改法（框架智能体实现判定，验收智能体实现登记值、条文与验收）：
- 带 adapter 的检查必须做对照前向（`R2_CHAIN_CHECK_CONTRAST` 在正式阶段不得为 0；`settings.chain_env` 钉死）。
- 记"分歧位置"= 两份参考（带 adapter、只有起点模型）首选 token 不同的位置。新增两条判据，与总一致率并列，三条都满足才通过：
  1. 分歧位置数 ≥ `CHAIN_EFFECT_MIN_POSITIONS`；
  2. 分歧位置上服务端输出与带 adapter 的参考一致的比例 ≥ `CHAIN_EFFECT_MIN_RATE`。
- 两个下限与总一致率下限一样没有默认值：`settings.CHAIN_EFFECT_MIN_POSITIONS = None`、`CHAIN_EFFECT_MIN_RATE = None`，列入 `prereg.pending()`（先导前在 GPU 上实测后登记）；`chain_check check` 加必填参数（给了 adapter 时），环境变量 `R2_CHAIN_CHECK_EFFECT_MIN_RATE`、`R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS` 由 `settings.chain_env` 按登记值给出。
- check.json 与 history.jsonl 增加：`effect_positions`、`effect_agree`、`effect_rate`、`effect_min_rate`、`effect_min_positions`（只加键）；不达标的原因在 `message` 里写明是哪一条。只测起点模型（无 adapter）的检查不适用这两条。
- 验收端：带 adapter 的评测的 check.json 必须含这五个键，下限等于登记值，判定可由两份 JSON 重算。
- 条文写进 `eval.chain.fidelity_check`，标"待用户确认（第三轮）"。不达标的后果沿用第二轮的 on_fail（基础设施问题、不计入先导判据、不许重新训练、同一 adapter 重起服务再查、全部披露）。
- 先导前检查工具的用法里提醒：P2 对带 adapter 的模型评测之前，先看 P1 对同一 adapter 的 check.json（评测智能体只需在 `PREPILOT_USAGE.md` 加一句，不改代码）。

## R3-2 评测台账：同一模型换实验目录重评要留痕（S5）

问题：温度 1 的评测不可复现，同一 adapter 换一个实验目录再评一次等于重掷；验收端在一个包之内看不到。pre 评测同理（把 pre 重掷到低值会抬高 Δr）。

改法（框架智能体实现写入，验收智能体实现收集与核对）：
- 实验目录之外的只追加文件：`$R2_EVAL_JOURNAL`（缺省 `/root/autodl-tmp/r2-journal/eval_journal.jsonl`，目录不存在就建）。正式阶段不得把它指到实验目录之内。
- `pipeline.evaluate_runtime_lora` 每次**实际启动一遍评测**（原口径那一遍、分布口径那一遍各算一次；因幂等而跳过的不记）之前追加一行：`time`（UTC）、`event='eval_start'`、`experiment`（实验目录的绝对路径）、`name`（评测目录名，分布口径带 -t1）、`splits`、`mode`（legacy / dist）、`stage` 与 `condition`（评测身份里的）、`training_seed`、`base_sha256`、`adapter_sha256`（无则 null）、`eval_set_sha256`（每个 split 的评测清单文件摘要）、`prereg_sha256`、`run_id`、`resumed`（该评测目录在启动前是否已有部分结果）。评测完成后追加 `event='eval_done'`（同样的标识字段）。`rejudge` 与 `prepilot` 不记（它们不是正式评测）。
- 正式收集把整份台账带回（文件可能含别的实验的行，全部带回）。
- 验收端：包里的每一份模型评测都必须能在台账里找到 `eval_start` 与 `eval_done`；对同一组（`eval_set_sha256`、`base_sha256`、`adapter_sha256`、`mode`、`name` 去掉实验目录后的标识）如果台账里出现了**不止一个实验目录**，或同一实验目录里出现了 `resumed=false` 的重复启动，验收拒绝并列出这些行。续跑（`resumed=true`）不算重复。验收报告里写出台账的总行数与本包相关的行。
- 条文：写进 `eval` 下新的一条（披露与核对规则），标"待用户确认（第三轮）"；并写明局限——台账没有签名，持有服务器写权限的人可以删改，它防的是差错与事后说不清，不防蓄意伪造。
- 彩排用测试密钥，评测清单摘要不同，不会与正式评测混淆；这一点写进条文。

## R3-3 原始 Qwen3-4B 的评测入口（待用户确认其解释）

背景：v6 的 `eval.prompt` 写"基座在 hi/lo/mf 三种提示下各评一次"。v6 里"基座"就是 RL 的起点；v6.2 的起点是 π_SFT，流水线的 pre-hi/lo/mf 评的是 π_SFT。条文要写明两层意思：(1) v6 条文里"基座"在 v6.2 下由起点模型 π_SFT 承接（pre-* 评测，原口径与分布口径）；(2) 另把原始 Qwen3-4B-Instruct-2507（SFT 之前）在三种提示下的评测列为必报的背景项，用来说明 SFT 热启动本身贡献了多少。

改法：
- 登记原始基座的内容摘要：`settings.RAW_BASE_SHA256 = 'bf52aea4…'`——完整值取自 π_SFT v3 合并目录 MERGE_INFO 的 base_digest；云端没有完整值就设为 None 并列入 `prereg.pending()`（名字 `raw_base_sha256`），由 main 在下次开机时读出后登记。
- 框架智能体：`pipeline` 增加评原始基座的路径——环境变量 `R2_RAW_BASE_PATH` 指向原始基座目录；评测身份新增阶段 `raw`（标签 `raw-hi`、`raw-lo`、`raw-mf`；无 adapter；基座摘要 = 原始基座的内容摘要，由 `base_digest` 同一函数对 `R2_RAW_BASE_PATH` 计算）；服务按该路径起、不挂 adapter；不做链路检查（无 adapter）。只做原口径（温度 0、每题 1 答）。
- 验收智能体：`stages.main_stage` 在 pre-* 之后评 `raw-hi/lo/mf` 的 test（只 test，不评 dev、OOD）；`collect` 收、`verify` 要求三份都在、身份阶段为 raw、基座摘要等于登记值、policy 为 openai；结果进 `rq1` 之外的背景报告（成功率三项，不参与任何检验）。先导阶段不评原始基座。
- 评测智能体：`eval.py` / 清单若对阶段名有白名单，请放行 `raw`；汇总照常。
- 条文标"待用户确认（第三轮）"。

## 不在本轮
- 定稿、冻结、打包；任何 GPU 运行。
- `adapter_effect` 的两个下限与总一致率下限的数值（P1 实测后登记）。

## R3-4 冒烟不得在正式密钥的部署里跑（19:30 追加）

背景：冒烟阶段会让冒烟 adapter 在 15 道 dev 题上评一次。12-10 的三次冒烟因此在正式 dev 题上留下了模型读数，事后不得不更正时间声明。v6.2 的彩排改在测试密钥的部署里做（全尺寸、零开关）。

改法：
- 验收智能体：登记正式密钥的指纹 `settings.FORMAL_KEY_FINGERPRINT`（16 位十六进制，评测清单里的 `key_fingerprint` 字段，不是秘密）。云端没有这个值，先设 None 并列入 `prereg.pending()`（名字 `formal_key_fingerprint`），由 main 下次开机时从正式部署的评测清单读出后登记；条文写进 `eval` 或 `pilot_gate` 下合适的位置（"冒烟与彩排只在测试密钥的部署里做；正式密钥的部署不运行 smoke"）。
- 框架智能体：`R2_TASKSET=v6` 下 `smoke` 阶段启动时，若本机密钥算出的指纹等于登记的正式指纹，拒绝并提示"冒烟只在测试密钥的部署里做（见 README v6.2 修订）"；登记值为 None（草稿）时冒烟照常可跑（云端测试不受影响），但 `require_final` 之后登记值不会是 None。指纹的算法用评测清单生成时同一个函数。
- 不涉及判据，不需要用户确认；在给用户的清单里作为"仅告知"。

## 第三轮的磁盘事项（不改代码）
- 框架智能体第二轮算出：主实验单个运行启动前要求空闲 50.4 GB；跑完先导、主实验、seeds 全部运行需要约 66 GB；服务器现有约 63 GB。清理旧探索产物由 main 在下次开机时列清单、经用户同意后做（E6 的检查点在探索性续跑之前不能删）。预检常数不改。
