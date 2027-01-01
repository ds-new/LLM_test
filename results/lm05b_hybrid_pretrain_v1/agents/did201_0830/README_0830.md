# did201：退火终点在 201 篇干净英文文档上的比特/字节（脚本说明，2026-12-31 08:30）

数据与评测智能体交付。只写了脚本，在容器里自测过，没有在实例上运行。读实例只用了不走缓存的 contents API GET（08:4x–09:1x，共 10 次浏览器调用），没有写实例文件、没有用终端、没有起进程、没有碰 GPU。按 12-31 08:15 决定第 (5) 条，顺序是：完全副本检查 → 新打分脚本 → 红队审 → 上实例跑。

## 1. 文件

| 文件 | 做什么 |
|---|---|
| `check_0830_copy201.py`（sha256 前 16 位 ecf477c48c67e2a0） | 第 1 步：201 篇（did201.json 的 sel_clean）对全部 9 个数据源（阶段 1 五个、退火四个）的完全副本标记，写 `copy201_0830.json` |
| `check_0830_score201.py`（40b6c52cf0779a79） | 第 2 步：给一个检查点逐篇打分（`--ckpt DIR --name NAME`）、自检（`--selftest 22889`）、和 DataDecide-300M 配对（`--pair`） |
| `selftest/make_fake_0830.py` | 容器测试床：按实例目录结构造一个假的 /root/autodl-tmp |
| `selftest/run_tests_0830.py` | 容器测试（见第 8 节），结果在 `selftest/tests_0830.log` |
| `selftest/real_cols_0140.json` | 从实例只读取回的 01:40 逐篇值（dd201_0140 300M/530M 的逐篇列和 did201 第 22889 步），只给测试用 |

要上实例的只有两个脚本；README 和 selftest/ 不用上传。

## 2. 第 1 步的结论（已经用只读 GET 在浏览器里核对完）

**201 篇里没有一篇在任何数据源（含退火数据源）里有完全副本。去掉副本的子集就是这 201 篇本身，所以按 14:25 第 (4) 条，主结果用 201 篇。**

核对过程（实例上的文件，sha256 前 16 位）：

- did201.json `b2b71f084d1494ba`（108,522 B，12-29 23:55:41 最后写入，就是 22889 打分那次）；dedup_0720_28612.json `4526c0a86899a569`；它的选择缓存 dedup_en_sel_1820.npz `e1d6116cfedf80de`（12-29 00:21:25 建，9 个源，带 13-gram）。
- per_doc 有 3,769 篇，全部 shard 0，start 严格递增；npz 的 shard/start/dup 与 per_doc 逐项相同；npz 的数据指纹与 JSON 记的相同。
- sel_clean 的 201 篇：did201 的打分 token 数 = min(end − start, 1025) − 1（npz 的 end/start）201/201 相同，= per_doc 的 tokens 201/201 相同。
- 22889 的逐篇 NLL：did201（CPU fp32，单篇）÷ relay 的 s1_22889_dedup.json（GPU bf16，打包）在 0.99911–1.00079 之间，均值 0.999947，说明下标对得上。
- 字节：per_doc 的 bytes（逐 token 字节长度之和）和 dd201_0140 的 bytes（解码文本的 UTF-8 字节）200/201 相同，1 篇差 2 字节（合计 568,824 对 568,826，截断处的多字节字符）。配对一律用 dd201_0140 的字节，与 01:40 相同。
- 副本：sel_clean 的 201 篇在 npz 里没有一个源的位是 1（阶段 1 的位 0 篇，退火的位 0 篇）。npz 里有阶段 1 位的文档正好是 sel_dup 的 201 篇（两边对阶段 1 的判定一致）。只在退火源里有副本的区间内文档共 6 篇，都在 fineweb_edu_score4：文档 912、1767、2090、2464、3299、3458，都不在 sel_clean 也不在 sel_dup。sel_dup 里另有 30 篇在退火源里也有副本（与本任务无关）。这和 n_docs 的 207 = 201 + 6 对得上。
- 13-gram（只作描述，不进任何子集）：201 篇里有 21 篇的 13-gram 有一半以上在 9 个源的训练分片里出现过，44 篇在 0.2 以上，57 篇为 0，中位数 0.0217，最大 1.0。完全副本是登记的口径；近似重复是另一项待做的检查。

`check_0830_copy201.py` 在实例上会把上面这些从原文件再做一遍，并把结论写进 `copy201_0830.json`，配对脚本读这个文件决定主结果用哪组。

## 3. 两边的定义、文件、偏移

- **文件**：两边都是 `data/tok/fineweb_edu/meta.json` 的 val[0]，即 `part_0000/val_00000.bin`（uint16，5,751,787 个 token，分隔符 0）。meta.json 里只有这一个 val 文件。
- **文档**：两边都用同一个 `docs_of`：从一个分隔符开始，到下一个分隔符之前或文件末尾；含分隔符至少 32 个 token 才算。
- **did201 的下标**：sel_clean[j] 是上面这个文档列表里的下标 i；偏移 start = 该文档分隔符在文件里的 token 位置 vs[i]；区间内 = start < 1024 × 4096 + 1 = 4,194,305。
- **per_doc 的 (shard, start)**：shard 是 meta.json val 列表的下标（0 就是同一个文件），start 是同一文件里的 token 偏移。eval_dedup_en.py 对 shard 0 的区间是 min((n − 1) // 4096, 1024) × 4096 + 1；n = 5,751,787 时就是 4,194,305，和 did201 相同，而且 1024 个窗口用完，后面没有别的 val 分片。所以 per_doc[i] 就是 did201 的第 i 篇（第一步核对过 3,769 篇逐项相同）。
- **完全副本的测试**：两边都是 check_1010_did201.py 的测试：文档 token（含开头分隔符，原生 uint16 字节）的 blake2b-8，在训练文档里按（长度，前两个 token）预筛后比较；训练文档同一定义，取每个源 meta.json train 列表里的全部分片。区别只在源：did201 查了阶段 1 的 5 个源；npz/per_doc 查了 9 个源（再加 fineweb_edu_score4、zh_fineweb_edu_score4、code_anneal、finemath4），所有源的 dtype 都是 uint16（hash_dtype uint16，和 did201 一样哈希原生字节）。
- **哪个源**：per_doc 的 dup 只是“任一源有副本”；每个源的位在生成它的选择缓存 dedup_en_sel_1820.npz 的 dup_mask 里（第 k 位 = header 的 sources[k]，同一文档顺序）。所以脚本除了说明里的两个文件，还读这个 npz，并核对它和 per_doc 是同一批文档、同一组标记。

## 4. 在实例上怎么跑（红队审过以后）

```bash
cd /root/autodl-tmp/lm05b_agents
# 先把两个脚本放进来（不覆盖），核对哈希
cp -n <上传目录>/check_0830_copy201.py <上传目录>/check_0830_score201.py .
sha256sum check_0830_copy201.py check_0830_score201.py | cut -c1-16   # 应为 ecf477c48c67e2a0、40b6c52cf0779a79
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/root/autodl-tmp/envs/lm05b_eval/bin/python
nice -n 19 $PY -I check_0830_copy201.py > copy201_0830.log 2>&1 \
 && nice -n 19 $PY -I check_0830_score201.py --selftest 22889 > score201_0830_selftest22889.log 2>&1 \
 && nice -n 19 $PY -I check_0830_score201.py --ckpt /root/autodl-tmp/runs/a800x2_anneal/ckpt/step_00028612 --name step28612 > score201_0830_step28612.log 2>&1 \
 && nice -n 19 $PY -I check_0830_score201.py --ckpt /root/autodl-tmp/runs/a800x2_anneal/avg_last4 --name avg_last4 > score201_0830_avg_last4.log 2>&1 \
 && nice -n 19 $PY -I check_0830_score201.py --pair > pair201_0830.log 2>&1
echo "rc=$?"
```

- 任何一步退出码不是 0，后面就不跑（`&&`）。自检不是逐位复现时退出码是 1，后面的打分也就不跑了，先查原因。
- 想先快速看一下自检，可以先跑 `--selftest 22889 --docs 32`（约 2.5 分钟，输出 did201_0830_selftest22889_first32.json）；配对接受至少 32 篇、全部逐位相同的自检文件。
- 可选：`check_0830_copy201.py --scan` 会对 201 篇直接扫一遍四个退火源，和缓存的结论对照（要先把已有的 copy201_0830.json 改名，脚本不覆盖）。
- 只用 CPU：脚本要求 `CUDA_VISIBLE_DEVICES` 设成空串，torch 导入后再确认看不到 GPU；不会出现在 compute-apps 里，不影响 GPU 上的完形评测。

## 5. 预计耗时和峰值内存

| 步骤 | 耗时 | 峰值 RSS |
|---|---|---|
| copy201 | 几秒（读 3 个文件、11.5 MB 的 val 文件和 9 个 meta.json、算一次数据指纹） | 约 0.2 GiB |
| copy201 --scan | 约 1–6 分钟（四个退火源 36 个分片、44.6 亿 token、8.9 GB，主要是读盘；上限参考 12-29 建缓存时这四个源连 13-gram 一共 342 秒） | 约 1–2 GiB |
| 每次打分（自检、28612、avg_last4） | 约 15 分钟：打分约 870 秒 + 载入 10–20 秒 + model.pt 的 sha256 约 5–10 秒 | 约 4.5 GiB |
| pair | 几秒 | < 0.2 GiB |

- 打分时间按 22889 那次推：12-29 23:26:42–23:55:42 打了 402 篇共 259,418 个 token，1,738 秒，即 6.7 毫秒/token（3 线程、nice 19，当时 GPU 在训 A 臂）；这次 201 篇共 129,709 个 token，约 870 秒。三次打分串行约 45–50 分钟；GPU 上的完形评测如果占了不少 CPU，可能到每次 20 分钟。
- 内存按容器实测：真实配置（0.53B，随机权重）存成 2.110 GB 的 model.pt（和实例的 2,109,983,443 B 一致），按同一路径载入后 RSS 4.53 GiB（模型 fp32 一份，载入时 state dict 一份），单篇 1024 个 token 的前向不再增加。

## 6. 输出（都在 lm05b_agents/，都拒绝覆盖）

- `copy201_0830.json`：`n_copy`、`n_copy_by_source`、`n_copy_anneal`、`subset_without_copies`（j 列表）、`main_result`（`all_201` 或 `subset_without_copies`）；`checks`（用缓存标记之前必须全对的各项）和 `checks_same_documents`（说明两边是同一批文档的各项）；`stage1_consistency`（sel_clean 有无阶段 1 位、阶段 1 位的文档是否正好是 sel_dup、只在退火源有副本的区间内文档及是否在 201 篇里）；`docs`：每篇的 j、doc、shard、start、end、tokens_scored、via（cache 或 scan）、copy、sources、ngram13_frac（描述性），用了 --scan 时另有 scan_sources、scan_locations、scan_agrees；还有输入文件的哈希、定义文字、缓存的指纹和建库统计。
- `did201_0830_<NAME>.json`：每篇的 j、doc、start、end、tokens、nll（nats）、bytes；合计 tokens、bytes、nll_nats、bpb、nats_per_token；checkpoint 路径、meta.json 里的 step 和 averaged_from（照录，不用来命名）、model.pt 的大小/修改时间/sha256；路径说明（配置文件、sdpa、torch GDN、fp32、3 线程、1024）；python、torch 版本、pid；耗时、峰值 RSS、脚本哈希。自检文件另有 `selftest`：逐位相同的篇数、最大绝对差和相对差、token 数是否相同、`exact`。
- `pair201_0830.json`：`main_set`（`all201` 或 `subset`）、`models`（角色：28612 判据、其余描述；各自的文件和 model.pt 哈希）；`results[模型][all201|subset|first32]`：对 DataDecide-300M 的 ours_bpb、ref_bpb、gap_bpb、gap_rel_to_ref、se_B_fixed、se_ratio、两种 95% 上界（gap + 1.96 se）、boot95、boot_sd、docs_ours_lower、两边的 nats/token；对 DataDecide-530M 只有 bpb 和 gap（上界，只作描述，不报标准误）；`paired_changes_descriptive`：28612 − 22889、avg_last4 − 28612 的逐篇配对变化和两种标准误；所用自检文件；输入哈希；方法说明。脚本不打印“领先/持平”之类的判断词：近似持平的线还等用户定。
- 日志：上面命令里的重定向（`*.log`）。

## 7. 拒绝条件（退出码 2，不打分、不写文件）

两个脚本共同：输出文件已存在；登记的输入文件缺失或 sha256 前 16 位不对（did201.json `b2b71f084d1494ba`；copy201 还有 dedup_0720_28612.json `4526c0a86899a569`、dedup_en_sel_1820.npz `e1d6116cfedf80de`、eval_dedup_en.py `0b0997c0cbaf23e0`；score201 还有 dd201_0140 300M `dd21911984199026`、530M `b7c72fecd2a3ed95`）；did201.json 的 maxlen 不是 1024、eval 不是 4,194,305、sel_clean 不是 201 篇不同的文档。

`check_0830_copy201.py` 另外：did201 的文档不在区间内；要直接扫的退火源的分隔符或 dtype 和 val 文件不同（check_1010 的测试哈希原生字节）。缓存核对没通过不算拒绝：那些文档改为直接扫退火源，结果照写，`via` 标成 scan。退出码 1 是意外错误（不写文件）。

`check_0830_score201.py` 打分/自检另外：`CUDA_VISIBLE_DEVICES` 不是空串，或 torch 看得到 GPU；检查点缺 model.pt、meta.json 或 DONE；meta.json 的 model_config 和 `configs/model/main_hybrid_acap.yaml` 载入后的配置有任何一项不同（容器里核对过：实例上 28612、avg_last4、22889 三个 meta 的 model_config 彼此相同，也和这个 yaml 相同）；任一篇解码后的字节数和 dd201_0140 不同，或打分 token 数和 did201.json 不同（这两项在载入模型之前查）；名字不合 `^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$` 或以 selftest 开头；严格载入失败会以错误退出（退出码 1）。自检：只支持 22889，`--docs` 32–201；不是全部逐位相同时输出照写、退出码 1。

`--pair` 另外：主模型的文件里记的 checkpoint 不是 `runs/a800x2_anneal/ckpt/step_00028612`（14:25 第 (4) 条定的判据模型）；某个模型文件不是 201 篇、顺序不是 sel_clean、token 数或字节和登记的不同；dd201_0140 的 ours 列不是 did201.json 的 22889；copy201_0830.json 的文档顺序或子集和它自己的标记不一致；没有通过的自检文件（至少 32 篇、全部逐位相同），除非加 `--without-selftest`（会记进输出）。

## 8. 容器里的自测

测试床（selftest/make_fake_0830.py）按实例的目录结构造数据：一个 4,496,382 token 的 val 文件（2,309 篇区间内文档），9 个源，往阶段 1 源里放 201 篇区间内文档的完全副本，往 fineweb_edu_score4 里放 6 篇别的区间内文档和 30 篇 sel_dup 的副本；用原样的 check_1010_did201.py（只换路径）做选择并给假 22889 打分，用原样的 eval_dedup_en.py（带参数）建选择缓存和 per_doc JSON，所以被测脚本读到的文件和实例上的结构相同。被测脚本是复制件，只改了 ROOT 和登记的哈希两行（测试里逐行核对了 diff）。模型是同一份 v3.1 代码（实例上的 model.py、layers.py、gdn.py、config.py、train_utils.py、loader.py 和 yaml 的哈希都和容器里的相同）的小配置。

结果见 `selftest/tests_0830.log`：49 项全部通过（`selftest/tests_0830_results.json`）。覆盖：
- copy201：无副本时 201 篇全部经缓存对上、各项核对都对、0 篇有副本、主结果 all_201，6 篇只在退火源有副本的文档和 30 篇 sel_dup 的退火副本都认对；逐篇的 start、per_doc 下标、13-gram 份额和 per_doc 相同；`--scan` 的直接扫描和缓存 201 篇一致；拒绝覆盖；did201.json 哈希不对时拒绝。201 篇里有 2 篇（j 5、40）在 fineweb_edu_score4 有副本时：找到这 2 篇、来源对、主结果改为 199 篇子集，`--scan` 一致。缓存建好之后数据又变了（加了一个含 j 7 副本的分片）：指纹不符，一篇也不按缓存认，201 篇全部直接扫，找到 j 7。
- 打分：`--selftest 22889` 对原样 check_1010_did201.py 打出的值 201/201 逐位相同（原脚本先打 sel_dup 再打 sel_clean，新脚本只打 sel_clean，结果相同，说明篇与篇之间不带状态）；`--docs 32` 与全量的前 32 篇逐位相同；did201.json 里一个值改动 1e-3 时自检报 31/32 相同、退出码 1；没设 CUDA_VISIBLE_DEVICES、名字不合法或以 selftest 开头、输出已存在、meta.json 的 model_config 与 yaml 不同（报出字段名）、字节与 dd201_0140 不同（在载入模型之前拒绝）都拒绝；avg_last4 按参数命名，meta 里的 step 照录。
- 配对：差距、两种标准误、我们更低的篇数、两边 bpb 与独立的 numpy 重算相同（差 < 1e-12）；主集合按 copy201 的结果取 201 篇或 199 篇子集；拒绝覆盖；主模型不是 step_00028612 时拒绝；没有通过的自检时拒绝，`--without-selftest` 会记进输出。

另外，用从实例取回的真实逐篇值（selftest/real_cols_0140.json，取回后按浏览器里算的和与加权和核对过，顺序也对）走 `--pair`，第 22889 步对 DataDecide-300M 的数和 01:40 的 dd201_0140 摘要逐位相同：201 篇 ours 0.8276237350015792、参照 0.8116812831598934、差距 +0.015942451841685683、B 固定标准误 0.0022563751752424288、bootstrap 0.011745918547568778 到 0.020025812677229436、我们更低 40 篇；前 32 篇 +0.01624584481457519、0.004792067864415042、7 篇；比值标准误 0.00218 / 0.00466（01:40 红队的数）；530M 0.764544、差距 +0.06308。

## 9. 最没把握、请红队重点看的地方

1. **自检在实例上能不能逐位复现。** 容器里逐位复现了（同一进程、同一 torch）。实例上 22889 那次是 chain D 用 `python3` 跑的（nice 19、OMP_NUM_THREADS=3），这次按说明用 lm05b_eval 的 python。lm05b_env.sh 激活的是 envs/lm05b；miniconda3 自带的也是 torch 2.9.0；lm05b_eval 经 .pth 复用训练 venv 的包。如果当时的解释器、MKL/OpenMP 版本或 CPU 型号（实例迁移过）不同，可能出现极小的非零差，脚本会退出码 1 并打印最大差；那时要决定是否接受，脚本不替你判断。
2. **“干净”只是“没有完全副本”。** 201 篇里有 21 篇 13-gram 一半以上在训练分片里出现过，最高的 1.0（内容整段出现在更长的训练文档里，但不是独立的同一文档）。这对我们有利；DataDecide 的训练集也来自 FineWeb-Edu，没核过（01:40 红队次要 7）。这些只描述，不改子集。
3. **bits/byte 不是口径 (c) 英文那一半的判据**（判据是 8 个完形任务对 DataDecide-300M）；脚本给出差距和两种 95% 上界，不下结论。B 固定的标准误偏保守，比值标准误和 bootstrap 是同一口径。
4. **耗时**按 12-29 那次推算；现在 GPU 上跑着完形评测，CPU 争用会让每次打分多几分钟，不影响结果（确定性的 CPU 路径）。
5. avg_last4 的 model.pt 比 28612 的小 18,176 字节（可能存的是不带 `_metadata` 的普通字典）；07:20 的 eval_dedup_en 已经严格载入过它，这次也是严格载入，载入失败会报错退出。
