# AutoDL 实测清单（第一阶段合并 + 复核修复后，按执行顺序）

合并来源：CHANGELOG_PHASE1_verl.md / CHANGELOG_PHASE1_harness.md / CHANGELOG_PHASE1_pipeline.md / CHANGELOG_PHASE1_fix.md 中"AutoDL 上必须实测确认的事项"。
目标机：4×A800-80GB PCIe、56 物理核、系统盘 30 GB（约 25 GB 可用）、数据盘 `/root/autodl-tmp` 50 GB（约 48 GB 可用）、base conda Python 3.12。
每一步都写明 **命令 / 预期输出 / 失败时怎么办**。命令在 `trusted/` 根目录执行，每个新终端先执行 `source /root/autodl-tmp/r2-env.sh`（第 0.2 步建立）。
所有结论在本清单执行前都是"未验证"；执行时把每一步的实际输出贴回总控对话。
**这台实例还有用户别的项目**：本清单与脚本都不会执行 `ray stop`、不会结束别人的进程；发现别的作业占用 GPU/Ray 时停下来由用户决定。

> 自动关机（D14）：`run_all.sh smoke|pilot|main|seeds|all|collect` 结束（成功或失败）后会先 collect，再**最多等 10 分钟关机**——**`collect` 也会关机**。
> 需要在阶段结束后继续人工检查时，**阶段开始前**执行 `touch /root/autodl-tmp/HOLD_SHUTDOWN`；检查完 `rm /root/autodl-tmp/HOLD_SHUTDOWN`，10 分钟后关机（每条关机命令执行前都会重新检查 HOLD）。
> 只想干跑：命令前加 `R2_NO_SHUTDOWN=1`。
> **长任务必须在 tmux 或 nohup 下运行**（F14）：SSH 断开会杀掉前台 pipeline，训练子进程成孤儿、之后既不 collect 也不关机。`run_all.sh` 在没有 tmux/screen 的前台终端运行 smoke/pilot/main/seeds/all/collect 会直接拒绝（退出码 3）。两种写法（第 6–8 步都用其中之一）：
> ```bash
> tmux new -s r2            # 进入 tmux 后再执行 source 与 run_all.sh；Ctrl-b d 脱离，tmux attach -t r2 回来
> ```
> ```bash
> source /root/autodl-tmp/r2-env.sh && nohup bash rl/autodl/run_all.sh smoke > /root/autodl-tmp/r2-smoke.nohup 2>&1 &
> ```
> （nohup 写法把 `smoke` 换成对应阶段；进度看 `tail -f $R2_EXPERIMENT_DIR/pipeline-<阶段>.log`。）
> **任何一次崩溃/中断后：原样重跑同一条命令即可**（F1/F2）。训练会自动续跑、或在"写检查点窗口内崩溃"后把旧产物改名留档并从头训练、或在已训完时只做后处理；每次启动记录在 `<运行目录>/launches.jsonl`。

---

## 0. 清盘与部署

### 0.1 磁盘现状（只看，不删）
```bash
df -h / /root/autodl-tmp /dev/shm
du -xsh /root/autodl-tmp/* 2>/dev/null | sort -h | tail -20
du -xsh /root/.cache /root/miniconda3/pkgs /tmp 2>/dev/null
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
```
预期：数据盘可用 ≥48 GB、系统盘可用 ≥25 GB；4 张 A800 80GB，显存占用接近 0。
失败：可用空间不足时，把 `du` 列表贴给总控，**由总控/用户决定删哪些旧项目目录**（本清单不删任何用户数据）。可以直接清理的只有缓存：
```bash
python -m pip cache purge; rm -rf /root/.cache/pip; conda clean -a -y
```
显存被占用：`nvidia-smi` 找到进程后由用户决定是否结束（可能是别的项目）。

### 0.2 环境文件（一次性；只需改三处 `<...>`）
```bash
mkdir -p /root/autodl-tmp/r2-env
cat > /root/autodl-tmp/r2-env.sh <<'EOF'
export R2_DEPLOY_DIR=/root/autodl-tmp/r2-deploy
export R2_SECRET_PATH=<已单独上传的正式密钥文件路径，例如 /root/r2-secret/secret.key>
export R2_BUNDLE_SHA256=<独立可信通道取得的发布归档 SHA256>
export R2_RELEASE_UPLOAD=<随归档经可信通道上传的发布记录 JSON 路径，例如 /root/autodl-tmp/20261121T000000000000Z-0123456789ab.json>
export LOCAL_BUNDLE=/root/autodl-tmp/autodl.tar.gz      # 上传的训练包归档（pack_autodl.py 已审计副本放 /root/autodl-tmp/pack_autodl.py）
cd "$R2_DEPLOY_DIR/trusted" 2>/dev/null || true
export PYTHONPATH="$PWD:$PWD/env" PYTHONDONTWRITEBYTECODE=1 R2_REQUIRE_SECRET=1
export R2_CACHE_DIR="$PWD/est-cache" R2_RUNTIME_DIR="$PWD/runtime"
export MODEL_PATH=/root/autodl-tmp/models/Qwen3-4B-Instruct-2507
export R2_DATA_DIR=/root/autodl-tmp/r2-data R2_EXPERIMENT_DIR=/root/autodl-tmp/r2-runs
export R2_ENV_RECORD_DIR=/root/autodl-tmp/r2-env
export R2_RUN_ID=r2-phase1-001 SEED=42
export R2_KEEP_CKPTS=1      # 数据盘扩到 ≥100 GB 后可改 2（先写新、核验、再删旧）；disk.check 不允许时拒绝启动
export R2_RELEASE_RECORD="$(ls "$PWD"/rl/releases/*.json 2>/dev/null | tail -1)"
export R2_SERVE_HOST=127.0.0.1 R2_SERVE_PORT=8000 OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_MODEL=r2-eval
export OPENAI_API_KEY="$(cat /root/r2-secret/serve.key 2>/dev/null)"
if [[ -x /root/r2-venv/bin/python ]]; then source /root/r2-venv/bin/activate; fi
EOF
mkdir -p /root/r2-secret && chmod 700 /root/r2-secret
[[ -s /root/r2-secret/serve.key ]] || python -c 'import secrets;print(secrets.token_hex(16))' > /root/r2-secret/serve.key
chmod 600 /root/r2-secret/serve.key
source /root/autodl-tmp/r2-env.sh && echo 环境文件可用
```
预期：最后一行 `环境文件可用`（venv 尚未创建时 `source` 也返回 0：末行用 `if … fi`，F5）。
`serve.key`（本地 vLLM 评测服务的 API key）放在 `/root/r2-secret/`，不在随结果回传的 `r2-env/` 里（F10；诊断副本也只按白名单复制环境记录）。
失败：`<...>` 未替换会在 0.3 报错（密钥文件不存在 / SHA 不符 / 发布记录不存在）。

### 0.3 核验归档并解包（pack_autodl.py 用单独上传的已审计副本）
```bash
source /root/autodl-tmp/r2-env.sh
sha256sum "$LOCAL_BUNDLE"
python /root/autodl-tmp/pack_autodl.py --check "$LOCAL_BUNDLE" --expected-sha256 "$R2_BUNDLE_SHA256"
mkdir "$R2_DEPLOY_DIR" && tar -xzf "$LOCAL_BUNDLE" -C "$R2_DEPLOY_DIR"
mkdir -p "$R2_DEPLOY_DIR/trusted/rl/releases"
cp "$R2_RELEASE_UPLOAD" "$R2_DEPLOY_DIR/trusted/rl/releases/"
chmod 600 "$R2_SECRET_PATH"
source /root/autodl-tmp/r2-env.sh
python rl/tools/freeze.py
echo "R2_RELEASE_RECORD=$R2_RELEASE_RECORD"
```
预期：`{"status": "ok", ...}`；`冻结文件通过: 37`；最后一行打印 `.../trusted/rl/releases/<release_id>.json`（不能为空）。
说明：训练包里没有 `rl/releases/` 目录（打包白名单不含），所以先 `mkdir -p`（F4）；冻结检查单独一行执行，不挂在 `source … &&` 之后（F5）。
失败：SHA 不符 → 停止，重新上传；`mkdir` 报 `File exists` → 已部署过，确认是同一 release 后从 `mkdir -p` 那行继续；冻结检查失败 → 停止并报告；`R2_RELEASE_RECORD=` 为空 → 发布记录没拷进去，之后所有正式 collect 都会失败。

### 0.4 安装前探测（只看，不改；F6/F7）
```bash
source /root/autodl-tmp/r2-env.sh
/root/miniconda3/bin/python -c "import numpy; print('numpy', numpy.__version__)"
/root/miniconda3/bin/python -c "import modelscope; print('modelscope', modelscope.__version__)" || echo 'modelscope 未安装：第 3 步用 hf-mirror 写法'
command -v tmux || echo 'tmux 未安装：第 6–8 步用 nohup 写法'
ray status 2>&1 | tail -3
ps -eo pid,cmd | grep -E 'raylet|gcs_server|ray::' | grep -v grep || echo '无 Ray 进程'
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```
预期：`numpy 1.x`；modelscope 有无都可以（setup 不再要求它）；`ray status` 报找不到集群；`无 Ray 进程`；4 行显存都接近 0 MiB。
失败：numpy ≥2 → setup 第 1 步会停止，报告总控；有 Ray 进程或显存占用 → 这台实例上还有别的项目（如 agentic_RL）在跑：**本清单和脚本都不会结束它们**，由用户决定等待或手动停止；训练/评测启动时 `gpu_guard` 也会拒绝并列出进程（F7）。

---

## 1. setup（D2；verl 0.6.1 + vLLM 0.11.0 叠加 venv）

### 1.1 镜像源上有 vLLM 0.11.0 的 wheel（下载探测，不安装）
```bash
source /root/autodl-tmp/r2-env.sh
pip download --no-deps -d /root/autodl-tmp/r2-env/wheel-probe vllm==0.11.0 xformers==0.0.32.post1 && ls -la /root/autodl-tmp/r2-env/wheel-probe && rm -rf /root/autodl-tmp/r2-env/wheel-probe
```
预期：下载到 `vllm-0.11.0-*.whl`（cu128/torch2.8，约 400 MB）与 `xformers-0.0.32.post1-*.whl`。
失败：镜像没有 → `source /etc/network_turbo` 后重试（走 pypi.org）；仍失败则报告总控。

### 1.2 安装
```bash
source /root/autodl-tmp/r2-env.sh
bash rl/autodl/setup.sh 2>&1 | tee /root/autodl-tmp/r2-env/setup.log
```
预期（依次出现）：
- `== 0. clang` 后一行 clang 版本；
- `== 1. 核对 base`：`base torch 2.8.0+cu128`、`base verl 0.6.1`、`base numpy 1.x`、`base transformers 4.57.1`、`base flash_attn 2.8.1`，无"base 环境不符"；
- `== 2. 磁盘`：系统盘空余 ≥6 GB；
- `== 3. venv`：`N 个 base 包写入 base-pins.txt`，pip 只新装 vllm 及其缺的依赖（**不应出现 Collecting torch / transformers / numpy**）；
- `== 4. pip check`：只有"容忍"行（sglang 等 base 自带冲突），最后 `运行时包无冲突`；
- `== 5.`：`vllm 0.11.0`、`verl 0.6.1`、`transformers 4.57.1`、`modelscope …` 或 `modelscope 未安装（可选）`、`vllm 声明 transformers>=4.55.2 ← 已安装 4.57.1：满足`、`numpy 1.x trapezoid 别名`、`CUDA 12.8 GPU 4`；
- `== 6.`：`58 个覆盖键在安装的 verl 配置中全部存在`、`global_steps 行为探测 PASS`、hardware JSON、`nvidia-smi topo -m` 矩阵；
- `== 7.`：`du -sh /root/r2-venv` 约 2.5–3.5 GB（估计值，以实测为准）。
失败：
- `缺 clang` → `R2_INSTALL_CLANG=1 bash rl/autodl/setup.sh 2>&1 | tee -a /root/autodl-tmp/r2-env/setup.log`；
- `base 环境不符` / `transformers ≠ 4.57.1` / `冲突，停止`（R7）→ 停止，把 setup.log 末尾 80 行贴给总控，不要自行升级/降级；
- `运行时依赖冲突，停止` → 贴 `/root/autodl-tmp/r2-env/pip-check-*.txt`；
- pip 想重装 torch（看到 `Collecting torch`）→ Ctrl-C，`rm -rf /root/r2-venv`，报告总控；
- `缺少配置键` / 补丁探测失败 → verl 版本或接口与 0.6.1 不符，报告总控。

### 1.3 运行时 import 来源（R7/D2）
```bash
source /root/autodl-tmp/r2-env.sh
python -c "import torch,vllm,transformers,verl,numpy;print(torch.__file__);print(transformers.__file__);print(vllm.__version__,verl.__version__,transformers.__version__,numpy.__version__)"
python -c "import vllm._C, flash_attn, flash_attn_2_cuda; print('ext ok')"
```
预期：torch、transformers 路径在 `/root/miniconda3/` 下；`0.11.0 0.6.1 4.57.1 1.x`；`ext ok`。
失败：路径在 `/root/r2-venv` 下 → 叠加层重装了 base 包，`rm -rf /root/r2-venv` 并报告。

---

## 2. cpu-check（冻结 + 三族 × 四级判分 + numpy 兼容）

```bash
source /root/autodl-tmp/r2-env.sh
bash rl/autodl/setup.sh --cpu-check
python -m rl.autodl.hardware
python -m rl.autodl.reward.reward_fn --preflight
```
预期：
- numpy<2 时第一行 `{"numpy": "1.x", "note": "np.trapezoid 缺失，已由 rl/harness/numpy_compat.py 补 np.trapz 别名"}`；
- 12 行 `{"family": ..., "level": "L0".."L3", ...}`，L0 为 `rejected_input`，L1–L3 均无 `infra_failure`；最后 `freeze + 3 families x 4 levels + invalid outputs: PASS`；
- hardware：`"gpus": 4`、`"physical_cores": 56`、`"cpu_quota": null`、`"reward_workers": 44`、`"eval_workers": 52`；
- `判分预检通过`。
失败：
- `需要 clang` → 回到 1.2 装 clang；
- `R2_RUNTIME_DIR 必须位于 trusted 根目录` → 检查 0.2 的 `R2_RUNTIME_DIR`（默认 `$PWD/runtime`，须在 trusted 目录内）；
- `AttributeError: ... trapezoid` → numpy 兼容未生效，贴完整 traceback；
- hardware 核数/配额与预期不同 → 记录实际值（判分进程数按实测，不是错误），若 `cpu_quota` 非空且很小，报告总控。

> 说明：`rl/tests/` 不进训练包，目标机上不跑 pytest；1.2 第 6 步的 `config_check --probe-keys --probe-step-patch` 等价于本机两个 importorskip 测试。

---

## 3. 下载模型

modelscope 可用时（0.4 打印了版本）：
```bash
source /root/autodl-tmp/r2-env.sh
python -c 'from modelscope import snapshot_download; import os; snapshot_download("Qwen/Qwen3-4B-Instruct-2507", local_dir=os.environ["MODEL_PATH"])'
```
modelscope 未安装时（F6；hf-mirror 直连可用）：
```bash
source /root/autodl-tmp/r2-env.sh
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir "$MODEL_PATH"
```
然后核对：
```bash
source /root/autodl-tmp/r2-env.sh
du -sh "$MODEL_PATH"; ls "$MODEL_PATH"
python -c "import json,os;g=json.load(open(os.environ['MODEL_PATH']+'/generation_config.json'));c=json.load(open(os.environ['MODEL_PATH']+'/config.json'));print(g['eos_token_id'],c['max_position_embeddings'])"
python -c "import os;from rl.autodl.reward.reward_fn import generation_eos_ids;from transformers import AutoTokenizer as T;t=T.from_pretrained(os.environ['MODEL_PATH']);print(sorted(generation_eos_ids(os.environ['MODEL_PATH'],t.eos_token_id)))"
rm -rf /root/.cache/modelscope/hub/._____temp 2>/dev/null; df -h / /root/autodl-tmp
```
预期：约 8 GB；有 `generation_config.json`、`config.json`、`model-*.safetensors`、tokenizer 文件；`[151645, 151643] 262144`（第二个数 ≥ 4608 即可）；EOS 集合 `[151643, 151645]`。
失败：下载中断 → 重跑同一命令（断点续传）；两种方式都不通 → `source /etc/network_turbo` 后重试；EOS 不是这两个 → 记录并报告（finish_reason 判定依赖它）。

---

## 4. gen_data（训练 6000 题 + dev 30 题；D4/R4 token 长度）

```bash
source /root/autodl-tmp/r2-env.sh
python -m rl.autodl.disk --stage gen_data
python -m rl.autodl.gen_data --out "$R2_DATA_DIR" --tokenizer "$MODEL_PATH" 2>&1 | tee /root/autodl-tmp/r2-env/gen_data.log
python -c "import json,os;m=json.load(open(os.environ['R2_DATA_DIR']+'/manifest.json'));print(m['max_prompt_length'],{s:(v['count'],v['token_p99'],v['token_max']) for s,v in m['splits'].items()})"
```
预期：最后一行类似 `3584 {'train': (6000, ~3300, ≤3584), 'dev': (30, ..., ≤3584)}`；审查实测 v3 题面 EST 3219–3276 token，模板 v3.1（F13）作答格式说明多约 60–80 token（未实测），仍应 ≤3584。生成耗时：EST 每题首次需 1 次 L3（约 0.5–0.8 s/题，2000 题按 54 进程约 1 分钟量级，未实测）。
失败：
- `题面超过上下文限制` → **按裁决 R4 停止**，把 manifest 的 token_p99/token_max 贴给总控，由总控上调 `MAX_PROMPT_LENGTH` 后在**新目录**重新生成（不得截断/过滤）；
- `评测清单与可信密钥不匹配` → `R2_SECRET_PATH` 不是正式密钥或未设 `R2_REQUIRE_SECRET=1`；
- `FileExistsError` → 目录已存在：确认是本次生成的完整结果则跳过，否则换新目录。

---

## 5. 启动前检查（resolve + CPU 实例化 + 判分预检；不训练、不关机、不占 GPU）

```bash
source /root/autodl-tmp/r2-env.sh
bash rl/autodl/run_all.sh check 2>&1 | tail -5
ls "$R2_EXPERIMENT_DIR/check"; ls "$PWD" | grep -c '^outputs$' || true
python -m rl.autodl.disk --table
python -m rl.autodl.disk --stage train
```
预期：`判分预检通过`；`{"hardware": {...}, "check": "resolved config + CPU instantiation + reward preflight PASS"}`；check 目录下有 `rewards.jsonl.preflight.jsonl`；trusted 根下没有 `outputs/`（计数 0，D15）；磁盘预算表与 `peak_gb` / `peak_gb_keep2`；`--stage train` 打印 `"keep": 1` 与 `data_need_gb` 32.2。
失败：
- `verl 配置检查失败` → 贴全部列出的问题（新增不变量：`calculate_log_probs=true`、`rollout_correction 全关`、检查点保留 1 或 2）；
- `train 题面 token_max=... > max_prompt_length` → 回到第 4 步（R4）；
- `yaml` 解析错误 → `--cfg job --resolve` 的 stdout 混入了 import 期打印，贴前 30 行；
- `检查点轮换补丁（D6）未生效` / `global_steps 补丁未生效` → verl 不是 0.6.1 或 RayPPOTrainer 接口变了，报告；
- `max_position_embeddings` 断言 → 模型不对；
- 设了 `R2_KEEP_CKPTS=2` 而 `--stage train` 报 `R2_KEEP_CKPTS=2 需多一份检查点` → 数据盘不够，改回 1 或扩容。

---

## 6. smoke（D11/F3；4 步，约 20–40 分钟加两次 vLLM 服务启动，未实测）

先确认独占（F7），再挂起自动关机，然后在 tmux 里运行：
```bash
source /root/autodl-tmp/r2-env.sh
ps -eo pid,cmd | grep -E 'raylet|gcs_server|ray::' | grep -v grep || echo '无 Ray 进程'
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
touch /root/autodl-tmp/HOLD_SHUTDOWN
tmux new -s r2
```
在 tmux 会话里：
```bash
source /root/autodl-tmp/r2-env.sh && bash rl/autodl/run_all.sh smoke
```
（没有 tmux：`source /root/autodl-tmp/r2-env.sh && nohup bash rl/autodl/run_all.sh smoke > /root/autodl-tmp/r2-smoke.nohup 2>&1 &`。）
预期 pipeline 日志（`$R2_EXPERIMENT_DIR/pipeline-smoke.log`）依次出现：`训练 smoke：状态 fresh` → `冒烟第一段：第 3 步封印后 kill` → `训练 smoke：状态 resume` → `冒烟第二段：从检查点续跑到结束` → `prune ...: 删除 N 个分片文件，释放 ~18 GB` → `LoRA 同步监测（rollout_probs_diff）：{...}` → 评测 `smoke-eval`（合并 adapter 后 serve，含同步正对照采集；v6.2 是"运行时 LoRA r2-lora = …/final_adapter"，不合并）→ `smoke-base`（基座 serve，只采集正对照）→ `冒烟报告：{"ledger": true, "diversity": true, "probs_diff": true, "eval": true, "lora_sync": true}` → `阶段 smoke 结束：ok` → `[r2-shutdown] ... "event": "hold"`。

训练进行中（第二个终端）核对 TaskRunner 拿到本次变量（F7 / 复核 §4 第 7 条）：
```bash
P=$(pgrep -f 'ray::TaskRunner' | head -1); echo "TaskRunner pid=$P"; tr '\0' '\n' < /proc/$P/environ | grep -E '^(R2_RUN_DIR|R2_CONDITION|R2_SMOKE|R2_KEEP_CKPTS|RAY_ADDRESS|RAY_TMPDIR|VERL_LOGGING_LEVEL|VLLM_USE_FLASHINFER_SAMPLER|VERL_FILE_LOGGER_PATH)='
```
预期：`R2_RUN_DIR=/root/autodl-tmp/r2-runs/smoke`、`R2_CONDITION=C-hi`、`R2_SMOKE=1`、`RAY_ADDRESS=local`、`RAY_TMPDIR=/tmp/r2-ray`、`VERL_LOGGING_LEVEL=INFO`、`VERL_FILE_LOGGER_PATH=…/smoke/metrics/metrics-<UTC>.jsonl`。pid 为空 → TaskRunner 的进程名不同，用 `ps -eo pid,cmd | grep ray::` 找。

逐项核对（smoke 结束、HOLD 存在时执行）：
```bash
source /root/autodl-tmp/r2-env.sh; S=$R2_EXPERIMENT_DIR/smoke
python -c "import json;r=json.load(open('$S/smoke_report.json'));print(r['passed'],r['smoke_lr']);[print(k,v['passed'],v.get('problems')) for k,v in r['checks'].items()]"
python -c "import json;r=json.load(open('$S/smoke_report.json'))['checks'];print(r['probs_diff']['per_step']);print({k:r['lora_sync'][k] for k in ('n','informative','closer_to_merged','closer_to_base','ties','exact_match_merged','sign_test_p')});print(r['diversity']['identical_groups'],r['diversity']['groups'],r['diversity']['mean_distinct']);print(r['ledger'])"
python - <<'PY'
import json,os
rows=[json.loads(l) for l in open(os.environ['R2_EXPERIMENT_DIR']+'/smoke/rewards.jsonl')]
print(sorted({(r['step'],r['validation']) for r in rows if 'kind' not in r}))
print([r['kind'] for r in rows if 'kind' in r and r['kind']!='seal'])
from collections import Counter; print(Counter(r['parse_reason'] for r in rows if 'kind' not in r and not r['validation']))
PY
grep -h -o '"timing_s/step": [0-9.]*\|"perf/max_memory_allocated_gb": [0-9.]*\|"response_length/mean": [0-9.]*\|"response_length/clip_ratio": [0-9.]*' $S/metrics/metrics-*.jsonl | sort | uniq -c | head -40
grep -c 'vLLM load weights, loaded_params' $S/train.log; grep -i -c 'flashinfer.*error' $S/train.log
cat $S/launches.jsonl | python -c "import sys,json;[print(json.loads(l)['event'],json.loads(l).get('state'),json.loads(l).get('guard')) for l in sys.stdin]"
ls $S/hydra/.hydra; ls $S/rollouts $S/validation; ls $S/final_adapter; head -3 $S/metrics/sync_audit.jsonl
python -m rl.autodl.audit_budget --validation-curve $S/rewards.jsonl | head -40
du -sh $S $R2_EXPERIMENT_DIR/smoke-eval; df -h / /root/autodl-tmp
cat $S/pruned.json | head -5
```
预期：
- `True 0.0003`，五项都 `True`、problems 为空；
- 每步 `training/rollout_probs_diff_mean` 同一量级（第 2–4 步 ≤ max(3×第 1 步, 0.05)），pearson 接近 1；
- `lora_sync`：`n` 30，`closer_to_merged` ≥7 且 `closer_to_base` 0 或很少，`sign_test_p` < 0.01（`informative` = 合并 adapter 与基座输出不同的题数；为 0 说明 3e-4 学习率仍不足以改变贪心输出——按 R12 记录实测后由总控决定 `R2_SMOKE_LR`；v6.2 下"合并 adapter"读作"运行时挂 adapter 的服务"，键名不变，为 0 还可能是 adapter 没挂上）；
- 组内完全相同的组为 0（或极少）、mean_distinct 接近 8（R5）；
- `Counter` 里 `truncated_by_length` 即 finish_reason=length 的回答数（由适配层按 generation_config 全部 EOS 判定）；
- 账本步集合 `[(0, True), (1, False), (2, False), (2, True), (3, False), (4, False), (4, True)]`（续跑时 val_before_train 在第 2 步再验一次，集合不变）；控制记录含 `resume`（或 `abort`）与 `final_seal`；
- `timing_s/step`（用于重算总耗时：`650 × 每步秒数 / 3600 + 约 2 h`；冒烟学习率不同，不影响每步耗时）、`perf/max_memory_allocated_gb` < 80、`response_length/clip_ratio` 小；
- `vLLM load weights, loaded_params` 计数 ≥ 4（每步同步一次；冒烟 `VERL_LOGGING_LEVEL=INFO` 才可见，F8；为 0 时以 `lora_sync` 为准并报告）；flashinfer 报错计数 0；
- `launches.jsonl`：`launch fresh {...gpu_memory_mb...}`、`launch resume {...}`、`final_seal`；
- `hydra/.hydra` 存在；rollouts/validation 有 `<step>.jsonl`；final_adapter 有 `adapter_config.json`、`adapter_model.safetensors`、`sha256.json`；`sync_audit.jsonl` 每步一行；
- 验证曲线 step 0/2/4 下 F-TUN/F-DES 同时有 `L1` 与 `L3`、F-EST 只有 `main`；
- pruned.json 中 `freed_bytes` ≈ 18 GB（**这就是检查点实际大小；与估算 18.2 GB 差别大时告诉总控更新磁盘预算**）。
失败（修好后都是**原样重跑** `bash rl/autodl/run_all.sh smoke`；未通过时 checkpoints/ 与 adapters/ 保留，F11）：
- `ledger` 不过（没有续跑边界）→ 训练在第 3 步封印前结束或 kill 失败，贴 pipeline-smoke.log 与 train.log 末尾；
- `probs_diff` 缺指标 → `calculate_log_probs` 未生效；数值随步数增大 → LoRA 未同步到 vLLM，**不得进入先导**；
- `lora_sync` 报"更接近基座" → LoRA 未同步到 vLLM，**不得进入先导**；报"正对照不成立" → 学习率不够，贴 `smoke-sync/*.jsonl` 前几行给总控；
- `diversity` 不过 → 组内回答相同（R5 采样种子问题），报告总控；
- `拒绝启动（F7，GPU/Ray 不独占）` → 按提示列出的进程由用户处理后原样重跑；
- OOM（train.log 有 `CUDA out of memory`）→ 报告 `perf/max_memory_allocated_gb` 与 GMU；可试 `GMU=0.45` 或 `PPO_MAX_TOKEN_LEN=12288` 后在新实验目录重跑冒烟（总控决定）；
- `eval` 不过 / vLLM 服务失败 → 看 `$R2_EXPERIMENT_DIR/logs/smoke-eval-serve.log`、`smoke-eval-merge.log`（只有 v5 有；v6.2 不合并）、`smoke-eval-extra.log`、`smoke-base-serve.log`；
- 判分进程数与 R2_REWARD_WORKERS 不符：训练中 `ps -ef | grep -c 'multiprocessing.spawn'` ≈ 44（Ray worker 环境继承）。

冒烟后释放 HOLD（10 分钟后关机，可同时验证 D14 关机命令）：
```bash
rm /root/autodl-tmp/HOLD_SHUTDOWN
```
重新开机后核对：
```bash
source /root/autodl-tmp/r2-env.sh; tail -5 $R2_EXPERIMENT_DIR/shutdown.log
```
预期：最后几行 `"event": "shutdown_attempt", "command": "/usr/bin/shutdown", "returncode": 0`。
失败：若所有命令失败（`shutdown_failed`），记录各命令返回码，由总控决定改用 AutoDL 控制台/API 关机（AutoDL 文档推荐 `/usr/bin/shutdown`，见 https://www.autodl.com/docs/save_money/ ；容器内实际行为本清单之前未验证）。

（可选，约 15 分钟 GPU；在 tmux 里执行）数据顺序随 SEED 变化（D13）：
```bash
source /root/autodl-tmp/r2-env.sh
R2_NO_SHUTDOWN=1 R2_SHUTDOWN_GRACE_S=0 SEED=43 R2_EXPERIMENT_DIR=/root/autodl-tmp/r2-seedcheck bash rl/autodl/run_all.sh smoke || true
python -c "import json;a=[json.loads(l)['input'] for l in open('/root/autodl-tmp/r2-runs/smoke/rollouts/1.jsonl')];b=[json.loads(l)['input'] for l in open('/root/autodl-tmp/r2-seedcheck/smoke/rollouts/1.jsonl')];print('同序' if a==b else '不同序（data.seed 生效）')"
rm -rf /root/autodl-tmp/r2-seedcheck
```

---

## 7. pilot（D11；约 1.5–2.5 h 训练 + 2 次 dev 评测，未实测）

在 tmux 会话里（`tmux new -s r2` 或 `tmux attach -t r2`）：
```bash
source /root/autodl-tmp/r2-env.sh && bash rl/autodl/run_all.sh pilot
```
（没有 tmux：`source /root/autodl-tmp/r2-env.sh && nohup bash rl/autodl/run_all.sh pilot > /root/autodl-tmp/r2-pilot.nohup 2>&1 &`。）
预期：日志依次 `评测 pre ['dev']` → `训练 pilot-42：状态 fresh` → 训练（50 步，第 25、50 步验证，第 50 步保存并 prune）→ `LoRA 同步监测` → `评测 pilot-post ['dev']` → `先导判据：{"n": 300, "delta": ..., "mcnemar_p": ..., "format_error_rate_change": ..., "passed": ...}` → collect → 10 分钟后关机。
开机后核对：
```bash
source /root/autodl-tmp/r2-env.sh; R=$R2_EXPERIMENT_DIR
python -c "import json;g=json.load(open('$R/pilot_gate.json'));print({k:g[k] for k in ('n','pre_successes','post_successes','discordant_post_only','discordant_pre_only','delta','mcnemar_p','format_error_rate_pre','format_error_rate_post','passed')});print(g['by_family'])"
python -c "import json;print(json.load(open('$R/pre/dev/summary.json'))['format_errors'], json.load(open('$R/pre/dev/summary.json'))['parse_reasons'])"
ls $R/collected/; tail -3 $R/shutdown.log
ls $R/pilot-42/adapters $R/pilot-42/final_adapter; cat $R/pilot-42/pruned.json | head -3; cat $R/pilot-42/launches.jsonl; df -h /root/autodl-tmp
python -c "import json;rows=[json.loads(l) for l in open('$R/pilot-42/metrics/sync_audit.jsonl')];print(max(rows,key=lambda r:r['rollout_probs_diff_mean'] or 0))"
```
预期：`passed` 为判据结果（Δ≥0.10 且 p<0.01）；基座 dev 格式错误率与解析类别（v3.1 提示下的 O2 格式探针；F13 关注 `no_json_block`/`unclosed_json_block`/`invalid_json` 的占比）；`collected/pilot-ok-<UTC>/<R2_RUN_ID>/`（或 `pilot-pilot_rejected-...`）存在；adapters/step_50 与 final_adapter 存在；分片已删除；sync_audit 中 rollout_probs_diff_mean 全程与冒烟同量级。
失败：
- 判据不通过（`pilot_rejected`）→ 这是负结果，不是程序错误：保留全部输出，把 pilot_gate.json 与格式错误率贴给总控，**不要**自行进入 main；
- 训练中断 → **原样重跑** `bash rl/autodl/run_all.sh pilot`（已完成的 pre 评测跳过；训练按 launches.jsonl 记录的状态续跑/从头重训/只做后处理，账本写 abort/resume）；
- `运行目录状态不一致，拒绝启动` → 贴错误原因与 `ls -la $R/pilot-42 $R/pilot-42/checkpoints`，由总控处理（不要手动删目录）；
- `磁盘预检失败` → 按提示清理（见 README_AUTODL「磁盘预算」）后重跑；
- collect 失败（`collected/.../diagnostic`）→ 贴 `shutdown.log` 中 `collect` 一行的 error。

（可选，F2 回归验收，不占 GPU；pilot 结束、开机后执行）"已 final_seal、缺 final_adapter" 只补导出、不启动 verl：
```bash
source /root/autodl-tmp/r2-env.sh; R=$R2_EXPERIMENT_DIR/pilot-42
mv $R/final_adapter $R/final_adapter.bak
R2_RUN_DIR=$R R2_CONDITION=C-hi TOTAL_STEPS=50 bash rl/autodl/configs/run_condition.sh 2>&1 | grep -E 'r2-launch|final adapter verified'
diff -r $R/final_adapter $R/final_adapter.bak && rm -rf $R/final_adapter.bak && echo 'final_adapter 一致'
```
预期：`[r2-launch] 状态 {"state": "export", ...}`、`final adapter verified 50`、`final_adapter 一致`；没有任何 verl 训练日志。

---

## 8. main（先导判据通过后；约 20–31 h，未实测）

> 放行规则分版本：**v5** 判据未通过而人类书面决定继续时，设 `R2_PILOT_ACCEPTED=1` 再运行 main。
> **v6.2（`R2_TASKSET=v6`）没有这条路**：G1 为 underpowered 或 failed 时停止并保留记录；其他做法须修订预注册（修订须用户签字）。
> `R2_PILOT_ACCEPTED` 在 v6.2 下不起任何作用，非空即拒绝。G1 为 invalid 时的补救只有一种：只对同一批已签名的回答重新判分
> （`python -m rl.v6.rejudge`，目录 `<原评测目录名>-rj<N>/<split>`，N ≤ 3），不重新生成、不重新评测、不重新训练。见 §12.5。

在 tmux 会话里：
```bash
source /root/autodl-tmp/r2-env.sh && bash rl/autodl/run_all.sh main
```
（没有 tmux：`source /root/autodl-tmp/r2-env.sh && nohup bash rl/autodl/run_all.sh main > /root/autodl-tmp/r2-main.nohup 2>&1 &`，然后 `tail -f $R2_EXPERIMENT_DIR/pipeline-main.log`。）
预期：`评测 pre ['test', 'ood']` → 四条件依次训练 150 步（每个结束 prune）并 post 评测（dev/test/ood）→ `budget-C-mf-topk.json`、`budget-C-mf-rand.json` → collect（full）→ 关机。中断后**原样重跑同一命令**续跑。
核对：
```bash
source /root/autodl-tmp/r2-env.sh
python -c "import json;b=json.load(open('$R2_EXPERIMENT_DIR/budget-C-mf-topk.json'));print(b['comparable'],b['actual_l3_ratio'],b['actual_l3_ratio_by_family'])"
grep -h '"event"' $R2_EXPERIMENT_DIR/*-42/launches.jsonl | python -c "import sys,json;[print(json.loads(l)['event'],json.loads(l).get('state')) for l in sys.stdin]"
grep -h '未达熔断' $R2_EXPERIMENT_DIR/*-42/train.log | head
```
（逐步比例在 `actual_l3_ratio_by_step_family`，裁决 R1；出现 `restart_from_scratch` 说明某次崩溃落在写检查点窗口内（R2_KEEP_CKPTS=1 的代价，见 README_AUTODL），把对应 launches.jsonl 贴给总控；`未达熔断` 行是偶发判分基础设施失败，已如实入账，F9。）

追加种子（D13，可选；同样在 tmux 里）：`source /root/autodl-tmp/r2-env.sh && R2_EXTRA_SEEDS=43,44 bash rl/autodl/run_all.sh seeds`（collect 模式 seeds）。

---

## 9. 回传与导入（本机）

下载 `$R2_EXPERIMENT_DIR/collected/<阶段>-ok-<UTC>/<R2_RUN_ID>` 整个目录，然后在本机：
```bash
export R2_REQUIRE_SECRET=1
python rl/tools/import_autodl_results.py "$LOCAL_RESULTS_RUN"
python rl/tools/import_autodl_results.py --verify-latest
```
预期：`导入通过: ...`、`校验通过: ...`。失败：按报错（哈希/签名/验证曲线/预算/来源清单不一致）报告，不得手改结果文件。

## 10. v6 训练包（R2_TASKSET=v6；在 §0–§5 的 v5 部署基础上）

### 10.0 人类先做（上 AutoDL 前）
- [ ] **数据盘扩到 100 GB**（H13 H-d；总控通知后由人类操作）。v6 默认 `R2_KEEP_CKPTS=2`，50 GB 盘上 disk.py 会直接拒绝（不静默降级）。
      **v6.2 起正式训练不得改用 `R2_KEEP_CKPTS=1`**（v6/v6.1 的说法是"未扩盘前只能显式设 1"）：1 在写新检查点的窗口内崩溃只能从头重训，
      与训练中断规则"某次保存之后只许从该检查点续跑"冲突；launch 与 pipeline 见到 v6 的正式训练不是 2 即拒绝。空间不够时先清理旧产物或扩容（§12.5）。
- [ ] 确认预注册草稿 `rl/v6/PREREG_v6.json` 的 `pending_human`（V63 奖励公式、RQ1 主检验、其余定稿内容），确认后由总控去掉 draft 并重新生成；
      **pilot 之前必须完成**（草稿状态下 pilot/main/seeds/all 拒绝运行；pilot 固定的摘要之后不得再改）。
- [ ] v6 冻结（生成器、判卷器、阶梯 v2、rl/v6）由人类验收后再做正式训练；冻结前训练包只按源码哈希绑定（run_config.scorer_sources / rl_v6_sources）。
- [ ] 正式密钥单独上传到受限目录（同 v5）；同一把密钥用于出题、判分、结果签名与导入验收。
- [ ] 打包用 `python -m rl.tools.pack_autodl`（白名单含 env/fidelity_v2、generators_v6、generated_v6、rl/v6、PREREG_v6.json；生成 v6 逐文件 sha256 清单
      `v6_manifest`，V65）；解包后 `python -m rl.tools.check_clean_bundle --v6 <包>`（v6 清单逐文件核对 + 内容扫描 + v5/v6 CPU 自检）。

### 10.0b 上 AutoDL 后必须先做的检查（红队 packteam §F，按顺序；V68）
1. [ ] 用包外可信通道拿到的 SHA256 核对归档：`python -m rl.tools.pack_autodl --check <包> --expected-sha256 <值>`。
2. [ ] `python3 rl/tools/freeze.py`（37）；包内有 `FREEZE_R2M1_v6.json` 时 `python3 rl/tools/freeze_v6.py --check --deployed`（V89，须"通过"）；`python -m rl.tools.check_clean_bundle --v6 <包>`（用正式密钥；自检题写到临时缓存）。
2b. [ ] **`which clang && clang --version`，然后 `python -m rl.v6.l3check`**（V88：最短 L3 预检，打印 kind=ok）。没有 clang 时每次 L3 都是
       基础设施失败，旧版本会误报"F-TUN(window) 重抽 40 次仍无见证"；现在各入口会直接报"缺 clang"。缺则 `apt-get install -y clang`。
3. [ ] `env | grep -E 'R2_ALLOW|R2_PILOT_ACCEPTED'` 必须为空（`R2_ALLOW_FOREGROUND` 除外；v6.2 起 `R2_PILOT_ACCEPTED` 任何时候都必须为空——
       G1 没有人工放行，见 §8 与 §12.5）；
       `echo $R2_TASKSET $R2_LO_LEVEL` 应为 `v6 L1h`；`R2_CACHE_DIR ≠ R2_EVAL_CACHE_DIR`，两者都在数据盘。
4. [ ] 两个缓存都执行 `--cache-clear`（见 10.1 第一行）。
5. [ ] **先量 token**：用真实 tokenizer 对 3 个变体 × 每族 20 题跑 `gen_data` 的 token 统计（只出题、不训练）。max > 4096 时所有条件统一
       `export MAX_PROMPT_LENGTH=5120`（只接受 4096/5120），再正式生成数据；不截断。
6. [ ] 出题完成后检查 `generation_*.json` 的 platform 与 `controls_formal.json` 的 provenance（`l3_calls ≤ l3_cap=20000`、`truncated`、`witness_used=false`）。
7. [ ] `run_all.sh check` 后检查预检日志 `rewards.jsonl.preflight.jsonl` 里有 `taskset=r2m1-v6`（确认环境变量进入了奖励 worker）。
8. [ ] smoke 之后查账本：L3 训练行的 θ0 ∈ {0, 0.0873, 0.1745} 且分布大致均匀（`audit.angles`）；C-hi 账本里没有 L1h 行、C-lo 账本里没有 L3 行；
       r == 0 的行应全部是格式非法/拒绝/物理失效/缺指标/infra（V63 后合法且判分成功的提交不会是 0）：
       `python -c "import json;rows=[json.loads(l) for l in open('<run>/rewards.jsonl') if '\"kind\"' not in l];print({(r['parse_reason'],r['status'],r['u_min'] is None) for r in rows if r['reward']==0})"`。
9. [ ] 抽一个 rollout 落盘文件，确认里面只有提示、回答、分数和引用，没有 hidden。
10. [ ] （V74）main 结束后回传的 full 包必须含 `pilot_gate.json`、`prereg_pin.json`、`pilot-<seed>/`、`pre-hi/dev`、`pilot-post/dev`；
       Mac 端 `python -m rl.v6.collect --verify` 通过（本地预注册定稿摘要 = pin、源码哈希 = 本地、pilot 判据重算一致）。

### 10.1 出题与数据（AutoDL，V43：出题与判分同平台）
```bash
export R2_TASKSET=v6 R2_REQUIRE_SECRET=1
export R2_CACHE_DIR=/root/autodl-tmp/r2v6-train-cache R2_EVAL_CACHE_DIR=/root/autodl-tmp/r2v6-eval-cache   # 两个目录必须不同（V36）
python tasks/generators_v6/validate_generators.py --cache-clear; R2_CACHE_DIR=$R2_EVAL_CACHE_DIR python tasks/generators_v6/validate_generators.py --cache-clear
R2_CACHE_DIR=$R2_EVAL_CACHE_DIR python -m rl.v6.make_eval_sets --out rl/eval_sets_v6 --key-kind trusted-key --generate --train-cache $R2_CACHE_DIR --workers 50
R2_CACHE_DIR=$R2_EVAL_CACHE_DIR python -m rl.v6.baseline_search --workers 50
python -m rl.v6.gen_data --out $R2_DATA_DIR --eval-dir rl/eval_sets_v6 --tokenizer $MODEL_PATH
python -c "import json;m=json.load(open('$R2_DATA_DIR/manifest.json'));print({v:{s:(x['p99'],x['max']) for s,x in d.items()} for v,d in m['variants'].items()}, m['generation'])"
```
- [ ] 各变体 token max ≤ 4096（超出即停：所有条件统一 `MAX_PROMPT_LENGTH=5120` 后新目录重跑，V67）；把 p99/max 贴给总控（实测记录）。
- [ ] `rl/eval_sets_v6/generation_*.json` 的 `platform` 与之后评测时一致（评测入口会核对）；把三个 generation 文件与 `controls_formal.json` 的 provenance 贴给总控。
- [ ] 出题 L3 总数（generation.jsonl / generation_*.json）记录；预计训练 6000 题约 9–13 万次、评测集约 2 万次、基线搜索约 2 万次（未实测）。

### 10.2 检查与训练
```bash
python -m rl.v6.cpu_check
bash rl/autodl/run_all.sh check          # R2_TASKSET=v6：v6 数据清单（token、低保真级、密钥）、v6 预检（L1h + 非零角 L3）
bash rl/autodl/run_all.sh smoke
bash rl/autodl/run_all.sh pilot          # pilot_gate.json：status=passed/failed/underpowered（v6.2 另有 invalid；只有 passed 能进 main，见 §12.5）
bash rl/autodl/run_all.sh main           # 基座三种提示 × test/OOD；四条件；budget-*.json（35% 只报警）、ledger-report-*.json、rq1_primary-*.json、loss_split-*.json
```
- [ ] smoke 的验证批 extra_info.split=trainval 被 verl 识别为验证（adapter 日志无"验证标志不一致"）。
- [ ] 账本 `rewards.jsonl` 为 v2（行含 schema=v2、lo_level=L1h）；F-TUN 训练 L3 行的 theta0_rad 三个角都出现。
- [ ] `R2_TASKSET`、`R2_LO_LEVEL` 进入了奖励 worker（预检日志 `rewards.jsonl.preflight.jsonl` 含 taskset=r2m1-v6）。

---

## 11. v6.1 修订（2026-12-10 首次上机后；V92–V96，人类裁决 H19）

首次按冻结包 v6 上机（AutoDL，2×RTX PRO 6000 Blackwell 96 GB，32 核配额）暴露了五个问题，v6.1 逐一修掉；预注册 `PREREG_v6.json` 未改
（摘要不变），当时没有产生任何先导/主实验数据。回归测试：`rl/tests/test_v6_1_fixes.py`。

| 编号 | 现象（实测） | 修订 |
|---|---|---|
| V92 | 正式训练集出到第 954 题（F-TUN d=3 seed=107228615）时 `tuning.py` 抛"settling_time_s 上限必须 < duration_s"，出题中止 | 窗口法里该情况改为放弃候选、继续下一个候选/重抽；其他题不受影响 |
| V93 | v6 冒烟评测段 `sync_check collect` 报"引用身份不匹配"（固定走 v5 重建） | `R2_TASKSET=v6` 时用 `rl.v6.tasks.reconstruct` + `rl.v6.prompt.render_prompt` |
| V94 | 冒烟第一段被 kill 后 `metrics-*.jsonl` 为 0 字节（verl FileLogger 不 flush），`probs_diff` 检查缺第 1、2 步 | `verl_adapter` 给 `FileLogger.log` 打补丁：每步 flush + fsync；`run_all.sh check` 核对补丁生效 |
| V95 | base 的 peft 为 0.22.0 时同步到 vLLM 的 LoRA 张量数为 0（`vLLM load weights, loaded_params: 0`），`adapter_model.safetensors` 只有 16 字节；`rollout_probs_diff_mean` 0.004 → 0.12 → 0.22 | setup 第 1 步要求 peft ∈ [0.17, 0.21)；`config_check --probe-lora-collect`（setup 第 6 步与 `run_all.sh check` 都跑）；`export_adapter` 拒绝不含张量的 adapter |
| V96 | 自动关机五条命令全部失败（`/usr/bin/shutdown` 无 `#!` 行，直接执行报 Exec format error），机器没关 | 遇到 Exec format error 时经 `/bin/sh -c` 再执行同一条命令 |

### 11.1 上机时相对 §0–§10 的差别
- [ ] **peft**：`"$R2_BASE_PYTHON" -m pip install "peft==0.17.1"`（base 里是别的版本时；0.17.1/0.18.1/0.19.1/0.20.0 实测可用，0.21.0/0.22.0 不可用）。
      setup 第 1 步不符即停；第 6 步应打印 `LoRA 取数探测 PASS：peft 0.17.1，逐层取到 4 个张量`。
- [ ] **提示长度**：Qwen3-4B-Instruct-2507 实测各变体 token max = hi 4727 / lo 4855 / mf 4892（> 4096）→ 环境文件里所有条件统一
      `export MAX_PROMPT_LENGTH=5120`，再生成正式数据（10.0b 第 5 条的结论，不必再量）。
- [ ] **出题耗时（32 核配额、30 进程，实测）**：评测集 1400 题 30,469 次 L3 / 24 分钟；基线搜索 20,000 次（到上限按规则截断）/ 31 分钟，
      其中终选 1,500 次是单进程串行约 10 分钟；训练集 F-TUN 约 30 题/分钟（2000 题约 70 分钟）。
- [ ] **修订后必须重新出题**：`tuning.py` 的哈希进 `scorer_sources`，v6 包下生成的 `rl/eval_sets_v6/generation_*.json`、`controls_formal.json`、
      训练数据都要在新目录/清空缓存后重做（10.1 全部命令）。评测集三份 `task_set_digest` 应与 v6 包下的记录相同
      （dev `81ac4ba5…`、test `596a2921…`、ood `5977640e…`；不同则说明 V92 改到了原本能出的题，停下报告）。
- [ ] **冒烟后多看三项**（V95）：`grep -a -o "vLLM load weights, loaded_params: [0-9]*" $S/train.log | sort | uniq -c` 应全部为 504（不是 0）；
      `ls -la $S/final_adapter/adapter_model.safetensors` 约 528 MB；`sync_audit.jsonl` 各步 `rollout_probs_diff_mean` ≤ 0.005 量级。
- [ ] **实测耗时与显存（2 卡，256 条回答/步，提示 5120）**：每步 163–205 秒（生成 30–68、更新 87–123、判分 6）；
      `perf/max_memory_allocated_gb` 79.6（96 GB 卡有余量；80 GB 卡上需先降 `PPO_MAX_TOKEN_LEN` 或 GMU 再冒烟）。
      按 180 秒/步：150 步一个条件约 7.5 小时，先导 + 主实验 650 步约 33 小时，另加评测。
- [ ] **关机**：冒烟后删除 HOLD，核对 `shutdown.log` 末尾出现 `"command": "/bin/sh -c /usr/bin/shutdown"` 的 `shutdown_attempt`，
      且实例确实停止计费（控制台）。

### 11.2 先导之前：可学性探测（探索性，不进入任何统计）
首次上机的冒烟数据（非正式小数据集，C-hi）显示基座几乎不会做这些题：1480 条回答通过数 0，平均奖励 0.02–0.05；F-DES 有 71% 被
`max_response_length=1024` 截断，F-EST 有 48% 被拒收；同步修好后在冒烟学习率 3e-4 下一次更新即塌成照抄题面 JSON（合法率 72% → 0）。
主检验量是"低保真通过且高保真稳健不通过"的比例，策略学不到能通过 L1h 的水平时两臂都是 0，先导判据必然不过。
- [ ] 在**独立的缓存/数据/实验目录**（不与正式目录混用；`R2_RUN_ID` 另取）用正式学习率跑 C-hi 20–30 步，只看训练奖励、合法率、截断率
      是否随步数改善；**不评 dev/test/OOD**，结果只写进报告的"先导前可行性"一节。
- [ ] 学不动 → 先导前修订预注册（新版本号、写明修订原因与时间；候选：SFT 热启动、放宽 F-DES 回答长度、加步数），由人类裁决后再上先导。
      先导一旦开始（`prereg_pin.json` 生成）即不得再改。

---

## 12. v6.2 修订（2026-12-17；运行时 LoRA 评测链、分布口径、链路保真检查、先导门 G1）

说明见 `README_AUTODL.md` 的"v6.2 修订"一节。本节所有 GPU 步骤在撰写时都**未实测**（云端只有 CPU 与测试密钥）；预期输出里凡是数值都要以
实测为准，执行时把实际输出贴回总控对话。顺序：12.1 → 12.2（P1）→ 12.3（P2/P3）→ 用户确认待定量、定稿、冻结 → 12.4（彩排，测试密钥）→ 12.5（先导、主实验）。

### 12.0 相对 §0–§11 的差别
- [ ] 环境文件里 `MODEL_PATH` 指向**起点模型 π_SFT 的合并目录**（不是原始 Qwen3-4B）；`OPENAI_MODEL` 是服务名（§0.2 示例的 `r2-eval`），**不得叫 `r2-lora`**
      （`r2-lora` 是运行时 LoRA 的模块名，由 pipeline 使用）。
- [ ] `env | grep -E 'R2_ALLOW|R2_PILOT_ACCEPTED|R2_EVAL_SETS_DIR'` 必须为空（`R2_ALLOW_FOREGROUND` 除外）。
- [ ] 先导之前的冒烟与彩排只在**测试密钥的独立部署**里做（12.4）；正式密钥的部署里不跑 `run_all.sh smoke`。
- [ ] 评测不再合并 adapter：没有 `r2-eval-*` 临时目录，没有 `logs/*-merge.log`。每个评测的日志是 `logs/<评测目录名>-serve.log`、
      `-eval.log`、`<评测目录名>-t1-eval.log`（分布口径）、`<评测目录名>-chain.log`（链路保真检查）。
- [ ] 不要手工删除 `adapters/step_50`、`step_100`（主实验结束前的 N1 要用 C-hi、C-lo 的这两个快照）。
- [ ] **`R2_KEEP_CKPTS` 必须是 2**：§0.2 环境文件示例里的 `export R2_KEEP_CKPTS=1` 要改成 `2`（或删掉这一行——`run_condition.sh` 在 v6 下缺省就是 2）。
      v6.2 的正式训练（不是冒烟）不是 2 时，`run_all.sh check`、launch 与 pipeline 都会拒绝并说明原因。§5 失败处理里"数据盘不够，改回 1 或扩容"
      那一条对 v6.2 不适用：只能清理或扩容。
- [ ] 第三轮新增的两个环境变量（环境文件里加）：`export R2_RAW_BASE_PATH=<原始 Qwen3-4B-Instruct-2507 的目录>`（主实验评 raw-hi/lo/mf 用，
      内容摘要须等于预注册登记值；README「v6.2 修订」§15）；`R2_EVAL_JOURNAL` 一般**不用设**——评测台账缺省写到
      `/root/autodl-tmp/r2-journal/eval_journal.jsonl`（实验目录之外、只追加；README §14）。不要删这个文件，不要把它指到实验目录之内。
- [ ] 第三轮：正式密钥的部署里 `run_all.sh smoke` 会被代码拒绝（"冒烟只在测试密钥的部署里做"）；这是预期行为，不要想办法绕过。

### 12.1 起点模型与启动前检查（不占 GPU）
```bash
source /root/autodl-tmp/r2-env.sh; export R2_TASKSET=v6
python -c "import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ['MODEL_PATH']))"
python -c "from rl.v6 import settings as T; print(T.INIT_MODEL_SHA256, T.ROLLOUT_SAMPLING, T.VAL_TEMPERATURE, T.CHAIN_MIN_RATE, T.CHAIN_PROMPTS_SHA256)"
python -m rl.autodl.config_check --probe-keys
bash rl/autodl/run_all.sh check 2>&1 | tail -5
```
预期：第一行的摘要等于第二行打印的 `INIT_MODEL_SHA256`；`--probe-keys` 在 v6 下多一行
`v6.2 M8 采样参数键全部存在，未覆盖时的缺省值：temperature=1.0, top_p=1, top_k=-1, n=1, val_kwargs.temperature=0, val_kwargs.do_sample=False`
（`n=1` 是 verl 的缺省，launch 会覆盖成 8）；`run_all.sh check` 末尾 `resolved config + CPU instantiation + reward preflight PASS`。
失败：
- 摘要不同 → `MODEL_PATH` 不是登记的起点模型，停止；
- `verl 配置检查失败` 且问题以 `不变量失败：M8` 开头 → 解析后的训练 rollout 采样参数不是 temperature 1.0 / top_p 1 / top_k −1 / n 8，或验证不是贪心：
  把列出的全部问题贴给总控，**不要自行加覆盖项**（环境里有没有多余的 `R2_N`、有没有改过 verl 的配置文件）；
- `缺少采样参数键（v6.2 M8）` → verl 不是 0.6.1。
任何一次训练启动后可以核对落盘的记录：
```bash
python -c "import json,sys;c=json.load(open(sys.argv[1]+'/run_config.json'));print(c['rollout_sampling'],c['val_temperature'])" <运行目录>
```
预期：`{'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'n': 8} 0`。

### 12.2 P1：链路保真检查的实测与下限（正式密钥的部署；需要 GPU，不训练；结果交用户定下限）
要量的是四种情形的逐位置一致率，以及"分歧位置"（带 adapter 与只有起点模型的两份参考首选 token 不同的位置）有多少个、这些位置上
服务端输出与带 adapter 的参考一致的比例——正式检查的三条判据（总一致率、分歧位置数、分歧位置一致率；README「v6.2 修订」§5）各要一个下限：

| 记号 | 服务端（请求的模型） | 参考模型 | 含义 | 预期（未实测） |
|---|---|---|---|---|
| A | 挂 adapter（`r2-lora`） | 挂 adapter | 正向：正式检查通过时的样子 | 总一致率接近 1；分歧位置上几乎全部与带 adapter 的相同 |
| A′ | 挂 adapter（`r2-lora`） | 不挂 | 反向对照：同一份输出对"只有起点模型"的参考 | 总一致率低于 A（低多少正是要量的） |
| B1 | 不挂（服务名） | 不挂 | 起点模型的底噪（bf16 服务 对 fp32 参考） | 接近 1，与 A 相当 |
| B2 | 不挂（服务名） | 挂 adapter | **adapter 没挂上时正式检查会看到的样子** | 总一致率可能仍然很高；分歧位置上几乎全部与起点模型相同（一致比例接近 0） |

前提：训练缓存已生成（§10.1 的 gen_data 之后，`R2_CACHE_DIR` 指向它）；有一个**从起点模型训出来的 RL adapter**（探索性运行的 `final_adapter`；
记下目录）；GPU 空闲（§0.4 的两条检查）。P1 的文件放在实验目录之外。P1 只比较 token，不判分、不解码回答。
```bash
source /root/autodl-tmp/r2-env.sh; export R2_TASKSET=v6
P1=/root/autodl-tmp/r2-p1; mkdir -p $P1
ADAPTER=<探索性运行的 final_adapter 目录>
# 1) 固定提示文件（缺省参数 = 登记用的那一份；不要带别的参数）
python -m rl.autodl.chain_prompts --out $P1/chain_prompts.jsonl --tokenizer "$MODEL_PATH" | tee $P1/chain_prompts.log
```
预期：9 行（`F-TUN-d1-i0-hi`、`F-TUN-d3-i0-lo`、`F-TUN-d5-i0-mf`、`F-DES-d1-i0-lo`、…、`F-EST-d5-i0-lo`），每行有字符数与提示 token 数；
`9 条提示 写入 …`；`参数：variants=latin difficulties=1,3,5 index=0（缺省参数 = 登记用的那一份）`；`sha256 <64 位>`。
失败：`缓存缺题` → `R2_CACHE_DIR` 不是训练缓存或还没生成训练数据；`已存在且内容不同` → 换路径，不要覆盖旧文件。
```bash
# 2) 起服务：起点模型 + 运行时挂 adapter（与正式评测相同的参数）
export R2_EVAL_MODEL_PATH="$MODEL_PATH" R2_LORA_NAME=r2-lora R2_ADAPTER_PATH="$ADAPTER"
python -m rl.autodl.serve > $P1/serve.log 2>&1 &  echo $! > $P1/serve.pid
until curl -sf -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_BASE_URL/models" > $P1/models.json; do sleep 5; done; echo 服务就绪
python -c "import json,sys;print([(m['id'], m.get('parent')) for m in json.load(open(sys.argv[1]))['data']])" $P1/models.json
export R2_BASE_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["MODEL_PATH"]))')"
export R2_ADAPTER_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["R2_ADAPTER_PATH"]))')"
```
预期：模型列表里有服务名（`parent` 为空）与 `r2-lora`（`parent` 是服务名或模型路径）。
失败：`vLLM CLI 缺少 --enable-lora`（或 `--max-lora-rank`、`--lora-modules`）→ vLLM 不是 0.11.0；`serve.log` 里 LoRA 加载报错 → 贴末尾 50 行
（**不要把含 `api_key` 的那一行贴出来**）。
```bash
# 3) A 与 A′：按 LoRA 模块名请求；参考挂 adapter，并做停用 adapter 的对照前向
OPENAI_MODEL=r2-lora python -m rl.autodl.chain_check collect --prompts $P1/chain_prompts.jsonl --out $P1/A/served.jsonl --top-logprobs 2
python -m rl.autodl.chain_check reference --base "$MODEL_PATH" --adapter "$ADAPTER" --prompts $P1/chain_prompts.jsonl \
    --served $P1/A/served.jsonl --out $P1/A/reference.json --contrast-base
# 4) B1 与 B2：同一个服务，按服务名请求（得到的是起点模型）
python -m rl.autodl.chain_check collect --prompts $P1/chain_prompts.jsonl --out $P1/B/served.jsonl --top-logprobs 2
python -m rl.autodl.chain_check reference --base "$MODEL_PATH" --prompts $P1/chain_prompts.jsonl \
    --served $P1/B/served.jsonl --out $P1/B/reference.json
python -m rl.autodl.chain_check reference --base "$MODEL_PATH" --adapter "$ADAPTER" --prompts $P1/chain_prompts.jsonl \
    --served $P1/B/served.jsonl --out $P1/B/reference-cross.json --contrast-base
# 5) 汇总
python - <<'PY'
import json
P1 = '/root/autodl-tmp/r2-p1'
for name, path in (('A  服务挂/参考挂', 'A/reference.json'), ('B1 服务不挂/参考不挂', 'B/reference.json'), ('B2 服务不挂/参考挂', 'B/reference-cross.json')):
    r = json.load(open(f'{P1}/{path}'))
    print(name, f"{r['agree']}/{r['positions']} = {r['rate']:.5f}", '各提示最小', round(r['min_prompt_rate'], 5), '不一致处 logit 差', r['margin_histogram'],
          '提示 token 数不符', r['prompt_token_mismatches'], '输出非自身首选', r['served_sampled_not_top1'], r['device'], r['versions'])
    if r.get('adapter_effect'):
        b, e = r['base_reference'], r['adapter_effect']
        rate = '无' if e['rate'] is None else f"{e['rate']:.5f}"
        print(f"   同一份输出对'只有起点模型'的参考：{b['agree']}/{b['positions']} = {b['rate']:.5f}；分歧位置 {e['positions']} 个："
              f"与带 adapter 的相同 {e['served_adapter']}（一致比例 {rate}），与起点模型的相同 {e['served_base']}，都不同 {e['served_neither']}")
        print('   各提示的分歧位置数', [row['contrast']['differ'] for row in r['per_prompt']])
PY
```
读法（A′ 就是 A 那一行下面"同一份输出对'只有起点模型'的参考"的一致率）：
- A 与 B1 的总一致率应接近 1 且彼此相当（差别只来自 bf16 对 fp32 的并列翻转：不一致处的 logit 差应集中在 `<0.01`、`<0.1` 两档）；
- **分歧位置**：A 行与 B2 行各有一个"分歧位置 N 个"（两次的服务端输出不同，N 不一定相同）。A 行应几乎全部"与带 adapter 的相同"
  （一致比例接近 1），B2 行应几乎全部"与起点模型的相同"（一致比例接近 0）。各提示的分歧位置数说明哪些提示有分辨力；
- A′ 与 B2 的总一致率比 A 低多少，说明总一致率这一条单独有多少检出力（50 步的 RL adapter 可能只低一点——所以才加后两条判据）；
- `提示 token 数不符` 应为 0（对话模板与分词一致）；`输出非自身首选` 应为 0（贪心解码没有被惩罚项或 logits 处理器改动）。
- **三个下限怎么定由用户决定**（P1 把数交上去）：
  - 总一致率下限：低于 A 与 B1，留出重复测量的波动（第 6 步）；
  - 分歧位置数下限：低于 A 行的分歧位置数并留余量——正式检查时每个 adapter 的分歧位置数都不同（训得越少越少），下限定得太高会让正常的检查
    因"分辨力不够"而不达标，定得太低则第 3 条的比例建立在很少几个位置上；
  - 分歧位置一致率下限：低于 A 行的一致比例、远高于 B2 行的。
  若 A 行的分歧位置只有个位数（adapter 几乎没有改变这 9 条提示上的首选 token），这份提示没有分辨力——把上表原样交给总控，由用户决定换提示
  （`chain_prompts --variants all` 出 27 条，或换难度 / 题号；提示文件摘要随之改变）。
```bash
# 6) 重复性：结束服务、重起、把 A 再做一遍到 $P1/A2/，两次 rate 之差就是下限要留的余量
kill "$(cat $P1/serve.pid)"; sleep 20
python -m rl.autodl.serve > $P1/serve2.log 2>&1 &  echo $! > $P1/serve.pid
until curl -sf -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_BASE_URL/models" > /dev/null; do sleep 5; done
OPENAI_MODEL=r2-lora python -m rl.autodl.chain_check collect --prompts $P1/chain_prompts.jsonl --out $P1/A2/served.jsonl
python -m rl.autodl.chain_check reference --base "$MODEL_PATH" --adapter "$ADAPTER" --prompts $P1/chain_prompts.jsonl \
    --served $P1/A2/served.jsonl --out $P1/A2/reference.json --contrast-base
# 7) 用拟定的三个下限各判一次（总控给出数值后执行）：A 与 A2 应通过（退出码 0），B2 应不达标（退出码 3），B1 只看总一致率
LIMITS="--min-rate <总一致率下限> --effect-min-rate <分歧位置一致率下限> --effect-min-positions <分歧位置数下限>"
python -m rl.autodl.chain_check check --served $P1/A/served.jsonl --reference $P1/A/reference.json $LIMITS --out $P1/A/check.json; echo "A 退出码 $?"
python -m rl.autodl.chain_check check --served $P1/A2/served.jsonl --reference $P1/A2/reference.json $LIMITS --out $P1/A2/check.json; echo "A2 退出码 $?"
python -m rl.autodl.chain_check check --served $P1/B/served.jsonl --reference $P1/B/reference-cross.json $LIMITS --out $P1/B/check-cross.json; echo "B2 退出码 $?"
python -m rl.autodl.chain_check check --served $P1/B/served.jsonl --reference $P1/B/reference.json --min-rate <总一致率下限> --out $P1/B/check.json; echo "B1 退出码 $?"
python -c "import json,sys;[print(p, json.load(open(p))['message']) for p in sys.argv[1:]]" $P1/A/check.json $P1/B/check-cross.json
kill "$(cat $P1/serve.pid)"
```
预期：A 的 `message` 列出三条都满足并以"通过"结尾；B2 的 `message` 点名"分歧位置上与带 adapter 的参考一致 … < 下限 …（服务端很可能没有用上 adapter）"。
B2 若只因总一致率不达标而不过、分歧位置那一条没有点名，说明分歧位置数或一致率的下限没起作用，重看第 5 步的数。
`reference` 在给了 `--adapter` 时缺省就做对照前向（`--contrast-base` 可以不写）；带 adapter 的 `check` 缺那两个下限、或 reference 没做对照，
退出码是 2（无法判定），不是 3。
交回总控：`chain_prompts.log`（9 条 id、token 数、sha256）、第 5 步的输出、各 `reference.json` / `check.json` / `history.jsonl`、所用 adapter 的来历与摘要、
参考前向的设备与耗时。**不要回传 `served.jsonl`**（服务端输出的 token，可解码回回答）。用户定下限后，总控把三个下限与提示文件摘要登记进预注册
（`rl/v6/settings.CHAIN_MIN_RATE`、`CHAIN_EFFECT_MIN_RATE`、`CHAIN_EFFECT_MIN_POSITIONS`、`CHAIN_PROMPTS_SHA256`）；把提示文件放到实验目录之外的固定位置，在环境文件里加
`export R2_CHAIN_CHECK_PROMPTS=<提示文件路径>`（正式阶段只需这一个变量，其余由流水线按登记值设置）。
失败处理：
- `reference` 报显存不足或被杀 → 评测服务占着一块卡，参考前向默认选另一块空闲显存够的卡，都不够时退到 CPU（慢）；可用 `--device cuda:N` 指定；
- `服务端输出的 token id 超出参考模型词表` → `--base` 不是服务端的那个模型；
- `响应里的 token 不是 "token_id:<整数>" 形式` → vLLM 没按 `return_tokens_as_token_ids` 返回，贴一条响应的结构（不要贴密钥）；
- `disable_adapter` 相关报错 → peft 版本与对照前向不兼容：用 `--no-contrast-base` 先把 A / B1 / B2 的总一致率量出来，把报错贴给总控。
  **这是阻塞项**：第三轮起带 adapter 的正式检查必须做对照前向（`R2_CHAIN_CHECK_CONTRAST=0` 会被拒绝），对照做不了就没法判定，要先修。

### 12.3 P2/P3：先导前检查（评测侧工具 `rl/v6/prepilot.py`；不是流水线阶段，结果不进正式回传）
说明、约束与全部子命令见 `README_AUTODL.md`「v6.2 修订」§7。硬约束：只评训练段的预留题（工具自己从密钥推出题目）；请求参数不可调；
**声明了 adapter 就必须 `--blind`**；`R2_CACHE_DIR` 指向**训练缓存**；`R2_BASE_SHA256` 必需。输出放在正式实验目录之外。
```bash
source /root/autodl-tmp/r2-env.sh; export R2_TASKSET=v6
PRE=/root/autodl-tmp/r2-prepilot; mkdir -p $PRE
env | grep -E 'R2_ALLOW|R2_PILOT_ACCEPTED|R2_EVAL_SETS_DIR' || echo '放行开关为空'
echo "$R2_CACHE_DIR"                                   # 必须是训练缓存（不是 R2_EVAL_CACHE_DIR）
export R2_BASE_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["MODEL_PATH"]))')"
# 1) 起点模型的服务（不挂 adapter）
export R2_EVAL_MODEL_PATH="$MODEL_PATH"; unset R2_ADAPTER_PATH R2_LORA_NAME R2_ADAPTER_SHA256
python -m rl.autodl.serve > $PRE/serve-base.log 2>&1 &  echo $! > $PRE/serve.pid
until curl -sf -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_BASE_URL/models" > /dev/null; do sleep 5; done; echo 服务就绪
# 2) π_SFT 三种提示（非盲）、逐题 ē、v3 各线的复算
for v in hi lo mf; do python -m rl.v6.prepilot run --variant $v --out $PRE/sft-$v --label pi_sft; done
python -m rl.v6.prepilot export --dirs $PRE/sft-lo $PRE/sft-hi $PRE/sft-mf --out $PRE/e_bar.json --csv $PRE/e_bar.csv
python -m rl.v6.prepilot v3 --hi $PRE/sft-hi --lo $PRE/sft-lo --mf $PRE/sft-mf --out $PRE/v3_t1.json
kill "$(cat $PRE/serve.pid)"; sleep 20
# 3) 带 adapter 的服务（预演训练得到的 adapter；怎么训按先导前计划，运行目录与 R2_RUN_ID 不得与正式实验相同）
export R2_LORA_NAME=r2-lora R2_ADAPTER_PATH=<预演 adapter 目录>
python -m rl.autodl.serve > $PRE/serve-lora.log 2>&1 &  echo $! > $PRE/serve.pid
until curl -sf -H "Authorization: Bearer $OPENAI_API_KEY" "$OPENAI_BASE_URL/models" > /dev/null; do sleep 5; done; echo 服务就绪
export R2_ADAPTER_SHA256="$(python -c 'import os; from rl.autodl.eval_identity import artifact_digest; print(artifact_digest(os.environ["R2_ADAPTER_PATH"]))')"
# 4) 盲评（必须 --blind；请求 LoRA 模块名）与就绪预演
OPENAI_MODEL=r2-lora python -m rl.v6.prepilot run --variant hi --blind --families F-TUN --out $PRE/adapter-hi --label <adapter 标记>
python -m rl.v6.prepilot readiness --pre $PRE/sft-hi --post $PRE/adapter-hi --out $PRE/readiness.json
kill "$(cat $PRE/serve.pid)"
for d in $PRE/sft-hi $PRE/sft-lo $PRE/sft-mf $PRE/adapter-hi; do echo "== $d"; cat $d/summary.md; done
```
预期（数值都未实测）：每个 `run` 结束后目录里有 `manifest.json`、`samples.jsonl`、`summary.json`、`summary.md`；π_SFT 的三个目录的汇总里有"利用"一列，
`adapter-hi` 的汇总里**没有**（盲法）；`readiness.json` 有 `readiness`（`gate.readiness` 的返回值）与 `summary_line`。先导前要记下的量在各
`summary.json` 里：`format_valid_rate`、`infra_answer_rate`、`resampled_tasks`、`request_attempts_max`、`request_elapsed_s_max`。
失败：
- `缓存缺题` → `R2_CACHE_DIR` 不是训练缓存；
- 提示"声明了 adapter 必须 --blind" / "按服务名请求评到的是基座" / "所请求的模型不在 /v1/models 里" → 环境变量与要评的模型对不上：带 adapter 时
  `R2_ADAPTER_SHA256`、`R2_LORA_NAME=r2-lora`、`OPENAI_MODEL=r2-lora` 三个要同时给；评起点模型时三个都不给；
- 配置变了要换输出目录（同一目录只能续跑同一配置）；
- 大量超时或重发（`resampled_tasks` 明显大于 0）→ 这是 P2 要量的东西，把 `summary.json` 交给总控，不要自己调并发后只报好的那次。
交回总控：各目录的 `summary.json` / `summary.md`、`readiness.json`、`e_bar.json`（与 csv）、`v3_t1.json`、预演 adapter 的来历。就绪预演可以重复做，
**每一次的结果都要交回**（次数全部披露）。这些目录不要拷进正式实验目录。

### 12.4 冒烟与全尺寸彩排（**测试密钥的独立部署**；定稿并冻结之后做，被彩排的包与先导用的包逐字节相同）
另起一套目录（部署目录、缓存、数据、实验目录、`R2_RUN_ID` 都与正式的分开），`R2_SECRET_PATH` 指向测试密钥，放行开关全部为空。
在这套部署里按 §10、§6 的顺序做出题、数据、`run_all.sh check`、`run_all.sh smoke`，再按 12.5 完整走一遍 pilot（需要时 main）。
v6.2 下冒烟的预期差别：
- pipeline 日志里评测那一行是 `评测 smoke-eval：运行时 LoRA r2-lora = …/smoke/final_adapter；旧口径待评 ['dev']`（基座那次是 `评测 smoke-base：起点模型（不挂 adapter）…`），没有合并步骤；
- `smoke_report.json` 的 `lora_sync` 同时说明"运行时挂的 adapter 确实被用上"：`informative` 为 0 → 两种服务输出全同，可能是 adapter 没挂上
  （看 `logs/smoke-eval-serve.log` 里 LoRA 模块的加载行）；
- 冒烟阶段不做链路保真检查（它只在 pilot/main/seeds 由流水线打开）。
- 第三轮：冒烟的评测也记进评测台账（这套部署自己的 `/root/autodl-tmp/r2-journal/eval_journal.jsonl`；与正式部署共用一台机器时，给彩排
  另设 `R2_EVAL_JOURNAL`，不要与正式的台账混写——混写不会造成误判，评测清单摘要不同，但文件会变得难读）。
- 第三轮：预注册定稿后 `settings.FORMAL_KEY_FINGERPRINT` 已登记，`run_all.sh smoke` 在正式密钥的部署里会被拒绝；在测试密钥的部署里照常跑。
彩排要量并交回的数：分布口径评测的 infra 回答率、重发题数与最大请求次数、每个评测的墙钟、链路保真检查每次的一致率与耗时、磁盘峰值。

### 12.5 先导与主实验（正式密钥；预注册定稿之后）
先核对磁盘（**先导之前做一次，主实验之前再做一次**）——v6.2 的正式训练固定两份检查点并存：
```bash
source /root/autodl-tmp/r2-env.sh; export R2_TASKSET=v6
echo "R2_KEEP_CKPTS=${R2_KEEP_CKPTS:-（未设，v6 缺省 2）}"                  # 必须是 2 或未设；是 1 就改环境文件
python -m rl.autodl.disk --table | tail -1                                 # run_peak_gb.keep2 = 42.4，train_need_gb.keep2 = 50.4，peak_gb_keep2.train = 57.8
R2_KEEP_CKPTS=2 python -m rl.autodl.disk --stage train                     # 按两份检查点预检：data_need_gb 50.4；不足即报错
df -h /root/autodl-tmp; du -xsh /root/autodl-tmp/* 2>/dev/null | sort -h | tail -15
```
预期：`--stage train` 打印 `"keep": 2`、`"data_need_gb": 50.4` 且不报错。按预算表，单个 150 步运行自身的峰值占用 42.4 GB，每个正式训练运行启动前都要有
50.4 GB 空闲（先导也按这个数预检）。运行结束后留在盘上的：先导约 0.9 GB、每个 150 步运行 2.0 GB；全部评测输出合计约 0.6 GB。
**从先导开始之前算起，数据盘空闲至少约 58 GB 才够跑完先导与主实验四个条件**（50.4 + 0.9 + 3 × 2.0 + 0.6）；**还要跑 seeds 阶段（按 `R2_EXTRA_SEEDS=43,44`、C-hi / C-lo 计，4 个追加运行）则约 66 GB**
（50.4 + 0.9 + 7 × 2.0 + 0.6；每多一个追加运行再加 2.0）。主实验之前那一次核对：`df` 的空闲 ≥ 50.4 + 3 × 2.0 + 约 0.5 ≈ 57 GB（不跑 seeds）或 ≈ 65 GB（要跑 seeds）。
都是估算上界；预检用的是预算表里的常数，检查点实测更小也不会自动放宽。
**空间不够：把 `du` 列表贴给总控，由总控/用户决定清理哪些旧的探索产物；不得把 `R2_KEEP_CKPTS` 改成 1**（改了也会被拒绝：`v6.2 的正式训练要求 R2_KEEP_CKPTS=2`）。
```bash
echo "$R2_CHAIN_CHECK_PROMPTS"; sha256sum "$R2_CHAIN_CHECK_PROMPTS"       # 应等于预注册登记的提示文件摘要
env | grep -E 'R2_ALLOW|R2_PILOT_ACCEPTED|R2_EVAL_SETS_DIR|R2_CHAIN_CHECK_(MIN_RATE|EFFECT|CONTRAST|SCOPE|DIR)' || echo '无多余变量'
echo "台账：${R2_EVAL_JOURNAL:-/root/autodl-tmp/r2-journal/eval_journal.jsonl}"; wc -l "${R2_EVAL_JOURNAL:-/root/autodl-tmp/r2-journal/eval_journal.jsonl}" 2>/dev/null || echo '台账还不存在（第一次评测时建）'
bash rl/autodl/run_all.sh pilot          # 在 tmux 里
```
第三轮的两点：链路保真检查的三个下限与"对照必做"由流水线按登记值设置，环境里不要自己设 `R2_CHAIN_CHECK_EFFECT_*`、`R2_CHAIN_CHECK_CONTRAST`
（与登记值不同即拒绝）；评测台账在实验目录之外，先导开始前记下它的行数，结束后新增的行就是这次先导的评测记录。
预期 pipeline 日志依次出现：`评测 pre-hi：起点模型（不挂 adapter）；旧口径待评 ['dev']；分布口径 pre-hi-t1 待评 ['dev']` → `先导 pre 侧条件（训练前判定）：{"status": …}` →
`训练 pilot-42：状态 fresh` →（50 步）→ `评测 pilot-post：运行时 LoRA r2-lora = …/pilot-42/final_adapter；…` →
`链路保真检查通过：…/chain-check/pilot-post/check.json` → `先导判据 v6.2（G1）：{"status": …}` → collect → 关机。
开机后核对：
```bash
R=$R2_EXPERIMENT_DIR
python -c "import json,sys;g=json.load(open(sys.argv[1]+'/pilot_gate.json'));print(g['status'])" $R
python -c "import json,sys;c=json.load(open(sys.argv[1]));print({k:c[k] for k in ('passed','message','agree','positions','rate','min_rate','effect_positions','effect_agree','effect_rate','effect_min_rate','effect_min_positions','adapter_sha256','warnings','adapter_effect','base_reference')})" $R/chain-check/pilot-post/check.json
python -c "from rl.autodl import pipeline as P; [print(r['time'], r['event'], r['name'], r['splits'], r.get('rows', r.get('rows_before')), r.get('exit_code', '')) for r in P.read_journal() if r['experiment'].endswith('$(basename $R)')]"
cat $R/chain-check/pilot-post/history.jsonl
python -c "import json,sys;c=json.load(open(sys.argv[1]+'/pilot-42/run_config.json'));print(c['rollout_sampling'],c['val_temperature'])" $R
ls $R/pre-hi/dev $R/pre-hi-t1/dev $R/pilot-post/dev $R/pilot-post-t1/dev
```
按结果处置：
| 现象 | 处置 |
|---|---|
| `status = passed` | `bash rl/autodl/run_all.sh main`（开始前会重算先导判据并核对）|
| `status = underpowered`（pre 侧条件不达标，先导没有训练）或 `failed` | **停止并保留记录；其他做法须修订预注册（修订须用户签字）**。不要设 `R2_PILOT_ACCEPTED`（非空即拒绝）；failed 不可重跑 |
| `status = invalid`（infra 回答的两种插补下判定不一致）| 只对同一批已签名的回答重新判分（不调用模型，不需要 `OPENAI_*`；`R2_CACHE_DIR` 指向**评测缓存**；代码、题目清单、平台须与原评测相同）：`R2_CACHE_DIR=$R2_EVAL_CACHE_DIR python -m rl.v6.rejudge --source $R/pilot-post-t1/dev --eval-set rl/eval_sets_v6/dev.json`，写出 `$R/pilot-post-t1-rj1/dev`；pre 一侧有 infra 回答时同样做（`pre-hi-t1` → `pre-hi-t1-rj1`；没有 infra 回答的目录会被拒绝，属正常）。然后**原样重跑 `run_all.sh pilot`**（训练与评测已完成，会被跳过，只重算判据）。仍 invalid 时再判一级：`--source` 给 `…-rj1/dev`，写出 `…-rj2/dev`，最多到 `rj3`。不重新生成、不重新评测、不重新训练。`rj3` 之后仍 invalid → 交人裁决 |
| 日志出现 `链路保真检查未达标（总一致率下限 …、分歧位置数下限 …、分歧位置一致率下限 …；哪一条没满足见 check.json 的 message）：基础设施问题，不计入先导判据` | 不是先导的结果。看 `chain-check/<评测目录名>/check.json`（`rate`、`warnings`、`adapter_effect`）与 `logs/<评测目录名>-chain.log`、`-serve.log`；排除原因后**原样重跑同一条命令**（训练不会重做，只重起服务、重查、接着评测）。每一次检查都记在 `history.jsonl` 里，随结果回传；**不得重新训练、不得换 adapter** |
| `history.jsonl` 里出现 `stage` 为 `collect` / `reference` 的行 | 检查的某一步自己失败（服务没应答、参考前向崩溃），没有走到判定；同样原样重跑 |
| 训练因基础设施故障中断（进程崩溃、机器被停、磁盘或显存问题）| **原样重跑同一条命令**，不改任何配置与种子（包括 `R2_KEEP_CKPTS`，必须保持 2）。中断发生在最近一次检查点保存完成之前 → 从头重训（先导只在第 50 步保存一次，所以先导期间的任何中断都是从头重训）；发生在某次保存之后 → 从该检查点续跑（主实验第 50、100 步）。选哪一种由程序按磁盘状态决定。**不得因训练奖励的走势而人为中止后重训。**（决策智能体裁决，待用户确认；与"G1 failed 不可重跑""链路检查不达标不许重新训练"是两回事。）事后把 `python -m rl.autodl.run_state $R/<运行目录名>` 的输出贴给总控：启动次数、从头重训次数、每次中断时完成到第几步与原因；被中断那一段的奖励账本原样留在 `rewards.jsonl` 里，随回传包带回 |
每个训练运行结束后都看一眼启动记录（没有中断时 `starts` 为 1、`interruptions` 为 0）：
```bash
for d in $R/pilot-42 $R/C-*-42; do [ -d "$d" ] && python -m rl.autodl.run_state "$d" | python -c "import json,sys;s=json.load(sys.stdin);print(sys.argv[1], {k:s[k] for k in ('starts','fresh','restart_from_scratch','resume','interruptions','final_seal_step')}, [(x['state'],x['ended'],x['completed_step'],x['reason']) for x in s['sessions']])" "$d"; done
```
主实验的核对在 §8 的基础上多看：每个带 adapter 的评测都有 `chain-check/<评测目录名>/check.json` 且 `passed` 为真
（含 N1 的 `post-<条件>-<种子>-s50`、`-s100`）；各条件 `run_config.json` 的 `rollout_sampling` 相同；`n1-<种子>.json`、`secondary-<种子>.json` 存在。

**主实验之前（第三轮）**：确认原始基座的目录在、摘要对（主实验在 pre-* 之后评 `raw-hi` / `raw-lo` / `raw-mf` 的 test；算摘要要读 8 GB，约几十秒，未实测）：
```bash
echo "$R2_RAW_BASE_PATH"; ls "$R2_RAW_BASE_PATH" | head
python -c "import os; from rl.autodl.eval_identity import artifact_digest; from rl.v6 import settings as T; d = artifact_digest(os.environ['R2_RAW_BASE_PATH']); print(d, d == T.RAW_BASE_SHA256)"
```
预期：第二个命令末尾是 `True`。`False` → 目录不是登记的那份原始 Qwen3-4B-Instruct-2507（或里面多了/少了文件）；`模型摘要拒绝符号链接` → 目录里有符号链接，换成实体目录。
主实验日志里多出三行 `评测 raw-hi：原始基座 <目录>（不挂 adapter）；旧口径待评 ['test']`（lo、mf 同），它们之前没有链路保真检查。

**评测台账的核对（第三轮；先导、主实验、seeds 结束后各看一次）**：用上面那条 `P.read_journal()` 命令列出本实验的行。合规的样子：每份评测
（`name` × `split`）先有一条 `eval_start`（第一次的 `rows_before` 为 0），最后一条是 `eval_done`；没有中断时不出现 `eval_abort`。
出现 `eval_abort` → 那一遍评测中途停了（`exit_code` 是评测脚本的退出码，为空表示流水线自己被中断）；原样重跑同一条 `run_all.sh` 命令，
流水线从已落盘的结果续评，台账里多一条 `rows_before > 0` 的 `eval_start`。**不要删评测目录后重评，不要换一个实验目录重评**——
两种做法都会在台账里留下记录，验收会拒绝。台账文件本身不要编辑、不要删。

### 12.6 训练 rollout 采样的事实核对（M8 的另一半；脚本不在训练包里，由总控单独上传 `rollout_truncation_check.py`）
目的：直接用落盘数据确认训练 rollout 没有被截断在 top_k=20 / top_p=0.8 之内（起点模型 `generation_config.json` 里的缺省值）。
```bash
python /root/autodl-tmp/rollout_truncation_check.py --dump <运行目录>/rollouts/1.jsonl; echo "退出码 $?"
```
预期：退出码 4，说明"落盘里没有任何逐 token 的字段……只凭这份落盘做不了"（verl 0.6.1 的落盘只有文本与分数）。然后用模型重算
（需要 GPU 空闲；在 trusted 根目录、带该运行训练时的环境：`R2_TASKSET`、`R2_SECRET_PATH`、`R2_CACHE_DIR` = 训练缓存、`R2_RUNTIME_DIR`、
`R2_EVAL_VARIANT` = 该运行的提示变体，C-hi 为 hi）：
```bash
python /root/autodl-tmp/rollout_truncation_check.py --dump <运行目录>/rollouts/1.jsonl --model "$MODEL_PATH" --limit 64 \
    --out /root/autodl-tmp/r2-p1/truncation_step1.json; echo "退出码 $?"
```
预期：`结论：观测到 N 个集合外的 token；不截断采样的期望是 … ± …，截断在 top_k=20 / top_p=0.8 之内时应为 0：与"不截断（top_k=-1、top_p=1）"一致`，退出码 0。
只能用**第 1 步**的落盘（那时 LoRA 还没有更新，策略就是起点模型）；运行必须是从这个 `MODEL_PATH` 起训的。
失败：退出码 3（与截断一致，或两种都不像）→ 把报告文件交给总控，暂停后续步骤；退出码 5（信息量不够）→ 加大 `--limit`；
`引用身份不匹配` / `缓存缺题` → 环境不是该运行训练时的环境（密钥、训练缓存、`R2_TASKSET`）。
