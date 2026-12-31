# 红队审查：open-sci-ref 参考模型自带的两个 Python 文件（rt_osr_code_1600）

- 日期：2026-12-28
- 审查对象（容器只读副本 `/home/claude/sync/osr/src/`；四个参考模型文件夹里逐字节相同）：
  - `configuration_opensci.py`：sha256 `194d816263ec0279f5804f41041ecd29a645c330b5893636d38dc7cb94747885`（204 行）
  - `modeling_opensci.py`：sha256 `b109e576f07ee0655346184509d06c230e16c9ac2b7dff88ed71d07ae99c239f`（985 行）
  - 前 16 位与钉住值 `194d816263ec0279` / `b109e576f07ee065` 一致。
- 身份：常设红队，独立审查，只读，未接触实例，未改动被审文件，未联网。

## 方法

1. 逐行通读两个文件。用 `python3 -I` + `ast` 只解析文本：列出全部 import（含嵌套）、模块级语句、类体语句、危险内置调用、对导入对象的修改、`global`/`nonlocal`、字符串里的 URL 和路径、非 ASCII/不可见字符（脚本 `/tmp/rt_osr_scripts/ast_scan.py`）。另 grep 了 `torch.load/save/hub/ops/library/compile/jit/_C/backends/set_*`、hook、魔术方法、`environ`/`getenv`、注册表写入。
2. 来源对照：容器里有 `/tmp/osr_tf449`（16:20 生成，不是本红队创建的），内含 transformers 4.49.0、tokenizers 0.21.0、huggingface_hub 0.29.3 的 wheel 内容。我按各自 dist-info 的 RECORD 校验文件哈希（transformers 1756 个全部一致，`/tmp/rt_osr_scripts/verify_record.py`），只把它当参考文本读，没有导入或运行。把其中 4.49.0 的 `models/llama/modeling_llama.py`、`configuration_llama.py` 做 Llama→Opensci 改名后与被审文件 diff（`/tmp/rt_osr_diff/`）。
3. 5.27.1 兼容性：容器自带 transformers 5.27.1（与实例 `lm05b_eval` 版本号相同，两边文件哈希未核对），torch 2.8.0（实例是 2.9.0）。读 5.27.1 源码；另用 `/tmp/rt_osr_scripts/import_probe.py` 从被审文件的 AST 取出每条 `from X import a`，逐个检查 X 能否导入、a 是否存在。这一步只导入 transformers 自身，不导入被审文件。
4. 读了主智能体已写好、尚未运行的 `agents/check_1600_osr_sanity.py`（16:17）和容器测试 `/home/claude/sync/osr/test_osr_indep.py`，第 6 节据此给增补建议。两者我都没有运行。
5. 标注：【确认】= 读代码（含 transformers 源码）即可确定；【推测】= 取决于没读到的外部代码（lm-eval、训练端的权重转换）或没执行过的组合，需要实测。

## 0. 结论

**阻断项：无。** 前提是用 transformers 4.49.0 运行（`check_1600_osr_sanity.py` 的 `--tf` 叠加目录即可），并且**不在 5.27.1 里打补丁硬跑**。在 5.27.1 下这份代码必然加载失败，而且是明确报错，不会悄悄算错。但如果有人用垫片把报错逐个绕过去，其中一条路径会让 RoPE 频率变成未初始化的内存，不报错、结果是错的（4.3 节）。

最重要的发现：

1. 【确认】`modeling_opensci.py` 就是 transformers 4.49.0 的 `modeling_llama.py` 改名版。实质改动只有两处：qk_layernorm（L256–259 构造，L277–279 应用），以及 L744 去掉了 `.to(causal_mask.device)`。`configuration_opensci.py` 是 4.49.0 的 `configuration_llama.py` 去掉 tp/pp plan。需要审的作者自写逻辑只有约 8 行，其余都是上游代码。
2. 【确认】安全：两个文件都没有网络、文件读写、子进程、环境变量、`eval`/`exec`/`compile`、pickle/`torch.load`、`importlib` 或其他动态导入，也没有 hook。唯一的全局写入是 L79 `ALL_LAYERNORM_LAYERS.append(OpensciRMSNorm)`，只影响 Trainer 的权重衰减分组，不影响任何前向计算，也不影响同一进程里的其他模型。
3. 【确认】在 5.27.1 下：L43 的 `LossKwargs` 不存在，导入时就报 ImportError（容器探针实测）。绕过它之后，L94 的 `ROPE_INIT_FUNCTIONS["default"]` 报 KeyError。再绕过，L757 的列表式 `_tied_weights_keys` 会在 `post_init` 里因调用 `.keys()` 报 AttributeError。再绕过，v5 在 meta 设备上构造模型，并把非持久 buffer 换成 `torch.empty_like`；而 L403–412 的自定义 `_init_weights` 不会重算 `inv_freq`，于是**静默算错**。decisions.md 10:10 记的“它导入的 8 个 transformers 名字在 5.27.1 都存在”来自 `check_1010_refs.py` L37–40 手挑的 8 个名字。实际上 modeling 文件从 transformers 导入了 24 个名字，配置文件另有 2 个，共 26 个；那份清单恰好漏了 `LossKwargs`，所以那条结论不成立。
4. 【确认】评测语义（在 4.49.0 下）：
   - qk-norm 是每个注意力头上的 RMSNorm：`head_dim`=64，eps 用 `rms_norm_eps`=1e-5，64 维权重由各头共享，没有偏置。它作用在 q/k 投影（含偏置）之后、RoPE 之前。`layer_norm_eps` 全文没有被引用（两者都是 1e-5，没有影响）。
   - RoPE 是 rotate-half 写法（L143–147、L132），theta 取 `config.rope_theta`=10000，用 fp32 计算。
   - 注意力 dropout 只在 `self.training` 为真时生效（L224、L304）。
   - `position_ids` 缺省是 `arange`（L567–568），不感知填充。
   - logits 不升到 fp32（L860–862）。
5. 【推测，需实测】4.49 生成远程代码模块名时不做净化：4.49 `dynamic_module_utils.py` L335 直接用目录名，而实例上的目录名 `osr001-0.4b-…` 含 `.`。按 Python 的导入机制推演，L51 的相对导入会命中先加载进来的配置模块，可以正常工作；失败的话也是明确的 ModuleNotFoundError。不过容器测试用的临时目录名不含点，没覆盖这条路径。最省事的办法是用不含点的软链接名加载。
6. 【确认】现有检查（`check_1600_osr_sanity.py`）全部是 batch=1、不带 attention_mask，完全没覆盖 lm-eval 批量评测要走的填充路径，也没有约定方面的负对照。最少要补的检查见第 6 节。

## 1. 代码来源（diff 结果）【确认】

`modeling_opensci.py` 与“4.49.0 `modeling_llama.py`，Llama/LLAMA/llama→Opensci/opensci 改名后”比较，差异如下（L1–22 许可证头完全相同）：

| 差异 | 被审文件位置 | 影响 |
| --- | --- | --- |
| `from ...x` 相对导入改成 `from transformers.x` 绝对导入 | L26–50 | 远程代码的常规写法 |
| 删去 `_CHECKPOINT_FOR_DOC` | 上游在 L54 `logger` 之后 | 无 |
| **新增 qk_layernorm 的构造** | L256–259 | 见 3.3 |
| **新增 qk_layernorm 的应用** | L277–279 | 见 3.3 |
| docstring 改名 | L386、L491、L827–828、L883 | 无 |
| **padding_mask 那行去掉 `.to(causal_mask.device)`** | L744 | mask 与输入不在同一设备时报设备不一致（明确报错），其余情况无影响 |
| 删去 `_pp_plan` | 上游在 L758 `_tp_plan` 之后 | 无 |
| 删去 `OpensciForQuestionAnswering`、`OpensciForTokenClassification`、`__all__` | 文件末尾 | 无（仍导入但不使用 `QuestionAnsweringModelOutput`、`TokenClassifierOutput`、`add_code_sample_docstrings`） |

`configuration_opensci.py` 与 4.49.0 的 `configuration_llama.py` 相比：改为绝对导入（L22–23），删去 `base_model_tp_plan`/`base_model_pp_plan` 和 `__all__`，docstring 有小改动。`qk_layernorm` **没有**在 `__init__` 里声明，它通过 `**kwargs` 由 `PretrainedConfig` 用 setattr 设上（4.49 `configuration_utils.py` L321–327）。缺这个键时会在 L256 明确报 AttributeError，不会静默。

## 2. 安全

### 2.1 导入时（模块级代码）【确认】

- `configuration_opensci.py`：L22–23 两条 import；L26 定义类，类体只有 L140–141 两个常量。没有其他模块级语句。
- `modeling_opensci.py`：
  - L20–51 导入：`typing`、`torch`、`torch.utils.checkpoint`、`torch.nn`，transformers 的 12 个子模块共 24 个名字，以及相对导入 `.configuration_opensci`。
  - L54 `logging.get_logger(__name__)`；L56、L368、L415 是字符串常量。
  - 其余是类和函数定义。装饰器 `add_start_docstrings`（L385、L490、L881）、`add_start_docstrings_to_model_forward`（L524、L788、L912）、`replace_return_docstrings`（L789）只改 docstring；`deprecate_kwarg`（L787）只包一层参数改名。
  - L79 `ALL_LAYERNORM_LAYERS.append(...)`；L753 是一个 TypedDict 类。
- AST 扫描结果：
  - 没有 `eval`/`exec`/`compile`/`__import__`/`open`/`input` 调用。
  - 没有使用 os、sys、subprocess、socket、requests、urllib、http、pickle、marshal、shelve、importlib、ctypes、shutil、pathlib、tempfile、builtins。
  - 没有 `global`/`nonlocal`，没有 hook，没有 `__del__`/`__reduce__`/`__getattr__`/`__init_subclass__` 之类魔术方法。
  - 没有 `torch.load/save/hub/ops/library/compile/jit/_C/backends/set_*`。
  - URL 只出现在 docstring 里；没有非 ASCII 或不可见字符。

### 2.2 构造时【确认】

- 配置：L169–191 是普通赋值；L194–195 只在 `rope_scaling` 含 `"type"` 时复制字段（这里 `rope_scaling` 是 null）；L196 `rope_config_validation(self)` 是纯校验；L198–204 调 `super().__init__`。
- 模型：
  - 构造 `nn.Linear`、`nn.Embedding` 和 RMSNorm。
  - L94–98 用 `ROPE_INIT_FUNCTIONS["default"]` 算 `inv_freq`（纯 torch），并注册为非持久 buffer。
  - L186 取 `ACT2FN["silu"]`（每次取都新建实例，没有共享状态）。
  - 调 `post_init()`（transformers 自身的逻辑）。
  - `_init_weights`（L403–412）只在有缺失的权重键时才由 transformers 调用，会消耗全局 RNG。

### 2.3 前向【确认】

- 全是张量计算：
  - L296 只读取 `ALL_ATTENTION_FUNCTIONS[...]`，不写；L559 新建 `DynamicCache()`。
  - L652、L692 调 `AttentionMaskConverter` 的静态方法（纯函数）；另有 `logger.warning_once`。
  - L866、L973 的 `self.loss_function` 只在传了 labels 时才调用。
  - L130 `torch.autocast(..., enabled=False)` 是局部上下文，退出时恢复。
- 只在训练时走的：L549–553、L587–598 的梯度检查点。

### 2.4 对 transformers 或 torch 全局状态的修改【确认】

- 本文件唯一的全局写入是 L79：
  - `ALL_LAYERNORM_LAYERS` 在 4.49 里只被 Trainer 用来决定哪些参数不做权重衰减（`get_decay_parameter_names`），推理用不到它。
  - 追加的是动态生成的 `OpensciRMSNorm` 类，只会匹配这个类的实例，不影响别的模型。
  - 四个目录各导入一次会追加四次，无害。
- 本文件没有写 `ALL_ATTENTION_FUNCTIONS`、`ROPE_INIT_FUNCTIONS`、`ACT2FN`、`CONFIG_MAPPING` 或任何 Auto 注册表，也没有改 torch 的全局设置（默认 dtype、线程数、SDPA 后端开关、随机种子）。

### 2.5 transformers 在 trust_remote_code 流程里自己做的事（不是这两个文件做的）【确认，读 4.49 源码】

- 把两个 .py 复制到 `HF_MODULES_CACHE/transformers_modules/<目录名>/`，并执行 `sys.path.append(HF_MODULES_CACHE)`。
- `check_imports` 会对文件里出现的顶层包（typing、torch、transformers）调 `importlib.import_module`。
- `sys.modules` 里多出两个 `transformers_modules.<目录名>.*` 模块。
- `AutoModelForCausalLM.register(<动态 OpensciConfig 类>, OpensciForCausalLM, exist_ok=True)`（4.49 `auto_factory.py` L557）写进进程级映射。但键是这个动态生成的配置类对象，只影响同一个类。`register_for_auto_class` 只设类属性。`AutoConfig` 不会把 `"opensci"` 注册进 `CONFIG_MAPPING`。
- 4.49 的 `from_pretrained` 会临时 `torch.set_default_dtype(...)`（L4126），到 L4310 才恢复，中间没有 try/finally。加载中途报错时，进程的默认 dtype 会停留在请求的 dtype 上。fp32 加载没有影响；bf16 加载出错时会污染同一进程后续创建的张量。

结论：不会影响同一进程里其他模型的计算。仍建议一个模型一个进程（不要在同一进程里接着加载我们自己的模型）。

### 2.6 对计划中安全措施的意见

- 加载前核对源文件哈希（`check_1600_osr_sanity.py` L139–143）是真正的闸门。加载后核对 `sys.modules[...].__file__` 的哈希（L148–151）只是审计，因为那时代码已经执行过了。两者都要。脚本对两个模块都做了，好。
- 离线变量和 `HF_MODULES_CACHE` 必须在导入 transformers/huggingface_hub 之前设好：两者在导入时就读取（4.49 `utils/hub.py` L99）。脚本 L28–29 在 L35 之前，满足要求。lm-eval CLI 要在 shell 里 export。
- 每次运行前清空 `HF_MODULES_CACHE`（脚本固定用 `/root/autodl-tmp/lm05b_agents/hf_modules_osr`）。4.49 用 `filecmp.cmp` 浅比较来决定是否覆盖缓存副本，加载后的哈希核对能兜底。
- 加上 `use_safetensors=True`，禁止回退到 pickle 格式的 `.bin`（目前目录里只有 safetensors，这一条是纵深防御）。
- 其他数据文件：`model.safetensors` 是安全格式；tokenizer.json、vocab.json、tokenizer_config.json、special_tokens_map.json 都是 JSON。但 lm-eval 会对分词器也传 `trust_remote_code`，所以要 grep `tokenizer_config.json` 里有没有 `auto_map`。有的话 AutoTokenizer 会去找代码：目录里没有别的 .py，会明确报错；如果写的是 `repo--module.Class` 形式，会尝试联网，离线状态下同样报错。建议给这两个 JSON 也钉哈希（脚本目前只钉了 config.json）。

## 3. 评测正确性（在 transformers 4.49.0 下）

### 3.1 因果掩码怎么构造【确认】

- **eager**：`_update_causal_mask`（L631–694）调 `_prepare_4d_causal_attention_mask_with_cache_position`（L696–750）。
  - 先建一个 (S, target) 的矩阵，填满 `finfo(dtype).min`，做 `triu(diagonal=1)`（L738），再乘 `arange(target) > cache_position`（L739），只遮住未来位置；然后扩到整个 batch（L740）。
  - 传了 2D mask 时，再把 padding 列也设成 min（L741–748）。
  - 没有 mask 时 `target_length = past+S+1`（L668），多出一列；eager 在 L220 把它切到 key 的长度。
- **sdpa**：
  - mask 为 None 或全 1、且 q_len==kv_len（或 q_len==1）时，`_ignore_causal_mask_sdpa` 返回 True，`_update_causal_mask` 返回 None（L651–658）。这时 4.49 的 `sdpa_attention_forward` 取 `is_causal = causal_mask is None and q_len > 1`。这套因果实现与 eager 的显式掩码相互独立，所以 eager 与 sdpa 的对比有意义。
  - 有 padding 时传 4D 浮点掩码，4.49 会把它切到 kv 长度。
  - 在 CUDA/XPU 上对完全被遮住的行做 `_unmask_unattended`（L682–692）；CPU 上不做。但遮罩值是有限的 min 而不是 -inf，全遮住的行 softmax 后是均匀分布，不会出 NaN。
- **flash_attention_2**：直接把 2D mask 传下去（L639–642）。
- 与上游唯一的差别是 L744（见第 1 节）。

### 3.2 eval 模式下 attention_dropout=0.1 是否真的关闭【确认】

- L304：不在训练模式时传入 0.0；eager 里 L224 还有 `training=module.training` 双保险；sdpa 用的是 `dropout_p=dropout`。
- 4.49 `from_pretrained` 末尾会调 `model.eval()`（`modeling_utils.py` L4343），脚本自己也显式调用了。模型里没有别的 Dropout 模块。
- 唯一的风险是有人调用了 `model.train()`，确定性检查能抓到。

### 3.3 qk_layernorm【确认】

- 用的是 RMSNorm（`OpensciRMSNorm`，L59–73：在 fp32 下求均方并乘 rsqrt，转回输入 dtype 后再乘权重），不是 LayerNorm：不减均值，没有偏置。
- 维度是 `config.head_dim`=64，作用在 (B, H, T, 64) 的最后一维；16 个头共享同一组 64 维权重（L258–259、L277–279）。
- eps 用 `config.rms_norm_eps`（1e-5）。config.json 里的 `layer_norm_eps`（1e-5）全文没有被引用；`pretraining_tp` 也没被引用。
- 顺序是：投影（含偏置）→ qk-norm → RoPE → 写入缓存。V 不做归一化。
- 是否与训练时一致【推测】：Megatron 的 `--qk-layernorm` 也是按每头维度、在 RoPE 之前做归一化，与这里一致。如果训练时用的是带偏置的 LayerNorm 版本，权重文件里会有 q/k_layernorm 的 bias，加载时会出现 unexpected keys（脚本已断言 unexpected keys 为空）。

### 3.4 RoPE 写法与 rope_theta【确认】

- rotate-half（NeoX/Llama 式）：`rotate_half` 在 L143–147，`emb = cat(freqs, freqs)` 在 L132。不是 GPT-J 的交错式。
- 频率：L94 取 `ROPE_INIT_FUNCTIONS["default"]`，即 4.49 的 `_compute_default_rope_parameters`（`modeling_rope_utils.py` L59–68）：
  - base=`config.rope_theta`=10000，dim=head_dim×partial_rotary_factor（缺省 1.0）=64；
  - `inv_freq = 1/10000^(arange(0,64,2)/64)`，用 fp32 计算；`attention_scaling=1.0`。
- 前向在关闭 autocast 的情况下用 fp32 算 cos/sin（L125–134），然后转成输入的 dtype（L140）。bf16 运行时 cos/sin 是 bf16，与上游 Llama 相同。
- `rope_scaling=null`，所以 `rope_type="default"`，`_dynamic_frequency_update` 不会触发。
- 是否与训练时一致【推测】：Megatron 默认用非交错写法，与这里一致；但最终取决于转换脚本有没有重排 q/k 权重。只能靠 BPB 和负对照（6.C）来判断。

### 3.5 偏置【确认】

- q/k/v/o 都有偏置（`attention_bias=True`，L244–255）。
- MLP 的 gate/up/down 都有偏置（`mlp_bias=True`，L183–185）。
- `lm_head` 没有偏置（L764）；所有 RMSNorm 都只有权重。

### 3.6 词嵌入绑定【确认】

- `_tied_weights_keys=["lm_head.weight"]`（L757）加上 `tie_word_embeddings=True`：4.49 的 `tie_weights()` 让 `lm_head.weight` 与 `model.embed_tokens.weight` 共用同一个 Parameter，加载前后各调一次。
- 如果文件里两个键都在、数值又不同，4.49 不会报警（v5 才会报），最终保留哪个由加载顺序决定。见 6.A2。
- decisions.md 10:10 从 safetensors 头读到 403.6M 参数，与绑定后的唯一参数数 403,639,040 相符；不绑定应为 455,150,336。由此推断文件里没有单独的 `lm_head.weight`，建议加断言确认。

### 3.7 最后的归一化【确认】

最后一层之后接 `self.norm`（RMSNorm(1024, 1e-5)，L511、L617），然后才是 lm_head。`output_hidden_states` 的最后一项是归一化之后的值（L619–621）；逐层对齐时要注意。

### 3.8 没传 position_ids 或 attention_mask=None 时【确认】

- `cache_position = arange(past, past+T)`（L561–565），`position_ids = cache_position.unsqueeze(0)`（L567–568），整批共用，不看 mask。
- `attention_mask=None` 时就是纯因果掩码。
- 因此：没有填充或只有右填充时完全正确；左填充时必须传 mask。传了 mask 之后，真实 token 的位置号会被 pad 的个数整体平移；但 RoPE 只依赖相对位置（qk-norm 在 RoPE 之前，不破坏这一点），数学上等价，只有浮点误差。

### 3.9 lm-eval 批量评测时的左/右填充【推测，需对照实例上安装的 lm-eval 源码】

- lm-eval 的 HF 后端在算 loglikelihood（完形、多选）时，把请求右填充成一批，只给因果模型传 input_ids，不传 mask 和 position_ids。按 3.1 和 3.8，pad 都在序列末尾，因果掩码保证前面的真实 token 看不到它们，所以结果正确。
- 只有 generate_until 才用左填充 + attention_mask + `generate()`；4.49 的 GenerationMixin 会按 mask 生成 position_ids（`generation/utils.py` L433）。完形任务用不到这条路径。
- 验证办法：grep 实例上 lm-eval 的 `models/huggingface.py`（看 `padding_side="right"`，以及 `_model_call` 里是不是 `self.model(inps)`），再做 6.E13 的 batch 大小不变性测试。

### 3.10 use_cache 路径【确认】

- config 里 `use_cache=true`，所以每次前向都新建一个 `DynamicCache`（L558–559），把经过 qk-norm 和 RoPE 的 K 以及 V 存进去（L283–286），随输出一起返回。
- 对单次前向的 logits 没有影响，只是多占内存；GPU 上大批量时相当可观。
- 把缓存传回去续算时：q_len>1 走显式掩码（4.49 的 sdpa 会切掉多出的那一列），q_len==1 不用掩码，两种情况都正确。
- `StaticCache` 分支（L662–663）不会被用到。建议评测时设 `use_cache=False`。

### 3.11 只在训练时生效的分支【确认】

全文 `training` 只出现在以下几处：

- L224、L304：dropout。
- L549、L587：梯度检查点，并会强制 `use_cache=False`。
- L656：`_ignore_causal_mask_sdpa` 的 `is_training` 参数，只在 tracing 时改变走哪条掩码路径，数学上等价。

除此之外，训练和评测之间没有别的差异。

### 3.12 注意力实现的选择与 CPU 上的回退【确认，读 4.49 源码】

- L288–296：默认用本文件的 `eager_attention_forward`；`_attn_implementation` 不是 eager 时去查 `ALL_ATTENTION_FUNCTIONS`；sdpa 且 `output_attentions=True` 时，这一次调用回退到 eager。
- 每次前向都会读 `config._attn_implementation`，所以脚本在运行时切换 eager/sdpa 是有效的（4.49 `configuration_utils.py` L359–372 有 setter）。
- 4.49 的选择逻辑：
  - 显式指定 `"sdpa"` 时做硬检查（要求 `_supports_sdpa=True` 且 torch≥2.1.1）。
  - 不指定时默认 sdpa，做软检查，不满足条件才静默退回 eager。
  - `"flash_attention_2"` 需要 flash_attn 包和 CUDA，在 CPU 上会明确报错，不会自动降级。
- CPU 上的 sdpa 走 PyTorch 的 CPU 内核（无掩码时可走 CPU flash 内核，有掩码时走 math 内核）。fp32 下与 eager 的差异应在 1e-5 量级。
- L397 标了支持 flex_attention，但不建议用。

### 3.13 其他

- 【确认】logits 不升精度（L860–862，上游原样）。bf16 运行时 logits 是 bf16，下游 log_softmax 的精度也随之受限。只要所有模型用同一种 dtype，结果就可比。
- 【确认】`architectures: ["OpenSciForCausalLM"]`（S 大写）与类名 `OpensciForCausalLM` 不一致。HF 的 Auto 加载走 auto_map，不受影响；按 architectures 找类的工具（如 vLLM）会明确报错。
- 【确认】`max_position_embeddings=4096` 没有长度检查。脚本的 BPB 文档截到 2048，lm-eval 用 4096 作 max_length，都在范围内。
- 【确认】词表 50304 比分词器实际的词表大；多出来的行从未作为预测目标出现。BPB 照常在全部 50304 个 logits 上做 softmax。

## 4. 与 transformers 5.27.1 的兼容性

### 4.1 逐项对照

| # | 被审代码 | 5.27.1 的状态 | 后果 | 标注 |
| --- | --- | --- | --- | --- |
| 1 | L42–49 `from transformers.utils import (LossKwargs, …)`（`LossKwargs` 在 L43） | 已删除，改名为 `TransformersKwargs`（`utils/generic.py` L970） | **导入时 ImportError** | 确认（探针实测） |
| 2 | L94 `ROPE_INIT_FUNCTIONS[self.rope_type]` | 只剩 dynamic/linear/llama3/longrope/proportional/yarn，没有 `"default"`（`modeling_rope_utils.py` L686–693） | **构造时 KeyError: 'default'** | 确认（探针打印了键） |
| 3 | L86–89 读 `config.rope_scaling` | v5 把 `rope_scaling` 改成 `rope_parameters` 的别名属性（`configuration_utils.py` L727–737）；配置初始化后它是 `{"rope_type":"default","rope_theta":10000}`，不是 None | rope_type 仍是 "default"，归入第 2 条；theta 碰巧等于 v5 默认值 10000 | 确认（读码推演） |
| 4 | 配置文件 L23、L196 `rope_config_validation` | 还在，但只是转调 `standardize_rope_params()` 和 `validate_rope()` 的弃用垫片（L1177–1191） | 只有 FutureWarning | 确认 |
| 5 | 配置文件 L22 `PretrainedConfig` | 是别名（L1733）。v5 基类是 strict dataclass，`__init_subclass__` 会把子类也变成 dataclass，但子类有自定义 `__init__` 时保留它（L525–547）；`qk_layernorm`、`layer_norm_eps` 等未声明的键在 `__post_init__` 的 kwargs 循环里 setattr（L507–513） | 配置能构造出来 | 确认（读码推演，未执行） |
| 6 | L757 `_tied_weights_keys = ["lm_head.weight"]` | v5 要求 dict `{target: source}`（L1116）。`tie_word_embeddings=True` 时 `get_expanded_tied_weights_keys` 会调用 `tied_mapping.keys()`（L2491–2505），对列表没有兼容处理 | **post_init 时 AttributeError** | 确认（读码） |
| 7 | L97 非持久 `inv_freq` + L403–412 自定义 `_init_weights` | v5 一律在 meta 设备上构造（L3850），加载后把所有非持久 buffer 换成 `torch.empty_like`（L4952–4955），指望 `_init_weights` 重算。基类的 `_init_weights` 对 RotaryEmbedding 有专门的分支（L2359–2371），但被 L403 覆盖了 | **`inv_freq` 是未初始化内存，不报错，结果错** | 确认（读码；只有 1、2、6 都被绕过才会走到这里） |
| 8 | L406、L410 `module.weight.data.normal_` | 对远程代码，v5 `_initialize_weights` 只在一个模块的全部参数都已加载时才跳过（L2373–2397）；`.data.normal_` 不受 `init.guard_torch_init_functions` 保护 | 只要某个模块缺了任意一个参数（比如偏置），它已经加载好的权重也会被重新随机化，不报错 | 确认（读码；前提是有缺失的键） |
| 9 | L663 `StaticCache.get_max_cache_shape()` | 已删除（探针结果 False） | 只有静态缓存路径会 AttributeError | 确认 |
| 10 | L665–669 显式掩码比 kv 多一列 | v5 的 `sdpa_attention_forward` 不再把掩码切到 kv 长度（4.49 会切） | 显式掩码路径（带缓存续算、tracing）形状不符，报错 | 确认（读码） |
| 11 | L29、L652、L692 `AttentionMaskConverter` | 还在，但整个文件标为弃用（L15、L31），每次调用都发 FutureWarning；逻辑与 4.49 相同 | 能用 | 确认 |
| 12 | L395 `_supports_flash_attn_2`；L398–400 `_supports_cache_class`/`_supports_quantized_cache`/`_supports_static_cache` | v5 改为看 `_supports_flash_attn`（L1863 只在错误信息里提到旧名）；后三个不再被读取 | 请求 FA2 时报错；其余被忽略 | 确认 |
| 13 | L544、L842、L932 `config.use_return_dict` | 弃用属性，返回 `return_dict`（L650–652） | 只有警告 | 确认 |
| 14 | L28、L756 直接继承 `GenerationMixin` | 仍然支持；`add_generation_mixin_to_remote_model` 对已经直接继承的类不做改动 | 无 | 确认 |
| 15 | L50、L787 `deprecate_kwarg(..., version="4.50")`；L789 `replace_return_docstrings`；`add_start_docstrings*` | 都还在，签名兼容 | 无 | 确认（探针） |
| 16 | L41、L79 `ALL_LAYERNORM_LAYERS` | 还在（`pytorch_utils.py` L33） | 无 | 确认（探针） |
| 17 | L27 `Cache`/`DynamicCache`；L30 `FlashAttentionKwargs`；L40 `Unpack` | 都在；`DynamicCache()` 可以无参构造 | 无 | 确认（探针） |

### 4.2 5.27.1 下的实际加载顺序与结论

`AutoConfig` 加载成功（有几条 FutureWarning）→ 导入 `modeling_opensci.py`，在 L42–49 报 `ImportError: cannot import name 'LossKwargs'`。此前执行的 L20–41 都只是导入，没有副作用。**结论：在 5.27.1 下不能加载，而且是明确报错，不会静默算错。**

### 4.3 为什么不能用垫片硬跑

把第 1、2、6 条逐个绕过去并不难（加一个 `LossKwargs` 别名、往字典里补 `"default"`、把绑定键改成 dict），而且绕过之后模型能跑起来。但第 7 条会让 `inv_freq` 变成未初始化内存，RoPE 频率就是垃圾值；第 8 条在有缺失键时会重新随机化已加载的权重。这两条都不报错。更麻烦的是，计划中的确定性检查（同一个模型跑两次）、eager 与 sdpa 对比、因果性检查都**发现不了第 7 条**：同一次加载里 buffer 是固定的，两条注意力路径用的也是同一组错误频率。只有 BPB 或独立前向才能发现。所以结论是：要么用 4.49.0，要么自己写 v5 原生的移植版，并逐 logits 对拍 4.49 的结果（第 5 节）。

### 4.4 对 decisions.md 的更正

2026-12-28 10:10 记录“open-sci-ref needs its own modeling_opensci.py … all 8 transformers names it imports exist in 5.27.1”，这个结论不成立。原因如下：

- 那 8 个名字是 `check_1010_refs.py` L37–40 手挑的子集；实际上 modeling 文件导入了 24 个 transformers 名字，配置文件另有 2 个。
- 漏掉的 `LossKwargs` 在 5.27.1 里不存在。
- 名字存在也不代表语义兼容，见第 2、6、7 条。

请决策智能体核实后改正记录。

## 5. 运行环境建议

**推荐做法：在 4.49.0 下运行，以叠加包目录的方式**，即 `check_1600_osr_sanity.py` 的 `--tf` 方案。准备一个只装了 transformers==4.49.0、tokenizers==0.21.0、huggingface_hub==0.29.3 的包目录，插到 `sys.path` 最前面；其余的包（torch 2.9.0、numpy、safetensors、accelerate 等）继续用 `lm05b_eval` 自己的。要点：

1. 用 `pip install --target DIR --no-deps …` 安装，并列出目录内容：里面只应有这三个包、它们的 dist-info 和 bin。漏了 `--no-deps`，pip 会把 numpy、requests 等也装进去，把 venv 里的版本遮住。如有条件，按 PyPI 公布的 sha256 核对三个 wheel（`--require-hashes`）。
2. 运行时断言并记录 transformers、tokenizers、huggingface_hub 三个包的版本和 `__file__`（脚本目前只断言了 transformers）。
   - 4.49 导入时会做依赖版本检查（`dependency_versions_check.py`：tokenizers>=0.21,<0.22，huggingface-hub>=0.26,<1.0）。
   - 装了 accelerate 时，4.49 会在模块导入阶段 `from accelerate.utils import check_tied_parameters_on_same_device, …`（`modeling_utils.py` L118–135）。
   - 这些不兼容都会明确报错。
3. torch 2.9.0 配 transformers 4.49.0 这个组合没有经过官方测试：4.49 发布时最新的 torch 是 2.6【推测可用】。先在叠加环境里跑一次不含第三方代码的冒烟测试：用 4.49 自带的 `LlamaForCausalLM` 构造一个 2 层的小模型，对比 eager 和 sdpa 的前向。容器测试用的是 torch 2.8.0，不能代表实例。
4. CPU 检查跑在正在训练的实例上，不需要 GPU。设 `CUDA_VISIBLE_DEVICES=""`，保证不会在训练卡上建 CUDA 上下文，零成本。nice 19、3 线程照旧。
5. 一个参考模型一个进程（见 2.5 的默认 dtype 问题）。脚本按顺序在同一进程里加载四个参考模型，都是 fp32，可以接受；但不要在这个进程里再加载我们自己的模型。
6. 目录名含 `.`（见发现 5）：加载时用软链接，如 `osr001_0p4b_dclm_iter6000`。注意脚本的 `CFG16` 是按目录名查的，要同步改；或者先在容器测试里用含点的目录名复现一次。

**GPU 上跑 lm-eval：**

- 同样用叠加包：`PYTHONPATH=$TF python -m lm_eval …`。如果误加了 `-I`，PYTHONPATH 会被忽略、退回 5.27.1，然后在 L43 明确报错，不会静默。也可以单独建一个 venv（不带 `.pth`）。
- 关键在于“所有模型用同一个 lm-eval 版本、同一套任务配置”（08:41 的决定）。先确认 `lm05b_eval` 里的 lm-eval 能在 4.49 下导入并加载模型；如果它给 `from_pretrained` 传的是新式参数 `dtype=`，4.49 会把它转给模型的 `__init__`，从而 TypeError，也是明确报错。如果两边不能共用同一个版本，宁可换一个两边都兼容的 lm-eval 版本，把全部模型重跑一遍，也不要用两个版本的结果混着比。
- transformers 4.49 和 5.27.1 的分词器封装不同，即使是同一个 tokenizer.json，也要抽样核对 lm-eval 的请求在两个环境里编码出的 id 逐个相同。这一条关系到对比是否公平。

**不推荐：** 在 5.27.1 里给这份代码打兼容补丁（4.3 节）。如果将来要在主环境里跑，应该自己写 v5 原生的移植版（Llama + 每头 qk RMSNorm + dict 式 `_tied_weights_keys` + 正确的 `inv_freq` 初始化），用 4.49 的运行结果逐 logits 对拍。如果检查发现 MLP 偏置全为 0，也可以考虑映射到原生的 Qwen3（每头 q/k RMSNorm 在 RoPE 之前，`attention_bias` 可配，但 MLP 没有偏置）。两种做法都需要另行验证。

## 6. 还应加的最少检查（针对“能跑但算错”）

`check_1600_osr_sanity.py` 已经做了这些：加载前钉住 .py 和 config.json 的哈希；加载后核对两个实际导入模块的哈希；断言加载信息；检查绑定、确定性、因果性（sdpa）、eager 与 sdpa 一致、独立纯 torch 前向（最终 logits，以及第 0 篇文档），以及加 EOS 前缀的 BPB。`indep_forward` 我逐行看过：它与被审代码的约定一致（RMSNorm、qk-norm 在 RoPE 之前、rotate-half、显式 -inf 因果掩码、SwiGLU、输出头直接用 embed 权重），写法上是独立实现。建议补充：

**A. 加载完整性**
1. 断言 `n_params == 403_639_040`（绑定后的唯一参数数）。
2. 绑定只用 `data_ptr` 是否相等来判定（`or torch.equal` 会把“没绑定但数值相同”也当成绑定）。读 safetensors 头：如果存在 `lm_head.weight`，它必须与 `model.embed_tokens.weight` 逐位相等。4.49 遇到两个键都在且不同的情况会静默只留一个，`loading_info` 和独立前向都看不出来。
3. `use_safetensors=True`（2.6）。
4. 作为第二道检查：qk-norm 权重不应全为 1，偏置不应全为 0。转换时漏写的话，这些位置会被初始化值顶上；4.49 下它们本该出现在 missing_keys 里，脚本已经断言过。

**B. 填充与批量**（lm-eval 要用到，现有检查全是 batch=1、不带 mask）

5. 右填充、不带 mask：把长度为 96、60、33 的三条序列右填充成一批，真实位置上的 logits 应与单条前向一致（fp32 下 < 1e-5）。
6. 左填充、带 attention_mask：同样要求真实位置上的 logits 与单条前向一致，误差 < 1e-4（position_ids 不平移也应一致，见 3.8）。再测全 1 的 mask 与 None 结果一致。
7. `use_cache=False` 与默认的 True 结果一致；在 eager 下也做一次因果扰动（现有的因果检查只在 sdpa 上做）。

**C. 约定负对照**（独立前向与被测代码共享“我们以为的约定”，抓不到转换或约定上的错）

8. 在 2–4 篇文档上，用 `indep_forward` 的几个变体算 nats/token：GPT-J 式交错 RoPE、qk-norm 放在 RoPE 之后、去掉 qk-norm、gate/up 互换、theta=500000。发布版的写法必须明显最好，比如领先 >0.05 nats/token。如果某个变体持平或更好，就停下来查转换。思路与 16:00 给 DataDecide 转换器登记的 C1/C2 负对照相同。

**D. BPB 计算**

9. 断言 `truncated_docs == 0`。截断时分子少算了 token，分母 NB 却仍是全文字节数，BPB 会偏低。
10. 往返核对：`ours_tok.encode(text, add_special_tokens=False).ids == toks[1:].tolist()`，确保参考模型看到的文本就是我们的模型打分的那段字节（现在只核对了 token 数）。注意在叠加环境里，`tokenizers` 是 0.21.0，我们自己的 tokenizer.json 也由它来解码。
11. 量级锚点：在同样的 32 篇文档上，与 Pythia-410M 和我们自己的检查点比较。iter8000 不应明显差于 iter6000。任何“好得离谱”的结果都先怀疑因果泄漏。
12. 逐层比对只在独立前向对不上时再做（注意 `output_hidden_states` 的最后一项在 final norm 之后，见 3.7）。

**E. GPU 上的 lm-eval**

13. 先用 `--limit 200` 跑 1–2 个任务，batch_size 取 1 和 32（或 auto）各跑一次，用 `--log_samples` 逐条对比 loglikelihood（bf16 容差约 1e-2，fp32 约 1e-4）。这能直接检验 lm-eval 实际用的填充方式。
14. 记录实际的 dtype（`next(model.parameters()).dtype`）和 `config._attn_implementation`，所有模型用同一种 dtype。bf16 下 logits 不升精度（L860–862），lm-eval 的 log_softmax 也就在 bf16 上算。0.4B 模型在 A800 上用 fp32 跑成本不高，可以考虑所有模型统一用 fp32。
15. model_args 加上 `use_cache=False`：省显存，不改变结果。
16. 核对 tokenizer_config.json 里没有 `auto_map`，并给它钉哈希（2.6）。

## 7. 改进建议与计划复核

- 改进建议：
  1. 采纳第 6 节的 A1、A2、B5–B7、C8、D9、D10。改动都在 `check_1600_osr_sanity.py` 内，CPU 上预计多花几分钟【推测】。
  2. lm-eval 先做 E13 的 batch 不变性冒烟测试，再跑全量。
  3. 更正 decisions.md 10:10 的那条记录（4.4 节）。
- 计划复核：这次审查把参考模型评测的风险收窄到两件事上：环境版本（必须用 4.49），以及各模型的 lm-eval 口径是否一致。主模型的训练不受影响。另外，decisions.md 10:10 和 11:15 已记录 open-sci-ref 的 iter6000/8000 处在 25,000 步的 warmup 之内（这不是本次的新发现）。所以即使这些数字算对了，也只能作为描述性的参照，撑不起“同算力下领先”的结论。11:15 建议以 DataDecide-300M 的最终检查点作为主比较对象，本审查支持这个排序。framing 和 item 9 仍需用户来定。
