"""Configuration dataclasses and YAML loading.

Three config files drive a run:
  * model config  (ModelConfig)  -> architecture, mirrors HF Qwen3_5TextConfig where possible
  * train config  (TrainConfig)  -> optimizer, schedule, batch, logging, checkpointing
  * data config   (DataConfig)   -> mixture of tokenized sources + validation domains
"""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import yaml


# ----------------------------------------------------------------------------- model
@dataclass
class ModelConfig:
    name: str = "lm05b"
    vocab_size: int = 65536
    d_model: int = 1024
    n_layers: int = 24
    # Layer pattern, repeated to n_layers. G = Gated DeltaNet (linear attention), A = gated full attention.
    # "GGGA" is the Qwen3.5 / Qwen3-Next 3:1 hybrid; "A" is a dense all-attention baseline.
    layer_pattern: str = "GGGA"

    # ---- gated full attention (Qwen3.5 style)
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 256
    attn_gate: str = "elementwise"  # elementwise (Qwen3.5, HF-exportable) | headwise | none
    qk_norm: bool = True
    rope_theta: float = 1_000_000.0
    rope_fraction: float = 0.25  # partial RoPE: rotate this fraction of each head's dims

    # ---- Gated DeltaNet
    gdn_n_heads: int = 16      # key heads
    gdn_n_v_heads: int = 16    # value heads (>= key heads, multiple of it)
    gdn_head_k_dim: int = 128
    gdn_head_v_dim: int = 128
    gdn_conv_size: int = 4
    gdn_decay: str = "scalar"   # scalar: one decay per head (Gated DeltaNet / Qwen3.5) | channel: one per key
                                # channel (Kimi Delta Attention, low-rank gate projection; not Qwen3.5-exportable)
    gdn_neg_eigval: bool = False  # beta in (0, 2) so the transition can have negative eigenvalues (state tracking;
                                  # Grazzi et al. 2024, Olmo Hybrid); not Qwen3.5-exportable
    gdn_gates: str = "scalar"   # scalar: one write strength beta per head (Gated DeltaNet, KDA) | channel: beta split into
                                # a channel-wise erase gate over the key channels and a channel-wise write gate over the
                                # value channels (Gated DeltaNet-2, Hatamizadeh et al. 2026; 2027-01-02 tiny ablation);
                                # needs gdn_decay=channel and gdn_n_v_heads == gdn_n_heads; not Qwen3.5-exportable

    # ---- MLP
    mlp_type: str = "swiglu"  # swiglu (HF-exportable) | relu2
    d_ff: int = 3072
    # Mixture of experts (2027-01-02 tiny comparison; off by default): moe_experts > 0 replaces every MLP by a router
    # over moe_experts SwiGLU experts of width moe_d_ff, moe_top_k of which run for each token (weights: the softmax
    # over all experts, renormalized over the top k), plus an always-on shared SwiGLU expert of width moe_shared_d_ff
    # (0 = none); d_ff is then unused. Dropless (no capacity limit). Load balancing per layer, in the training gradient
    # only: moe_aux_coef * E * sum_i f_i P_i (Switch / GShard; f_i = share of assignments, P_i = mean router
    # probability) and moe_z_coef * mean(logsumexp(router logits)^2) (ST-MoE router z-loss). Not Qwen3.5-exportable.
    moe_experts: int = 0
    moe_top_k: int = 2
    moe_d_ff: int = 0
    moe_shared_d_ff: int = 0
    moe_aux_coef: float = 0.01
    moe_z_coef: float = 0.001

    # ---- norms / residual
    norm_eps: float = 1e-6
    peri_ln: bool = False          # research switch: extra RMSNorm on each sublayer output (Peri-LN)

    # ---- research switches (not HF-exportable)
    value_residual: bool = False   # mix first attention layer's V into later attention layers
    xsa: bool = False              # learnable gated exclusive self-attention epilogue
    # Looped depth (2027-01-01 tiny ablation; off by default): blocks loop_start..loop_end-1 run loop_count times in a
    # row with shared weights (prelude / loop / coda, as in Saunshi et al. ICLR 2025 and Parcae). With loop_inject,
    # every pass after the first starts with x <- x + g_k * e, where e is the hidden state entering the loop and g_k a
    # per-channel gate that starts at zero (so at init the model is a plain weight-shared loop). loop_count=1 = no loop.
    loop_start: int = 0
    loop_end: int = 0
    loop_count: int = 1
    loop_inject: bool = True

    # ---- embeddings
    tie_embeddings: bool = True

    # ---- init
    init_std: float = 0.02
    out_proj_init: str = "scaled"  # scaled (std/sqrt(2L)) | zero | normal

    # ---- runtime
    max_seq_len: int = 4096
    sep_token_id: int = 0          # document separator (<|endoftext|>) starting each doc; -1 = no doc masking
    attn_backend: str = "auto"     # auto | flash | flex | sdpa
    gdn_backend: str = "auto"      # auto | fla | torch
    gdn_a_max: float = 0.0         # >0: cap exp(A_log) at this value in the GDN decay (forward clamp, zero gradient
                                   # above the cap); export_hf clamps A_log the same way. 0 = no cap
    gdn_g_floor: float = 0.0       # >0: clamp the per-token GDN log-decay g at -gdn_g_floor (forward clamp, zero
                                   # gradient below it); exp(-20) ~ 2e-9, so 20 changes no output. 0 = off
    ce_chunk_tokens: int = 8192    # chunked cross-entropy
    fused_ce: bool = True          # training: logits gradient computed chunk by chunk in the forward (no recompute)

    def layer_kinds(self) -> list[str]:
        pat = self.layer_pattern.strip().upper()
        if not pat or any(c not in "GA" for c in pat):
            raise ValueError(f"layer_pattern must use only G/A, got {self.layer_pattern!r}")
        return [pat[i % len(pat)] for i in range(self.n_layers)]

    def loop_on(self) -> bool:
        return self.loop_count > 1

    def block_order(self) -> list[int]:
        """Indices of the physical blocks in execution order: the loop block repeated loop_count times."""
        if not self.loop_on():
            return list(range(self.n_layers))
        s, e = self.loop_start, self.loop_end
        return list(range(s)) + list(range(s, e)) * self.loop_count + list(range(e, self.n_layers))

    def effective_kinds(self) -> list[str]:
        """Layer kinds in execution order (equal to layer_kinds() without a loop)."""
        kinds = self.layer_kinds()
        return [kinds[i] for i in self.block_order()]

    def hf_compatible(self) -> tuple[bool, list[str]]:
        """Whether the config maps 1:1 onto HF Qwen3_5ForCausalLM (and therefore vLLM / SGLang)."""
        problems = []
        if self.attn_gate != "elementwise":
            problems.append("attn_gate must be 'elementwise'")
        if not self.qk_norm:
            problems.append("qk_norm must be true")
        if self.mlp_type != "swiglu":
            problems.append("mlp_type must be 'swiglu'")
        if self.peri_ln:
            problems.append("peri_ln is not in Qwen3.5")
        if self.value_residual:
            problems.append("value_residual is not in Qwen3.5")
        if self.xsa:
            problems.append("xsa is not in Qwen3.5")
        if self.gdn_n_v_heads % self.gdn_n_heads:
            problems.append("gdn_n_v_heads must be a multiple of gdn_n_heads")
        if self.gdn_decay != "scalar":
            problems.append("gdn_decay=channel (Kimi Delta Attention) has no Qwen3.5 equivalent")
        if self.gdn_neg_eigval:
            problems.append("gdn_neg_eigval (beta in (0, 2)) is not in Qwen3.5")
        if self.gdn_gates != "scalar":
            problems.append("gdn_gates=channel (Gated DeltaNet-2) has no Qwen3.5 equivalent")
        if self.moe_experts > 0:
            problems.append("mixture of experts (moe_experts > 0) is not in the dense Qwen3.5 export")
        if self.loop_on():
            problems.append("looped depth (loop_count > 1) is not in Qwen3.5")
        return (not problems, problems)

    def validate(self) -> None:
        kinds = self.layer_kinds()
        if "A" in kinds:
            if self.n_heads % self.n_kv_heads:
                raise ValueError("n_heads must be a multiple of n_kv_heads")
            rot = int(self.head_dim * self.rope_fraction)
            if rot % 2 or rot <= 0:
                raise ValueError(f"rotary dims {rot} must be positive and even")
        if "G" in kinds and self.gdn_n_v_heads % self.gdn_n_heads:
            raise ValueError("gdn_n_v_heads must be a multiple of gdn_n_heads")
        if self.gdn_decay not in ("scalar", "channel"):
            raise ValueError("gdn_decay must be scalar|channel")
        if self.gdn_gates not in ("scalar", "channel"):
            raise ValueError("gdn_gates must be scalar|channel")
        if self.gdn_gates == "channel" and self.gdn_decay != "channel":
            raise ValueError("gdn_gates=channel (Gated DeltaNet-2) needs gdn_decay=channel")
        if self.gdn_gates == "channel" and "G" in kinds and self.gdn_n_v_heads != self.gdn_n_heads:
            raise ValueError("gdn_gates=channel needs gdn_n_v_heads == gdn_n_heads (fla.ops.gdn2 has no grouped form)")
        if self.attn_gate not in ("elementwise", "headwise", "none"):
            raise ValueError("attn_gate must be elementwise|headwise|none")
        if self.mlp_type not in ("swiglu", "relu2"):
            raise ValueError("mlp_type must be swiglu|relu2")
        for name in ("moe_experts", "moe_top_k", "moe_d_ff", "moe_shared_d_ff"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {v!r}")
        if self.moe_experts > 0:
            if self.moe_experts < 2:
                raise ValueError("moe_experts must be 0 (dense MLP) or >= 2")
            if not 1 <= self.moe_top_k <= self.moe_experts:
                raise ValueError(f"moe_top_k must be in 1..moe_experts, got {self.moe_top_k}")
            if self.moe_d_ff <= 0:
                raise ValueError("moe_experts > 0 needs moe_d_ff > 0 (the width of each routed expert)")
            if self.mlp_type != "swiglu":
                raise ValueError("moe_experts > 0 needs mlp_type=swiglu (the experts are SwiGLU)")
            if self.moe_aux_coef < 0 or self.moe_z_coef < 0:
                raise ValueError("moe_aux_coef and moe_z_coef must be >= 0")
        elif self.moe_d_ff or self.moe_shared_d_ff:
            raise ValueError("moe_d_ff / moe_shared_d_ff are set but moe_experts is 0 (dense MLP)")
        if self.out_proj_init not in ("scaled", "zero", "normal"):
            raise ValueError("out_proj_init must be scaled|zero|normal")
        if self.peri_ln and self.out_proj_init == "zero":
            # RMSNorm of an all-zero output has a 1/sqrt(eps) gradient: unstable.
            raise ValueError("peri_ln with out_proj_init=zero is unstable; use scaled")
        if not isinstance(self.loop_count, int) or isinstance(self.loop_count, bool) or self.loop_count < 1:
            raise ValueError(f"loop_count must be an integer >= 1, got {self.loop_count!r}")
        if self.loop_on():
            if not (0 <= self.loop_start < self.loop_end <= self.n_layers):
                raise ValueError(f"loop needs 0 <= loop_start < loop_end <= n_layers, got "
                                 f"{self.loop_start}, {self.loop_end}, {self.n_layers}")
        elif self.loop_start or self.loop_end:
            raise ValueError("loop_start/loop_end are set but loop_count is 1 (no loop)")


# ----------------------------------------------------------------------------- optimizer / schedule
@dataclass
class OptimConfig:
    lr: float = 2e-3                 # shared base LR (Muon updates are RMS-matched to AdamW)
    matrix_optimizer: str = "normuon"  # normuon | adamw  (adamw = ablation baseline: every matrix on AdamW)
    # NorMuon (hidden 2D matrices)
    muon_momentum: float = 0.95
    muon_momentum_warmup_start: float = 0.85
    muon_momentum_warmup_steps: int = 300
    muon_nesterov: bool = True
    muon_ns_steps: int = 5           # Polar Express iterations (coefficients are tabulated for 5)
    muon_rms: float = 0.2            # Moonlight RMS matching: update RMS = muon_rms * lr
    muon_split: str = "head"         # head | qkv | none  (how projections are partitioned before orthogonalization)
    normuon: bool = True             # neuron-wise second-moment normalization
    normuon_beta2: float = 0.95
    weight_decay: float = 0.1        # decoupled, applied to Muon matrices
    cautious_wd: bool = True
    # AdamW (embeddings, head, norms, gates, scalars, conv)
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    adam_wd: float = 0.0             # for AdamW 2D params that are not embeddings (gate/beta projections)
    qk_gain_wd: float = 0.0          # v3.1: decoupled weight decay on the attention QK-norm gains (zero-centred, so it pulls
                                     # the gain 1+w toward 1); 0 = off. Decision item 8 (12-28): only from the anneal start,
                                     # and only if an attention layer meets the adoption line
    lr_mult_embed: float = 1.0
    lr_mult_scalar: float = 1.0
    # clipping
    grad_clip: float = 1.0           # hard cap on global grad norm
    zclip: bool = True
    zclip_alpha: float = 0.97
    zclip_z: float = 2.5
    zclip_warmup: int = 50


@dataclass
class ScheduleConfig:
    warmup_steps: int = 1000
    decay_steps: int = 0             # 0 -> stable-only stage (WSD branch point); -1 -> decay over the whole stage
    decay_fraction: float = 0.0      # used when decay_steps == 0: decay over this fraction of the stage
    decay_start: Optional[int] = None  # default: total_steps - decay_steps
    decay_type: str = "1-sqrt"       # 1-sqrt | linear | cosine
    min_lr_ratio: float = 0.0


@dataclass
class TrainConfig:
    run_name: str = "lm05b"
    out_dir: str = "runs"
    seed: int = 1234
    seq_len: int = 4096
    micro_batch_size: int = 8        # sequences per GPU per micro-step
    global_batch_tokens: int = 1_048_576
    train_tokens: int = 50_000_000_000
    max_steps: Optional[int] = None  # overrides train_tokens if set
    init_from: Optional[str] = None  # branch from a checkpoint (weights + optimizer + data cursors)
    reset_optimizer: bool = False    # with init_from: keep weights only
    data_skip_steps: int = 0         # after resuming, discard this many steps of data (loss-spike rollback recipe)
    optim: OptimConfig = field(default_factory=OptimConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    z_loss: float = 0.0
    allow_config_change: bool = False  # resume/branch even if the model config or z-loss differs from the source
    compile: bool = True
    activation_checkpointing: bool = False
    dtype: str = "bfloat16"
    # logging
    log_interval: int = 10
    eval_interval: int = 500
    eval_tokens_per_domain: int = 2_097_152
    diag_interval: int = 500
    gdn_stats_interval: int = 50     # log raw GDN decay parameters (exp(A_log), softplus(dt_bias)) every N steps; 0 = off
    source_loss_interval: int = 100  # v3.1: every N steps, the training loss of that step split by data source; 0 = off
    ckpt_interval: int = 1000
    keep_last_ckpts: int = 3
    keep_every_ckpt: int = 10000     # milestone checkpoints kept forever (for WSD branching / averaging)
    ckpt_keep_optim: int = 0         # >0: only the newest N checkpoints keep optim.pt; older ones keep weights only
    wandb_project: str = "lm05b"
    wandb_mode: str = "auto"         # auto | online | offline | disabled
    wandb_entity: Optional[str] = None
    peak_tflops: float = 312.0       # A800/A100 dense BF16 peak, for MFU


# ----------------------------------------------------------------------------- data
@dataclass
class SourceConfig:
    name: str = ""
    path: str = ""                   # directory produced by lm05b.data.prepare
    weight: float = 1.0


@dataclass
class DataConfig:
    tokenizer: str = "tokenizer"
    sources: list[SourceConfig] = field(default_factory=list)
    val: list[SourceConfig] = field(default_factory=list)  # weight ignored
    num_workers: int = 1


# ----------------------------------------------------------------------------- loading helpers
# PyYAML follows YAML 1.1, where a number written without a dot (1e-3, 4e-3) is a string. Read such a string as the
# number it means wherever the field is not a string (2026-12-25: `--set optim.lr=1e-3` reached the optimizer as
# "1e-3" and three tiny ablations stopped at start-up).
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _as_number(v, current=None, kind: str = ""):
    if not isinstance(v, str) or isinstance(current, str) or not _NUMBER.fullmatch(v.strip()):
        return v
    num = float(v)
    as_int = ("int" in kind and "float" not in kind) or (isinstance(current, int) and not isinstance(current, bool))
    return int(num) if as_int and num.is_integer() else num


def _from_dict(cls, d: dict[str, Any]):
    if d is None:
        return cls()
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(d) - set(known)
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for k, v in d.items():
        f = known[k]
        kind = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", str(f.type))
        if isinstance(v, str) and ("float" in kind or "int" in kind) and "str" not in kind:
            v = _as_number(v, kind=kind)
        if f.type in ("OptimConfig", OptimConfig):
            v = _from_dict(OptimConfig, v)
        elif f.type in ("ScheduleConfig", ScheduleConfig):
            v = _from_dict(ScheduleConfig, v)
        elif k in ("sources", "val") and cls is DataConfig:
            v = [_from_dict(SourceConfig, s) for s in (v or [])]
        kwargs[k] = v
    return cls(**kwargs)


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_model_config(path_or_dict) -> ModelConfig:
    d = load_yaml(path_or_dict) if isinstance(path_or_dict, str) else path_or_dict
    cfg = _from_dict(ModelConfig, d)
    cfg.validate()
    return cfg


def load_train_config(path_or_dict) -> TrainConfig:
    d = load_yaml(path_or_dict) if isinstance(path_or_dict, str) else path_or_dict
    return _from_dict(TrainConfig, d)


def load_data_config(path_or_dict) -> DataConfig:
    d = load_yaml(path_or_dict) if isinstance(path_or_dict, str) else path_or_dict
    return _from_dict(DataConfig, d)


def apply_overrides(cfg, overrides: list[str]):
    """Apply CLI overrides like `optim.lr=3e-3 schedule.decay_steps=5000 compile=false`."""
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must be key=value, got {ov!r}")
        key, val = ov.split("=", 1)
        obj = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        if not hasattr(obj, parts[-1]):
            raise ValueError(f"Unknown override key {key!r}")
        current = getattr(obj, parts[-1])
        kind = ""
        if dataclasses.is_dataclass(obj):
            ftype = {f.name: f.type for f in dataclasses.fields(obj)}.get(parts[-1], "")
            kind = ftype if isinstance(ftype, str) else getattr(ftype, "__name__", str(ftype))
        setattr(obj, parts[-1], _as_number(yaml.safe_load(val), current, kind))
    if isinstance(cfg, ModelConfig):
        cfg.validate()
    return cfg


def to_dict(cfg) -> dict:
    return json.loads(json.dumps(dataclasses.asdict(cfg)))
