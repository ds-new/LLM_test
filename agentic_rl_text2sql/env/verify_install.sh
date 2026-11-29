#!/bin/bash
# verify_install.sh -- checks the slime environment on the GPU machine.
#   bash verify_install.sh [--no-sglang] [--no-megatron-gpu]
# Env: ENV_ROOT (/root/arl_env), MODEL (HF dir for the SGLang server test;
#      default: first of the known model dirs that exists), SGL_PORT (31234).
# Writes a JSON summary to $ARL_ROOT/state/env/verify.json and prints it.
# Only stops processes it started itself (its own SGLang server process group).
set -u
ENV_ROOT=${ENV_ROOT:-/root/arl_env}
ARL_ROOT=${ARL_ROOT:-/root/autodl-tmp/arl}
OUTDIR=$ARL_ROOT/state/env/verify
mkdir -p "$OUTDIR"
# shellcheck disable=SC1091
source "$ENV_ROOT/activate.sh"
DO_SGL=1; DO_MEG=1
for a in "$@"; do case "$a" in --no-sglang) DO_SGL=0 ;; --no-megatron-gpu) DO_MEG=0 ;; esac; done
SGL_PORT=${SGL_PORT:-31234}
if [ -z "${MODEL:-}" ]; then
  for m in "$ARL_ROOT/models/Qwen3-4B-Instruct-2507" "$ARL_ROOT/models/Qwen/Qwen3-4B-Instruct-2507" "$ARL_ROOT"/models/*Qwen3-4B*; do
    [ -f "$m/config.json" ] && { MODEL=$m; break; }
  done
fi
MODEL=${MODEL:-}
declare -A R
res() { R[$1]=$2; echo "== $1: $2"; }

echo "== nvidia-smi"; nvidia-smi --query-gpu=index,name,driver_version,compute_cap,memory.used,memory.total --format=csv

# 1. imports, versions, kernels in binaries ---------------------------------
python - > "$OUTDIR/imports.log" 2>&1 <<'PY'
import importlib, importlib.metadata as m, json
mods = ["torch", "torchvision", "sglang", "sgl_kernel", "flashinfer", "transformer_engine.pytorch",
        "megatron.core", "megatron.training", "torch_memory_saver", "slime", "sglang_router", "ray",
        "transformers", "fla", "tilelang", "fused_weight_gradient_mlp_cuda", "deep_gemm", "deep_ep",
        "flash_attn", "nvidia_resiliency_ext"]
out = {}
for n in mods:
    try:
        importlib.import_module(n); out[n] = "ok"
    except Exception as e:
        out[n] = f"FAIL {type(e).__name__}: {str(e)[:200]}"
for k, v in out.items(): print(f"{k:35s} {v}")
for p in ["torch", "sglang", "sglang-kernel", "flashinfer-python", "transformer-engine", "megatron-core",
          "nvidia-nccl-cu13", "nvidia-cudnn-cu13", "ray", "transformers", "flash-attn-4"]:
    try: print(f"version {p:25s} {m.version(p)}")
    except Exception as e: print(f"version {p:25s} MISSING")
json.dump(out, open("/dev/stderr", "w"))
PY
cat "$OUTDIR/imports.log"
REQ_FAIL=$(grep -E "^(torch|sglang|sgl_kernel|flashinfer|transformer_engine.pytorch|megatron.core|megatron.training|torch_memory_saver|slime|sglang_router|ray) " "$OUTDIR/imports.log" | grep -c FAIL)
res imports_required "$([ "$REQ_FAIL" = 0 ] && echo ok || echo "FAIL($REQ_FAIL)")"

SP=$(python -c 'import site; print(site.getsitepackages()[0])')
{
  for f in $(find "$SP/sgl_kernel" "$SP/transformer_engine" "$SP"/transformer_engine_torch* "$SP"/torch_memory_saver* "$SP/flashinfer" -name '*.so' 2>/dev/null | head -40); do
    archs=$(cuobjdump --list-elf "$f" 2>/dev/null | grep -oE 'sm_[0-9]+[af]?' | sort -u | tr '\n' ' ')
    ptx=$(cuobjdump --list-ptx "$f" 2>/dev/null | grep -oE 'sm_[0-9]+[af]?' | sort -u | tr '\n' ' ')
    echo "$(basename "$f") | elf: ${archs:-none} | ptx: ${ptx:-none}"
  done
} > "$OUTDIR/so_archs.log" 2>&1
cat "$OUTDIR/so_archs.log"
res sgl_kernel_has_sm120 "$(grep -E '^common_ops|sgl_kernel' "$OUTDIR/so_archs.log" | grep -q 'sm_120' && echo yes || echo "no/unknown (see so_archs.log)")"

# 2. GPU ops: torch, sgl_kernel, TE linear + attention ------------------------
python - > "$OUTDIR/gpu_ops.log" 2>&1 <<'PY'
import torch, time
r = {}
dev = torch.device("cuda:0")
print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "arch_list", torch.cuda.get_arch_list())
x = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
torch.cuda.synchronize(); t = time.time()
for _ in range(20): y = x @ x
torch.cuda.synchronize(); dt = time.time() - t
print(f"torch bf16 matmul ok, ~{20*2*4096**3/dt/1e12:.1f} TFLOPS"); r["torch_matmul"] = "ok"
try:
    import sgl_kernel
    w = torch.ones(4096, device=dev, dtype=torch.bfloat16)
    out = sgl_kernel.rmsnorm(x, w, 1e-6)
    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    print("sgl_kernel.rmsnorm max err", (out.float() - ref.float()).abs().max().item()); r["sgl_kernel_rmsnorm"] = "ok"
except Exception as e:
    print("sgl_kernel rmsnorm FAIL", repr(e)[:300]); r["sgl_kernel_rmsnorm"] = "FAIL"
try:
    import transformer_engine.pytorch as te
    lin = te.Linear(1024, 1024, params_dtype=torch.bfloat16).cuda()
    a = torch.randn(64, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
    lin(a).sum().backward(); torch.cuda.synchronize()
    print("TE Linear fwd/bwd ok"); r["te_linear"] = "ok"
except Exception as e:
    print("TE Linear FAIL", repr(e)[:300]); r["te_linear"] = "FAIL"
import os
for backend in ("fused", "flash"):
    try:
        os.environ["NVTE_FUSED_ATTN"] = "1" if backend == "fused" else "0"
        os.environ["NVTE_FLASH_ATTN"] = "1" if backend == "flash" else "0"
        os.environ["NVTE_UNFUSED_ATTN"] = "0"
        import importlib, transformer_engine.pytorch as te
        att = te.DotProductAttention(num_attention_heads=32, kv_channels=128, num_gqa_groups=8,
                                     attn_mask_type="causal", qkv_format="sbhd")
        s, b = 1024, 2
        q = torch.randn(s, b, 32, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(s, b, 8, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(s, b, 8, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        o = att(q, k, v); o.float().sum().backward(); torch.cuda.synchronize()
        print(f"TE DotProductAttention[{backend}] fwd/bwd ok"); r[f"te_attn_{backend}"] = "ok"
    except Exception as e:
        print(f"TE DotProductAttention[{backend}] FAIL", repr(e)[:400]); r[f"te_attn_{backend}"] = "FAIL"
print("RESULT", r)
PY
cat "$OUTDIR/gpu_ops.log"
res gpu_ops "$(grep RESULT "$OUTDIR/gpu_ops.log" | sed 's/^RESULT //')"

# 3. Megatron tiny GPT (TE spec) fwd/bwd on 1 GPU ------------------------------
if [ "$DO_MEG" = 1 ]; then
cat > "$OUTDIR/meg_tiny.py" <<'PY'
import os, torch
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29517")
torch.distributed.init_process_group("nccl", rank=0, world_size=1)
torch.cuda.set_device(0)
from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
parallel_state.initialize_model_parallel(1, 1)
model_parallel_cuda_manual_seed(1234)
attn_backend = os.environ.get("ATTN", "auto")
from megatron.core.transformer.enums import AttnBackend
cfg = TransformerConfig(num_layers=2, hidden_size=512, num_attention_heads=8, num_query_groups=2, kv_channels=128,
                        ffn_hidden_size=1024, gated_linear_unit=True, activation_func=torch.nn.functional.silu,
                        normalization="RMSNorm", qk_layernorm=True, add_bias_linear=False, bf16=True,
                        params_dtype=torch.bfloat16, pipeline_dtype=torch.bfloat16,
                        attention_backend=AttnBackend[attn_backend])
model = GPTModel(config=cfg, transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(qk_layernorm=True),
                 vocab_size=1024, max_sequence_length=512, position_embedding_type="rope").cuda()
ids = torch.randint(0, 1024, (2, 256), device="cuda")
pos = torch.arange(256, device="cuda").unsqueeze(0).expand(2, -1)
loss = model(ids, pos, None, labels=ids).float().mean()
loss.backward(); torch.cuda.synchronize()
print(f"MEGATRON_TINY_OK attn={attn_backend} loss={loss.item():.4f}")
torch.distributed.destroy_process_group()
PY
  for ab in auto fused flash; do
    ATTN=$ab MASTER_PORT=$((29517 + RANDOM % 1000)) timeout 600 python "$OUTDIR/meg_tiny.py" > "$OUTDIR/meg_tiny_$ab.log" 2>&1
    if grep -q MEGATRON_TINY_OK "$OUTDIR/meg_tiny_$ab.log"; then res "megatron_tiny_$ab" ok
    else res "megatron_tiny_$ab" "FAIL: $(grep -E 'Error|error' "$OUTDIR/meg_tiny_$ab.log" | tail -1 | cut -c1-200)"; fi
  done
fi
python -c "from slime.utils.arguments import parse_args; print('slime args import ok')" > "$OUTDIR/slime_args.log" 2>&1 \
  && res slime_import ok || res slime_import "FAIL (see slime_args.log)"

# 4. SGLang minimal server ----------------------------------------------------------
if [ "$DO_SGL" = 1 ]; then
  if [ -z "$MODEL" ]; then
    res sglang_server "SKIPPED (no model dir found; set MODEL=...)"
  else
    SGL_LOG="$OUTDIR/sglang_server.log"
    setsid python -m sglang.launch_server --model-path "$MODEL" --port "$SGL_PORT" --host 127.0.0.1 \
      --mem-fraction-static 0.5 --tp 1 ${SGL_EXTRA_ARGS:-} > "$SGL_LOG" 2>&1 < /dev/null &
    SGL_PID=$!
    ok=0
    for _ in $(seq 1 120); do   # up to 20 min (first start JIT-compiles kernels)
      sleep 10
      kill -0 "$SGL_PID" 2>/dev/null || break
      if curl -sf "http://127.0.0.1:$SGL_PORT/health" >/dev/null; then ok=1; break; fi
    done
    if [ $ok = 1 ]; then
      curl -s "http://127.0.0.1:$SGL_PORT/generate" -H 'Content-Type: application/json' \
        -d '{"text":"The capital of France is","sampling_params":{"max_new_tokens":16,"temperature":0}}' > "$OUTDIR/sglang_generate.json"
      cat "$OUTDIR/sglang_generate.json"; echo
      grep -qi paris "$OUTDIR/sglang_generate.json" && res sglang_server "ok ($(grep -oE 'attention_backend=[^,]*' "$SGL_LOG" | head -1))" \
        || res sglang_server "started but unexpected output"
    else
      res sglang_server "FAIL (see $SGL_LOG): $(grep -E 'Error|error' "$SGL_LOG" | tail -1 | cut -c1-200)"
    fi
    # stop only our own server (its own session / process group)
    kill -TERM -- "-$SGL_PID" 2>/dev/null; sleep 10; kill -KILL -- "-$SGL_PID" 2>/dev/null
  fi
fi

# summary ---------------------------------------------------------------------------
{
  printf '{'
  first=1
  for k in "${!R[@]}"; do
    v=${R[$k]//\\/\\\\}; v=${v//\"/\\\"}
    [ $first = 1 ] || printf ','
    printf '"%s":"%s"' "$k" "$v"; first=0
  done
  printf ',"time":"%s","model":"%s"}\n' "$(date -u +%FT%TZ)" "$MODEL"
} > "$ARL_ROOT/state/env/verify.json"
cat "$ARL_ROOT/state/env/verify.json"
