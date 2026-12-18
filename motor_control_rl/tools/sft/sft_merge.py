"""Merge SFT LoRA adapter into base -> new model dir; non-weight files copied byte-identical; MERGE_INFO.json; logits check.
usage: python sft_merge.py --base <base dir> --adapter <out>/adapter --out <new dir> [--merge-dtype float32]"""
import argparse, hashlib, json, shutil, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
p = argparse.ArgumentParser()
p.add_argument('--base', required=True); p.add_argument('--adapter', required=True); p.add_argument('--out', required=True)
p.add_argument('--merge-dtype', default='float32', choices=['float32', 'bfloat16'])
p.add_argument('--save-dtype', default='bfloat16'); p.add_argument('--tol-top1', type=float, default=0.98)
a = p.parse_args()
base, adp, out = Path(a.base), Path(a.adapter), Path(a.out)
def digest(root):   # same algorithm as rl/autodl/eval_identity.artifact_digest
    rec = []
    for f in sorted(root.rglob('*')):
        if f.is_symlink(): sys.exit(f'symlink in {root}: {f}')
        if f.is_file(): rec.append((f.relative_to(root).as_posix(), hashlib.sha256(f.read_bytes()).hexdigest()))
    return hashlib.sha256(json.dumps(rec, separators=(',', ':')).encode()).hexdigest()
out.mkdir(parents=True, exist_ok=False)
bd, ad = digest(base), digest(adp)
md, sd = getattr(torch, a.merge_dtype), getattr(torch, a.save_dtype)
tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
msgs = [{'role': 'system', 'content': 'You are a motor control engineer.'},
        {'role': 'user', 'content': 'Give the controller gains as a single ```json block.'}]
ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + '```json\n{"kp": 1.0',
          add_special_tokens=False, return_tensors='pt')['input_ids']
m = AutoModelForCausalLM.from_pretrained(base, dtype=md, local_files_only=True)
m = PeftModel.from_pretrained(m, adp, local_files_only=True).eval()
with torch.no_grad():
    ref = m(ids).logits.float()
    with m.disable_adapter(): b0 = m(ids).logits.float()
merged = m.merge_and_unload().to(sd)
merged.save_pretrained(out, safe_serialization=True, max_shard_size='5GB')
del m, merged
for f in base.iterdir():     # tokenizer, chat_template, generation_config, config.json: byte-identical copies
    if f.is_file() and not (f.suffix in ('.safetensors', '.bin', '.pt') or f.name.endswith('.index.json')):
        shutil.copyfile(f, out/f.name)
r = AutoModelForCausalLM.from_pretrained(out, dtype=sd, local_files_only=True).eval()
with torch.no_grad(): got = r(ids).logits.float()
diff = (got-ref).abs().max().item(); eff = (ref-b0).abs().max().item()
top1 = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
import transformers, peft
info = dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), base=str(base), base_digest=bd,
            adapter=str(adp), adapter_digest=ad, adapter_config=json.loads((adp/'adapter_config.json').read_text()),
            merge_dtype=a.merge_dtype, save_dtype=a.save_dtype, digest_algo='rl/autodl/eval_identity.artifact_digest',
            check=dict(tokens=ids.shape[1], max_abs_logit_diff_merged_vs_peft=diff, adapter_effect_max_abs=eff,
                       top1_agreement=top1, ok=top1 >= a.tol_top1 and diff < max(eff, 1e-6)),
            versions=dict(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__))
(out/'MERGE_INFO.json').write_text(json.dumps(info, indent=2))
print(json.dumps(info['check']), 'merged_digest(after MERGE_INFO)=', digest(out))
sys.exit(0 if info['check']['ok'] else 3)
