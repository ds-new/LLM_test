"""目标机 CPU 合并至独立评测目录；不修改基座或适配器。"""
import os
from pathlib import Path

if __name__=='__main__':
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    import torch
    output=Path(os.environ['R2_EVAL_MODEL_PATH'])
    output.mkdir(exist_ok=False)
    base=os.environ['MODEL_PATH']
    model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16)
    model=PeftModel.from_pretrained(model,os.environ['R2_ADAPTER_PATH'],local_files_only=True)
    model.merge_and_unload().save_pretrained(output,safe_serialization=True)
    AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False).save_pretrained(output)
