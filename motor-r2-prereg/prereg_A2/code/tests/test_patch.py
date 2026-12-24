"""The run-time corrections in apx/seed_patch: the LoRA modules of GLM-4 are corrected on import, with and without the seed patch; and the agreement check."""
import json, os, subprocess, sys
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
from apx import agree

STUB = "class Glm4ForCausalLM:\n    packed_modules_mapping = {'qkv_proj': ['q_proj', 'k_proj', 'v_proj'], 'gate_up_proj': ['gate_proj', 'up_proj']}\n"


@pytest.mark.parametrize('seeds', [False, True])
def test_glm_mapping(tmp_path, seeds):
    d = tmp_path / 'vllm/model_executor/models'; d.mkdir(parents=True); [(p / '__init__.py').write_text('') for p in (d, d.parent, d.parent.parent)]; (d / 'glm4.py').write_text(STUB); (d / 'llama.py').write_text(STUB.replace('Glm4', 'Llama')); (tmp_path / 'vllm/entrypoints').mkdir(); (tmp_path / 'vllm/entrypoints/__init__.py').write_text('')
    (tmp_path / 'vllm/entrypoints/llm.py').write_text('class LLM:\n    def __init__(self, seed=0): self.seed = seed\n'); run = tmp_path / 'run'; run.mkdir()
    env = {**{k: v for k, v in os.environ.items() if not k.startswith('R2_')}, 'PYTHONPATH': f"{HERE / 'apx/seed_patch'}:{tmp_path}", 'R2_RUN_DIR': str(run), **(dict(R2_SEED_PATCH='1', R2_SAMPLING_SEED='7', R2_LORA_INIT_SEED='8') if seeds else {})}
    code = "import json; from vllm.model_executor.models import glm4, llama; from vllm.entrypoints.llm import LLM; print(json.dumps([glm4.Glm4ForCausalLM.packed_modules_mapping, llama.LlamaForCausalLM.packed_modules_mapping, LLM(seed=1).seed]))"
    g, l, seed = json.loads(subprocess.run([sys.executable, '-c', code], env=env, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout)
    assert g == {'qkv_proj': ['q_proj', 'k_proj', 'v_proj'], 'gate_up_proj': ['gate_up_proj']} and l['gate_up_proj'] == ['gate_proj', 'up_proj'] and seed == (7 if seeds else 1)
    ev = [json.loads(x)['kind'] for x in (run / 'seed_patch.jsonl').read_text().splitlines()]; assert ev == ['glm_lora'] + ['vllm'] * seeds


@pytest.mark.parametrize('kind', ['Glm4', 'Qwen3'])
def test_agreement_with_a_tiny_model(tmp_path, kind):
    """peft side only, on the CPU: with the probabilities of the adapted model itself the difference is zero with the adapter and large without it; an engine
    that leaves out one kind of module is noticed"""
    torch = pytest.importorskip('torch'); tr = pytest.importorskip('transformers'); pytest.importorskip('peft'); from peft import LoraConfig, get_peft_model
    torch.manual_seed(0); cfg = getattr(tr, kind + 'Config')(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128, pad_token_id=0, eos_token_id=1); m = getattr(tr, kind + 'ForCausalLM')(cfg); m.save_pretrained(tmp_path / 'm')
    p = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules='all-linear', task_type='CAUSAL_LM')); assert any('gate_up_proj' in n for n, _ in p.named_modules()) == (kind == 'Glm4')
    for n, w in p.named_parameters():
        if '.lora_B.' in n: torch.nn.init.normal_(w, std=.3)
    p.eval(); p.save_pretrained(tmp_path / 'a'); T = [(torch.randint(2, 64, (7 + i,)).tolist(), torch.randint(2, 64, (9,)).tolist()) for i in range(3)]

    def rows():
        out = []
        for P, C in T:
            with torch.no_grad(): q = torch.softmax(p(input_ids=torch.tensor([P + C])).logits[0, len(P) - 1:-1], -1)
            out.append(dict(prompt=P, reply=C, p=[float(q[j, c]) for j, c in enumerate(C)]))
        return out
    f = lambda r: agree.judge(agree.with_peft(str(tmp_path / 'm'), tmp_path / 'a', r, 'cpu', 'float32')); d = f(rows()); kinds = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'down_proj'} | ({'gate_up_proj'} if kind == 'Glm4' else {'gate_proj', 'up_proj'})
    assert d['ok'] and d['with_adapter'] < 1e-6 and d['without_adapter'] > 5e-4 and set(d['without_kind']) == kinds and min(d['without_kind'].values()) > 1e-5 and d['tokens'] == 27 and d['replies'] == 3
    for n, x in p.named_modules():
        if n.endswith('down_proj') and hasattr(x, 'scaling'): x.scaling['default'] = 0.
    d = f(rows()); assert not d['ok'] and d['without_kind']['down_proj'] < 1e-6 < d['with_adapter'] < agree.NEAR
