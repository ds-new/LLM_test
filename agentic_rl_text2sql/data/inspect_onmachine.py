#!/usr/bin/env python3
"""Dump small, human-readable facts for the cloud side (run on the machine):
  - the model's chat template + the tool-calling parts of it + a rendered multi-turn
    tool-call example (via transformers if present, else jinja2 like HF does)
  - field names and one sample of each raw dataset and each prepared jsonl
Writes everything under --out (default /root/autodl-tmp/arl/state/data/onmachine/)."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TOOLS = [{"type": "function", "function": {
    "name": "execute_sql", "description": "Run one read-only SQLite query and return the rows.",
    "parameters": {"type": "object", "properties": {"sql": {"type": "string", "description": "SQL query"}},
                   "required": ["sql"]}}}]
MESSAGES = [
    {"role": "system", "content": "You are a Text-to-SQL agent."},
    {"role": "user", "content": "How many singers are there?"},
    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "execute_sql", "arguments": {"sql": "SELECT count(*) FROM singer"}}}]},
    {"role": "tool", "content": "[[6]]"},
    {"role": "assistant", "content": "There are 6 singers."},
]


def render_with_jinja(template, messages, tools, add_generation_prompt):
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(messages=messages, tools=tools,
                                            add_generation_prompt=add_generation_prompt)


def model_facts(model_dir, out):
    cfg = json.load(open(os.path.join(model_dir, "tokenizer_config.json")))
    tmpl = cfg.get("chat_template")
    src = "tokenizer_config.json"
    if not tmpl and os.path.isfile(os.path.join(model_dir, "chat_template.jinja")):
        tmpl, src = open(os.path.join(model_dir, "chat_template.jinja")).read(), "chat_template.jinja"
    with open(os.path.join(out, "chat_template.jinja"), "w") as f:
        f.write(tmpl or "")
    lines = (tmpl or "").splitlines()
    tool_lines = [f"{i + 1:4d}: {l}" for i, l in enumerate(lines)
                  if any(k in l for k in ("tool", "<tools>", "tool_call", "tool_response", "function"))]
    rep = [f"# chat template facts ({model_dir})", f"template source: {src}, {len(lines)} lines", "",
           "## lines mentioning tools", "```", *tool_lines, "```", ""]
    rendered, how = None, None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_dir)
        rendered = tok.apply_chat_template(MESSAGES, tools=TOOLS, tokenize=False, add_generation_prompt=False)
        gen = tok.apply_chat_template(MESSAGES[:2], tools=TOOLS, tokenize=False, add_generation_prompt=True)
        how = f"transformers AutoTokenizer (vocab {len(tok)})"
        ids = tok(rendered)["input_ids"]
        rep += [f"tokenizer loaded via transformers; len(tok)={len(tok)}; rendered example = {len(ids)} tokens"]
        for s in ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<|im_start|>", "<|im_end|>"):
            rep.append(f"  token id of {s!r}: {tok.convert_tokens_to_ids(s)}")
    except Exception as e:  # noqa: BLE001
        rep.append(f"transformers unavailable/failed ({type(e).__name__}: {e}); rendering with jinja2")
        rendered = render_with_jinja(tmpl, MESSAGES, TOOLS, False)
        gen = render_with_jinja(tmpl, MESSAGES[:2], TOOLS, True)
        how = "jinja2 (HF-compatible env)"
        try:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
            rep.append(f"tokenizer.json loaded via `tokenizers`: vocab {tk.get_vocab_size()}; "
                       f"rendered example = {len(tk.encode(rendered).ids)} tokens")
            for s in ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<|im_start|>", "<|im_end|>"):
                rep.append(f"  token id of {s!r}: {tk.token_to_id(s)}")
        except Exception as e2:  # noqa: BLE001
            rep.append(f"tokenizers load failed: {type(e2).__name__}: {e2}")
    rep += ["", f"## rendered multi-turn tool-call example ({how})", "```", rendered, "```", "",
            "## prompt for generation (system+user+tools, add_generation_prompt=True)", "```", gen, "```"]
    gc = os.path.join(model_dir, "generation_config.json")
    if os.path.isfile(gc):
        rep += ["", "## generation_config.json", "```json", open(gc).read(), "```"]
    with open(os.path.join(out, "CHAT_TEMPLATE_FACTS.md"), "w") as f:
        f.write("\n".join(rep))
    print("\n".join(rep[:60]))


def data_facts(root, out):
    import prep_retool
    rep = ["# data facts (fields + first sample, long strings truncated to 400 chars)", ""]

    def trunc(x):
        if isinstance(x, str):
            return x if len(x) <= 400 else x[:400] + f"...<+{len(x) - 400} chars>"
        if isinstance(x, list):
            return [trunc(v) for v in x[:4]] + ([f"...<+{len(x) - 4} items>"] if len(x) > 4 else [])
        if isinstance(x, dict):
            return {k: trunc(v) for k, v in x.items()}
        return x

    targets = sorted(glob.glob(os.path.join(root, "raw", "*"))) + \
        sorted(glob.glob(os.path.join(root, "retool", "*", "*.jsonl"))) + \
        sorted(glob.glob(os.path.join(root, "retool", "*", "*.parquet"))) + \
        sorted(glob.glob(os.path.join(root, "spider_clean", "*.jsonl")))
    for t in targets:
        try:
            n, first, f0 = 0, None, None
            for f, r in prep_retool.iter_rows(t):
                if first is None:
                    first, f0 = r, f
                n += 1
            rep += [f"## {t}", f"rows: {n}; first file: {f0}", f"fields: {list(first.keys()) if first else None}",
                    "```json", json.dumps(trunc(first), ensure_ascii=False, indent=1, default=str), "```", ""]
        except Exception as e:  # noqa: BLE001
            rep += [f"## {t}", f"read failed: {type(e).__name__}: {e}", ""]
    with open(os.path.join(out, "DATA_FACTS.md"), "w") as f:
        f.write("\n".join(rep))
    print(f"wrote {len(targets)} entries to DATA_FACTS.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data-root", default="/root/autodl-tmp/arl/data")
    ap.add_argument("--out", default="/root/autodl-tmp/arl/state/data/onmachine")
    ap.add_argument("--what", default="model,data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if "model" in a.what:
        model_facts(a.model_dir, a.out)
    if "data" in a.what:
        data_facts(a.data_root, a.out)
