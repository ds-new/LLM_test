# Qwen3-4B-Instruct-2507 chat template facts (copied from machine, 2026-11-26)

Source: `/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507/tokenizer_config.json` (`chat_template`, 61 lines), ModelScope `Qwen/Qwen3-4B-Instruct-2507`.
Full template: machine `/root/autodl-tmp/arl/state/data/onmachine/chat_template.jinja`.
Rendering below was done on the machine with jinja2 in an HF-compatible sandbox (trim_blocks, lstrip_blocks, `tojson`). A cross-check with `transformers.apply_chat_template` is in the section at the end (if present).

## Lines in the template that mention tools
```
   1: {%- if tools %}
   6:     {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
   7:     {%- for tool in tools %}
   9:         {{- tool | tojson }}
  11:     {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
  27:         {%- if message.tool_calls %}
  28:             {%- for tool_call in message.tool_calls %}
  32:                 {%- if tool_call.function %}
  33:                     {%- set tool_call = tool_call.function %}
  35:                 {{- '<tool_call>\n{"name": "' }}
  36:                 {{- tool_call.name }}
  38:                 {%- if tool_call.arguments is string %}
  39:                     {{- tool_call.arguments }}
  41:                     {{- tool_call.arguments | tojson }}
  43:                 {{- '}\n</tool_call>' }}
  47:     {%- elif message.role == "tool" %}
  48:         {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
  51:         {{- '\n<tool_response>\n' }}
  53:         {{- '\n</tool_response>' }}
  54:         {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
```

## Key points for the framework agent
- Tools go into the **system** turn: `# Tools ... <tools>\n{tool json per line}\n</tools> ...` followed by the instruction to emit `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`. If messages carry a system message, its content comes first, then `\n\n# Tools...`.
- Assistant tool call = `<tool_call>\n{"name": "<fn>", "arguments": <json>}\n</tool_call>` (arguments dict rendered with `tojson`; a string is inserted verbatim). Multiple calls are allowed in one turn.
- Tool results are **not** a separate role in the token stream: consecutive `tool` messages are merged into one `<|im_start|>user` turn, each wrapped as `<tool_response>\n...\n</tool_response>`.
- No `<think>` block (Instruct-2507 is non-thinking).
- generation_config: temperature 0.7, top_p 0.8, top_k 20; eos ids [151645 `<|im_end|>`, 151643].

## Rendered multi-turn example (system + tools + user + tool call + tool result + answer)
```
<|im_start|>system
You are a Text-to-SQL agent.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "execute_sql", "description": "Run one read-only SQLite query and return the rows.", "parameters": {"type": "object", "properties": {"sql": {"type": "string", "description": "SQL query"}}, "required": ["sql"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
How many singers are there?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "execute_sql", "arguments": {"sql": "SELECT count(*) FROM singer"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[[6]]
</tool_response><|im_end|>
<|im_start|>assistant
There are 6 singers.<|im_end|>
```

## Generation prompt (add_generation_prompt=True) ends with
```
<|im_start|>user
How many singers are there?<|im_end|>
<|im_start|>assistant

```

## generation_config.json
```json
{"bos_token_id": 151643, "do_sample": true, "eos_token_id": [151645, 151643], "pad_token_id": 151643,
 "temperature": 0.7, "top_k": 20, "top_p": 0.8, "transformers_version": "4.51.0"}
```
