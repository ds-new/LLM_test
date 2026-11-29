"""Prompt, tool specs and Qwen3 native tool-call format.

On the machine the prompt is rendered with the real tokenizer's chat template
(``tokenizer.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=True)``).
``render_qwen3`` below is a re-implementation of the public Qwen3 / Qwen3-2507 template for the
parts we use (system + tools, user, assistant with tool_calls, tool); it is used in the cloud tests,
in eval_sql.py when no tokenizer is available, and by ``check_template.py`` to diff against the real
template on the machine (MUST be checked there, see DESIGN.md).

Qwen3 tool-call convention (from the template's own system text):
    <tool_call>
    {"name": <function-name>, "arguments": <args-json-object>}
    </tool_call>
Tool results come back as a *user* turn:
    <|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n
(consecutive tool messages share one user turn, each wrapped in its own <tool_response>).
"""

from __future__ import annotations

import json
import re

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

SYSTEM_PROMPT = (
    "You are an expert SQLite analyst. Answer the user's question by writing one SQLite query "
    "against the database described below.\n"
    "You can run read-only queries with the `execute_sql` tool to inspect data and check intermediate "
    "results. When you are confident, call `submit_sql` exactly once with your final query; "
    "submitting ends the conversation.\n"
    "Rules: call at most one tool per turn; only SQLite syntax; the final query must return exactly "
    "the columns the question asks for."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_sql",
            "description": "Execute a read-only SQLite query on the database and return (part of) its result.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "A single SQLite SELECT query."}},
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_sql",
            "description": "Submit the final SQLite query that answers the question. Ends the episode.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "The final SQLite query."}},
                "required": ["sql"],
            },
        },
    },
]

TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


def build_user_message(question: str, schema: str | None) -> str:
    if schema:
        return f"Database schema:\n{schema}\n\nQuestion: {question}"
    return f"Question: {question}"


def build_messages(question: str, schema: str | None, system_prompt: str = SYSTEM_PROMPT) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_user_message(question, schema)},
    ]


# --------------------------------------------------------------------------- rendering
def _tojson(x) -> str:
    # HF chat-template `tojson` = json.dumps(ensure_ascii=False) with default separators.
    return json.dumps(x, ensure_ascii=False)


def render_qwen3(messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = False) -> str:
    out = []
    msgs = list(messages)
    if tools:
        out.append(IM_START + "system\n")
        if msgs and msgs[0]["role"] == "system":
            out.append(msgs[0]["content"] + "\n\n")
        out.append(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        )
        for t in tools:
            out.append("\n" + _tojson(t))
        out.append(
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
            'within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, '
            '"arguments": <args-json-object>}\n</tool_call>' + IM_END + "\n"
        )
    elif msgs and msgs[0]["role"] == "system":
        out.append(IM_START + "system\n" + msgs[0]["content"] + IM_END + "\n")
    if msgs and msgs[0]["role"] == "system":
        msgs = msgs[1:]
    for i, m in enumerate(msgs):
        role = m["role"]
        content = m.get("content") or ""
        if role == "user":
            out.append(IM_START + "user\n" + content + IM_END + "\n")
        elif role == "assistant":
            s = IM_START + "assistant\n" + content
            for ci, tc in enumerate(m.get("tool_calls") or []):
                if (ci == 0 and content) or ci > 0:
                    s += "\n"
                fn = tc.get("function", tc)
                args = fn["arguments"]
                args_s = args if isinstance(args, str) else _tojson(args)
                s += '<tool_call>\n{"name": "' + fn["name"] + '", "arguments": ' + args_s + "}\n</tool_call>"
            out.append(s + IM_END + "\n")
        elif role == "tool":
            if i == 0 or msgs[i - 1]["role"] != "tool":
                out.append(IM_START + "user")
            out.append("\n<tool_response>\n" + content + "\n</tool_response>")
            if i == len(msgs) - 1 or msgs[i + 1]["role"] != "tool":
                out.append(IM_END + "\n")
        else:
            raise ValueError(f"unsupported role {role}")
    if add_generation_prompt:
        out.append(IM_START + "assistant\n")
    return "".join(out)


def tool_response_suffix(contents: list[str]) -> str:
    """Text appended after the model's own ``<|im_end|>``: closes the assistant turn, adds the tool
    turn(s) and opens the next assistant turn. Equal to render(conv + tools, gen_prompt) minus
    render(conv) minus the leading "\\n" that the template puts after <|im_end|>."""
    s = "\n" + IM_START + "user"
    for c in contents:
        s += "\n<tool_response>\n" + c + "\n</tool_response>"
    return s + IM_END + "\n" + IM_START + "assistant\n"


# --------------------------------------------------------------------------- parsing
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _loads_lenient(s: str):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # models sometimes put raw newlines inside the SQL string
    try:
        return json.loads(s.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t"))
    except json.JSONDecodeError:
        return None


def parse_tool_calls(text: str) -> list[dict]:
    """Return a list of {"name", "arguments", "error"} in order of appearance.

    ``error`` is None for a well-formed call; otherwise a message that is shown to the model.
    An unterminated ``<tool_call>`` (no closing tag) is reported as a malformed call.
    """
    calls = []
    for m in _TOOL_CALL_RE.finditer(text):
        body = m.group(1)
        obj = _loads_lenient(body)
        if not isinstance(obj, dict):
            calls.append({"name": None, "arguments": None, "error": "Error: tool call is not valid JSON"})
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            args = _loads_lenient(args)
        if name not in TOOL_NAMES:
            calls.append({"name": name, "arguments": args, "error": f"Error: unknown tool {name!r}"})
            continue
        if not isinstance(args, dict) or not isinstance(args.get("sql"), str) or not args["sql"].strip():
            calls.append({"name": name, "arguments": args, "error": "Error: missing string argument 'sql'"})
            continue
        calls.append({"name": name, "arguments": args, "error": None})
    tail = _TOOL_CALL_RE.sub("", text)
    if "<tool_call>" in tail:
        calls.append({"name": None, "arguments": None, "error": "Error: unterminated <tool_call>"})
    return calls


_SQL_BLOCK_RE = re.compile(r"```sql\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql_block(text: str) -> str | None:
    """Last ```sql block (only used when the optional text-submission fallback is enabled)."""
    blocks = _SQL_BLOCK_RE.findall(text)
    return blocks[-1].strip() if blocks else None


def strip_im_end(text: str) -> str:
    for tok in (IM_END, "<|endoftext|>"):
        if text.endswith(tok):
            text = text[: -len(tok)]
    return text
