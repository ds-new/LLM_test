"""Prompts, tool-call rendering and parsing for v2 (Qwen3 native <tool_call> format).

Rendering / parsing are copied from v1 (work/sqlrl/prompting.py, checked byte-for-byte against the real
Qwen3-4B-Instruct-2507 chat template on the machine, v1 NOTES "带卡检查"); only the system prompts,
the user message and the tool-name check changed.

Two system-prompt variants (DESIGN_V2.md section 7):
  * "minimal" (recommended): task, budget and rules only -- no exploration strategy.
  * "guided": minimal + one sentence describing a typical exploration order (leaks strategy).
Costs are NOT mentioned in either prompt so that the prompt is identical for the cost / no-cost arms.
"""

from __future__ import annotations

import json
import re

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

_SYS_EXPLORE = (
    "You are an expert SQLite analyst. You are connected to a database whose schema you have not seen. "
    "{task}\n"
    "Use the tools to explore the database. You may make at most {budget} tool calls in total, "
    "including {submit_phrase}; if the budget runs out first, {unanswered}.\n"
    "Rules: call exactly one tool per turn; use SQLite syntax; the final query must return exactly the "
    "columns the question asks for."
)
_GUIDE = (
    "\nA typical approach: list the tables, inspect the tables that look relevant, look at sample rows or "
    "search for values mentioned in the question to see how they are stored, optionally test your query "
    "with execute_sql, then submit."
)
_SYS_REFERENCE = (
    "You are an expert SQLite analyst. Answer the user's question by writing one SQLite query "
    "against the database described below.\n"
    "You can run read-only queries with the `execute_sql` tool to inspect data and check intermediate "
    "results. {task_ref}\n"
    "You may make at most {budget} tool calls in total, including {submit_phrase}.\n"
    "Rules: call exactly one tool per turn; use SQLite syntax; the final query must return exactly the "
    "columns the question asks for."
)


def system_prompt(mode: str = "explore", variant: str = "minimal", budget: int = 16, session_k: int = 1) -> str:
    if session_k > 1:
        task = (f"The user asks {session_k} questions about this database. Answer each one by calling "
                "`submit_sql` with its question number and one SQLite query; each question can be answered "
                "once, and the episode ends when all of them are answered.")
        task_ref = task
        submit_phrase = "the submissions"
        unanswered = "the questions not yet answered count as unanswered"
    else:
        task = ("Answer the user's question by calling `submit_sql` exactly once with one SQLite query; "
                "submitting ends the episode.")
        task_ref = "When you are confident, call `submit_sql` exactly once with your final query; submitting ends the conversation."
        submit_phrase = "the submission"
        unanswered = "the question counts as unanswered"
    if mode == "reference":
        return _SYS_REFERENCE.format(task_ref=task_ref, budget=budget, submit_phrase=submit_phrase)
    s = _SYS_EXPLORE.format(task=task, budget=budget, submit_phrase=submit_phrase, unanswered=unanswered)
    if variant == "guided":
        s += _GUIDE
    elif variant != "minimal":
        raise ValueError(f"unknown prompt variant {variant!r}")
    return s


def build_user_message(questions: list[str], db_id: str | None = None, evidence: list[str | None] | None = None,
                       schema: str | None = None) -> str:
    """questions: one (single mode) or K (session mode). evidence: BIRD external knowledge, per question."""
    parts = []
    if schema:
        parts.append(f"Database schema:\n{schema}")
    if db_id:
        parts.append(f"Database: {db_id}")
    ev = evidence or [None] * len(questions)
    if len(questions) == 1:
        q = f"Question: {questions[0]}"
        if ev[0]:
            q += f"\nHint: {ev[0]}"
        parts.append(q)
    else:
        lines = ["Questions:"]
        for i, (q, e) in enumerate(zip(questions, ev), 1):
            lines.append(f"{i}. {q}" + (f" (Hint: {e})" if e else ""))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def build_messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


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
    """Return a list of {"name", "arguments", "error"} in order of appearance (JSON-level errors only;
    tool names and arguments are validated by the episode against the tools offered in this episode).
    An unterminated ``<tool_call>`` (no closing tag) is reported as a malformed call."""
    calls = []
    for m in _TOOL_CALL_RE.finditer(text):
        obj = _loads_lenient(m.group(1))
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            calls.append({"name": None, "arguments": None, "error": "Error: tool call is not valid JSON"})
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            args = _loads_lenient(args) if args.strip() else {}
        calls.append({"name": obj["name"], "arguments": args, "error": None})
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
