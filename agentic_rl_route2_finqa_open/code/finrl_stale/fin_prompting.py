"""Prompts, tool-call rendering and parsing for FinQA-Open (Qwen3 native <tool_call> format).

Rendering / parsing (render_qwen3, tool_response_suffix, parse_tool_calls, strip_im_end) are copied unchanged
from v2 work/sqlrl2/prompting.py (checked byte-for-byte against the real Qwen3-4B-Instruct-2507 chat template on
the machine in v1). Only the system prompt and the user message are new. Costs are not mentioned in the prompt
(identical prompt for every arm).
"""

from __future__ import annotations

import json
import re

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

_SYS = (
    "You are a financial analyst. The user asks about a company's annual reports (10-K filings), which you "
    "cannot see directly: use the tools to search the report pages, read their text, look up table values "
    "and calculate. {task}\n"
    "You may make at most {budget} tool calls in total, including {submit_phrase}; if the budget runs out first, "
    "{unanswered}.\n"
    "Rules: call exactly one tool per turn. Answer with a number in the units used in the report (give at least "
    "3 significant digits; a percentage may be written like 12.5%), or with yes / no."
)
_GUIDE = ("\nA typical approach: search for the relevant page, read the text or look up the table rows that hold "
          "the numbers, calculate, then submit.")


def system_prompt(variant: str = "minimal", budget: int = 14, k: int = 1) -> str:
    if k > 1:
        task = (f"There are {k} questions. Answer each one by calling `submit_answer` with its question number; "
                "each question can be answered once, and the episode ends when all of them are answered.")
        submit_phrase, unanswered = "the submissions", "the questions not yet answered count as unanswered"
    else:
        task = "Answer the question by calling `submit_answer` once; submitting ends the episode."
        submit_phrase, unanswered = "the submission", "the question counts as unanswered"
    s = _SYS.format(task=task, budget=budget, submit_phrase=submit_phrase, unanswered=unanswered)
    if variant == "guided":
        s += _GUIDE
    elif variant != "minimal":
        raise ValueError(f"unknown prompt variant {variant!r}")
    return s


def build_user_message(company: str, questions: list, years: list | None = None) -> str:
    ys = years or [None] * len(questions)
    if len(questions) == 1:
        y = f" ({ys[0]} report)" if ys[0] else ""
        return f"Company: {company}\n\nQuestion{y}: {questions[0]}"
    lines = [f"Company: {company}", "", "Questions:"]
    for i, (q, y) in enumerate(zip(questions, ys), 1):
        lines.append(f"{i}. " + (f"({y} report) " if y else "") + q)
    return "\n".join(lines)


def build_messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------- rendering
def _tojson(x) -> str:
    # HF chat-template tojson = json.dumps(ensure_ascii=False) with default separators.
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
    """Text appended after the model's own <|im_end|>: closes the assistant turn, adds the tool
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
    An unterminated <tool_call> (no closing tag) is reported as a malformed call."""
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


def strip_im_end(text: str) -> str:
    for tok in (IM_END, "<|endoftext|>"):
        if text.endswith(tok):
            text = text[: -len(tok)]
    return text
