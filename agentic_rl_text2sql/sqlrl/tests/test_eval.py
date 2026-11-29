import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fakes import question_of, tool_call

import eval_sql
from prompting import IM_END

DATA = [
    ("How many singers are from France?", "SELECT count(*) FROM singer WHERE country = 'France'"),
    ("List the names and ages of singers from France.", "SELECT name, age FROM singer WHERE country = 'France'"),
    ("Which concerts were held in 2014? Give their names.", "SELECT concert_name FROM concert WHERE year = 2014"),
    ("What is the oldest singer's name?", "SELECT name FROM singer ORDER BY age DESC LIMIT 1"),
]
# scripted behaviour per question: correct after exploring / correct directly / wrong / text answer
SCRIPTS = {
    DATA[0][0]: [tool_call("execute_sql", "SELECT * FROM singers"), tool_call("execute_sql", DATA[0][1]), tool_call("submit_sql", DATA[0][1])],
    DATA[1][0]: [tool_call("submit_sql", "SELECT age, name FROM singer WHERE country = 'France'")],
    DATA[2][0]: [tool_call("submit_sql", "SELECT concert_name FROM concert")],
    DATA[3][0]: ["The oldest singer is Joe." + IM_END],
}


def _turn_index_completions(prompt):
    return prompt.count("<|im_start|>assistant") - 1


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["temperature"] == 0.0
        if self.path == "/v1/completions":
            q = question_of(body["prompt"])
            t = _turn_index_completions(body["prompt"])
            text = SCRIPTS[q][t]
            text = text[: -len(IM_END)] if text.endswith(IM_END) else text  # server strips the stop string
            out = {"choices": [{"text": text, "finish_reason": "stop"}]}
        elif self.path == "/v1/chat/completions":
            msgs = body["messages"]
            q = re.search(r"Question: (.*)$", msgs[1]["content"], re.DOTALL).group(1).strip()
            t = sum(1 for m in msgs if m["role"] == "assistant")
            assert body["tools"][0]["function"]["name"] == "execute_sql"
            text = SCRIPTS[q][t][: -len(IM_END)]
            m = re.search(r"<tool_call>\n(.*)\n</tool_call>", text, re.DOTALL)
            if m:
                call = json.loads(m.group(1))
                msg = {"role": "assistant", "content": text[: m.start()].strip() or None,
                       "tool_calls": [{"id": f"call_{t}", "type": "function",
                                       "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}]}
            else:
                msg = {"role": "assistant", "content": text}
            out = {"choices": [{"message": msg, "finish_reason": "tool_calls" if m else "stop"}]}
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture()
def data_file(tmp_path):
    p = tmp_path / "dev.jsonl"
    with open(p, "w") as f:
        for i, (q, g) in enumerate(DATA):
            f.write(json.dumps({"id": i, "prompt": q, "label": g, "metadata": {"db_id": "concert"}}) + "\n")
    return str(p)


@pytest.mark.parametrize("api", ["completions", "chat"])
def test_eval_end_to_end(server, data_file, toy_root, tmp_path, api):
    out = tmp_path / f"res_{api}.jsonl"
    summ = eval_sql.main([
        "--base-url", server, "--data", data_file, "--db-root", toy_root, "--out", str(out),
        "--summary", str(tmp_path / "s.json"), "--api", api, "--concurrency", "4", "--save-text",
    ])
    rows = [json.loads(l) for l in open(out)]
    assert [r["id"] for r in rows] == [0, 1, 2, 3]
    assert [r["correct"] for r in rows] == [1, 1, 0, 0]
    assert [r["n_turns"] for r in rows] == [3, 1, 1, 1]
    assert rows[0]["n_tool_errors"] == 1 and rows[0]["turns"][0]["error_type"] == "syntax_or_runtime"
    assert summ["exec_accuracy"] == 0.5
    assert summ["avg_turns"] == pytest.approx(1.5)
    assert summ["tool_error_rate"] == pytest.approx(1 / 5)  # 5 tool calls (3+1+1), one errored
    assert summ["unsubmitted_rate"] == 0.25
    assert json.load(open(tmp_path / "s.json"))["n"] == 4
