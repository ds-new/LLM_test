#!/usr/bin/env python3
"""CPU-only stand-in for an SGLang server (native /generate + /health_generate + /get_model_info), used to
exercise final_eval.sh / final_eval_run.py end to end WITHOUT a GPU.

Policy ("gold"): turn 1 -> execute_sql(gold SQL), turn 2 -> submit_sql(gold SQL); the gold SQL is found by
matching the 'Question: ...' text (and the schema, for duplicate questions) in the decoded prompt against
the given data files. With --policy text every 5th item answers in plain text instead of submitting.
Tokens are produced with the REAL tokenizer, and output_token_logprobs end with <|im_end|> (151645) like
SGLang with no_stop_trim=True. Accepts and ignores any SGLang launch arguments.

  python fake_sglang_server.py --model-path <hf dir> --port 30199 --data dev.jsonl,val_nonempty.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

Q_RE = re.compile(r"Question: (.*?)<\|im_end\|>", re.DOTALL)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30199)
    p.add_argument("--data", default="")
    p.add_argument("--policy", default="gold")
    a, _unknown = p.parse_known_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model_path)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    golds: dict[str, list] = {}
    order: dict[str, int] = {}
    for f in [x for x in a.data.split(",") if x]:
        for i, l in enumerate(open(f)):
            if l.strip():
                r = json.loads(l)
                md = r["metadata"]
                golds.setdefault(md["question"].strip(), []).append((md.get("schema_ddl") or "", md["gold_sql"]))
                order.setdefault(md["question"].strip(), i)

    def answer(text):
        m = Q_RE.findall(text)
        q = m[0].strip() if m else ""
        cands = golds.get(q) or [("", "SELECT 1")]
        gold = cands[0][1]
        for schema, g in cands:
            if schema and schema in text:
                gold = g
                break
        turn = text.count("<|im_start|>assistant") - 1
        if a.policy == "text" and order.get(q, 0) % 5 == 0:
            return "I think the answer is 42."
        name = "execute_sql" if turn == 0 else "submit_sql"
        return '<tool_call>\n{"name": "' + name + '", "arguments": ' + json.dumps({"sql": gold}) + "}\n</tool_call>"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/health"):
                return self._send({"ok": True})
            if self.path.startswith("/get_model_info"):
                return self._send({"model_path": a.model_path, "fake": True})
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            text = tok.decode(req["input_ids"])
            ids = tok.encode(answer(text), add_special_tokens=False) + [im_end]
            mx = req["sampling_params"]["max_new_tokens"]
            fin = {"type": "stop", "matched": im_end}
            if len(ids) > mx:
                ids, fin = ids[:mx], {"type": "length"}
            self._send({"text": tok.decode(ids), "meta_info": {
                "output_token_logprobs": [[-0.01, t, None] for t in ids], "finish_reason": fin}})

    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"fake sglang on {a.host}:{a.port} ({len(golds)} questions)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
