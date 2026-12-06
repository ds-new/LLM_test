"""ScienceWorld episode adapter (arl side, stdlib): tool parsing, step limit, rewards, append-time context budget.
Tools: act(command) (one game command; one step), look(), inventory() (free observations: no simulator time, but
each counts one step of the limit). One tool call per turn; a turn with no / a malformed call is a step with a notice.
Reward of step t = (score_t - score_{t-1}) / 100; the last step is adjusted so that the per-step rewards add up to
the episode return clip(final_score / 100, 0, 1). phase = number of positive score increments so far (cap 4).
Context (append-only, so one trajectory stays one token sequence): an observation longer than OBS_CAP chars is cut;
once the context estimate exceeds SOFT_TOKENS every new observation is cut to OBS_CAP_LATE chars ("compressed").
"""
import json, re  # noqa: E401

TEMPLATES = ("activate OBJ", "close OBJ", "connect OBJ to OBJ", "deactivate OBJ", "disconnect OBJ", "dunk OBJ in OBJ",
             "eat OBJ", "flush OBJ", "focus on OBJ", "go OBJ", "inventory", "look around", "look at OBJ",
             "look in OBJ", "mix OBJ", "move OBJ to OBJ", "open OBJ", "pick up OBJ", "pour OBJ in OBJ", "put down OBJ",
             "read OBJ", "reset task", "task", "use OBJ on OBJ", "wait", "wait1")
SYS = ("You are an agent in a text-based science simulator. Complete the task by calling tools, one tool call per turn.\n"
       "Use act with one command built from these templates (OBJ = an object or place you can see):\n{t}\n"
       "Rules: you have at most {limit} steps (every tool call counts). 'focus on OBJ' tells the simulator which object "
       "the task is about; focusing on the wrong object can end the task with failure. Keep your reasoning short.")
INVALID_PREFIX = ("No known action matches", "You can't", "Unknown action", "That doesn't")
OBS_CAP, OBS_CAP_LATE, SOFT_TOKENS, CTX = 1500, 300, 9000, 12288
SHOW_SCORE = False  # lead decision 12-05: the model does not see the score (comparable with published agents)
_TC = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def tool_specs():
    def fn(name, desc, props, req):
        return {"type": "function", "function": {"name": name, "description": desc,
                                                 "parameters": {"type": "object", "properties": props, "required": req}}}
    return [fn("act", "Execute one simulator command (one step).",
               {"command": {"type": "string", "description": "e.g. open door to kitchen"}}, ["command"]),
            fn("look", "Describe the current room (same as 'look around'; no simulator time).", {}, []),
            fn("inventory", "List what you carry (no simulator time).", {}, [])]


def step_limit(gold_len: int) -> int:
    return min(int(1.5 * gold_len + 10), 90)


def system_prompt(limit: int) -> str:
    return SYS.format(t="; ".join(TEMPLATES), limit=limit)


def parse_call(text: str):
    """-> (name, args, error)"""
    ms = _TC.findall(text)
    if not ms:
        return None, None, "Error: no tool call. Reply with exactly one tool call."
    try:
        obj = json.loads(ms[0])
    except ValueError:
        obj = None
    if not isinstance(obj, dict) or obj.get("name") not in ("act", "look", "inventory"):
        return None, None, "Error: invalid tool call. Use act, look or inventory."
    args = obj.get("arguments") or {}
    if obj["name"] == "act" and not (isinstance(args, dict) and isinstance(args.get("command"), str)
                                     and args["command"].strip()):
        return None, None, "Error: act needs a non-empty 'command' string."
    return obj["name"], args, None


class SWEpisode:
    def __init__(self, spec: dict, client, n_tok=lambda s: len(s) // 4):
        self.spec, self.cli, self.n_tok = spec, client, n_tok
        self.limit = int(spec.get("step_limit") or step_limit(int(spec["gold_len"])))
        self.turns, self.score, self.phase, self.done, self.end = [], 0, 0, False, None
        self.n_compressed = self.n_cut = 0

    def start(self):
        o = self.cli.open(self.spec["task"], self.spec["var"])
        self.sid, self.task_desc, self.score = o["sid"], o["task_desc"], int(o.get("score") or 0)
        self.user = f"Task: {self.task_desc}\n\nObservation: {self._cap(o['obs'], first=True)}"
        self.ctx = self.n_tok(system_prompt(self.limit)) + self.n_tok(self.user) + 600  # + tool specs
        return self.messages()

    def messages(self):
        return [{"role": "system", "content": system_prompt(self.limit)}, {"role": "user", "content": self.user}]

    def _cap(self, obs, first=False):
        obs = obs.strip()
        cap = OBS_CAP if (first or self.ctx_before() < SOFT_TOKENS) else OBS_CAP_LATE
        if len(obs) > cap:
            if cap == OBS_CAP_LATE:
                self.n_compressed += 1
            else:
                self.n_cut += 1
            return obs[:cap] + f" [... {len(obs) - cap} chars omitted]"
        return obs

    def ctx_before(self):
        return getattr(self, "ctx", 0)

    def step(self, text: str, finish: str = "stop"):
        """-> (record, tool_contents or None when the episode ended)"""
        assert not self.done
        t = len(self.turns) + 1
        rec = {"t": t, "score_before": self.score, "phase": self.phase, "tool": None, "cmd": None, "invalid": False}
        name, args, err = (None, None, "Error: your message was cut off. Reply with one short tool call.") \
            if finish == "length" else parse_call(text)
        if err:
            obs, rec["invalid"], rec["error"] = err, True, "format"
        elif name == "act":
            rec.update(tool="act", cmd=args["command"].strip())
            r = self.cli.step(self.sid, rec["cmd"])
            obs, rec["ms"] = r["obs"], r.get("ms")
            rec["invalid"] = obs.strip().startswith(INVALID_PREFIX)
            self.score = int(r["score"])
            if r["done"]:
                self.done, self.end = True, "env_done"
        else:
            rec["tool"] = name
            obs = getattr(self.cli, name)(self.sid)
        d = self.score - rec["score_before"]
        if d > 0:
            self.phase = min(4, self.phase + 1)
        rec.update(score_after=self.score, reward=d / 100.0)
        if not self.done and t >= self.limit:
            self.done, self.end = True, "step_limit"
        if self.done:
            final = min(1.0, max(0.0, self.score / 100.0))
            rec["reward"] += final - sum(x["reward"] for x in self.turns) - rec["reward"]
            self.turns.append(rec)
            self.cli.close(self.sid)
            return rec, None
        content = self._cap(obs) + (f"\n[score {self.score} | step {t}/{self.limit}]" if SHOW_SCORE else f"\n[step {t}/{self.limit}]")
        rec["obs_chars"] = len(content)
        self.ctx += self.n_tok(text) + self.n_tok(content) + 12
        self.turns.append(rec)
        return rec, [content]

    def stop(self, reason):
        """End early (context full / aborted generation): the environment session is released."""
        if not self.done:
            self.done, self.end = True, reason
            final = min(1.0, max(0.0, self.score / 100.0))
            if self.turns:
                self.turns[-1]["reward"] += final - sum(x["reward"] for x in self.turns)
            try:
                self.cli.close(self.sid)
            except Exception:
                pass

    def summary(self):
        return {"score": self.score, "return": min(1.0, max(0.0, self.score / 100.0)), "success": self.score >= 100,
                "steps": len(self.turns), "limit": self.limit, "end": self.end, "n_compressed": self.n_compressed,
                "n_cut": self.n_cut, "n_invalid": sum(r["invalid"] for r in self.turns),
                "n_act": sum(r["tool"] == "act" for r in self.turns)}


IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def tool_response_suffix(contents):
    """Text after the model's own <|im_end|> (same as finrl fin_prompting.tool_response_suffix)."""
    s = "\n" + IM_START + "user"
    for c in contents:
        s += "\n<tool_response>\n" + c + "\n</tool_response>"
    return s + IM_END + "\n" + IM_START + "assistant\n"


def assistant_text(thought, name, args):
    """An assistant turn exactly as the Qwen3 chat template renders a tool call (+ <|im_end|>)."""
    body = '<tool_call>\n{"name": "' + name + '", "arguments": ' + json.dumps(args, ensure_ascii=False) + "}\n</tool_call>"
    return (thought + "\n" + body if thought else body) + IM_END


def call_text(name, args, thought=""):
    body = "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"
    return (thought + "\n" + body if thought else body) + "<|im_end|>"
