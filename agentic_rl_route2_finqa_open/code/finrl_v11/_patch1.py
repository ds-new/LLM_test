"""Apply the post-upload edits (cloud == machine afterwards; verified by md5)."""
import sys
D = sys.argv[1]


def sub(fn, old, new):
    p = f"{D}/{fn}"
    s = open(p).read()
    assert old in s, (fn, old[:60])
    open(p, "w").write(s.replace(old, new))


# ---- fin_episode: per-question phi
sub("fin_episode.py", '''                "correct": None, "pages": [], "new_items": {}, "phi_before": self.tracker.phi(),
                "phi_after": None, "state": self.state_features(turn)}''', '''                "correct": None, "pages": [], "new_items": {}, "phi_before": self.tracker.phi(),
                "phi_after": None, "phiq_before": self._phiq(), "phiq_after": None,
                "state": self.state_features(turn)}

    def _phiq(self) -> list:
        """Per-question Phi_q (questions with an empty N_q stay 0)."""
        return [f if f is not None else 0.0 for f in self.tracker.per_question()]

    def _close(self, rec: dict):
        rec["phi_after"] = self.tracker.phi()
        rec["phiq_after"] = self._phiq()''')
sub("fin_episode.py", '''    def _finish(self, rec: dict, reason: str) -> StepOutput:
        rec["phi_after"] = self.tracker.phi()
        self.done''', '''    def _finish(self, rec: dict, reason: str) -> StepOutput:
        self._close(rec)
        self.done''')
sub("fin_episode.py", '''        rec["phi_after"] = self.tracker.phi()
        rec["result_chars"] = len(content)''', '''        self._close(rec)
        rec["result_chars"] = len(content)''')
sub("fin_episode.py", '''  turn, action, tool, ok, cost, cum_cost, question (submit), correct (submit), phi_before, phi_after,
  new_items {q: [ids]}, state {...features of s_t, before the action}, span (added by fin_generate).''', '''  turn, action, tool, ok, cost, cum_cost, question (submit), correct (submit), phi_before, phi_after (mean over
  questions with N_q != {}), phiq_before / phiq_after (per question, empty N_q -> 0), new_items {q: [ids]},
  state {...features of s_t, before the action}, span (added by fin_generate).''')
# ---- fin_config: algo interface
sub("fin_config.py", '''    step_baseline: str = "fit"
    proc_coef: float = 1.0
    proc_scale: float = 0.25  # alpha: process reward = alpha * (Phi' - Phi)''', '''    step_baseline: str = "fit"
    proc_form: str = "P1"  # P0 | P1 | P2 (work/algo stepcredit; P1 = refund on the question's own submission)
    proc_coef: float = 1.0
    proc_scale: float = 0.02  # c = proc_coef * proc_scale (algo default 0.02; 0 = no process reward)''')
sub("fin_config.py", '''    v_target: str = "unshaped"''', '''    v_target: str = "auto"''')
sub("fin_config.py", '''        assert self.adv_norm in ("mean", "std")''', '''        assert self.adv_norm in ("mean", "std")
        assert self.proc_form in ("P0", "P1", "P2"), self.proc_form''')
p = f"{D}/fin_config.py"
s = open(p).read()
s = s[:s.index("    def step_params(self):")] + '''    def step_params(self):
        import stepcredit as SC

        import fin_credit

        return fin_credit.step_params(SC, self)
'''
open(p, "w").write(s)
# ---- fin_data: keep only the final step's dependency closure
sub("fin_data.py", '''        step_inter.append(iid)
    return {"cells": sorted(cells.values(), key=lambda c: c["id"]),''', '''        step_inter.append(iid)
    # keep only what the FINAL step depends on (programs sometimes compute dead branches)
    final = step_deps[-1] if step_deps else None
    if final is not None:
        keep = set(final)
        cells = {k: v for k, v in cells.items() if v["id"] in keep}
        sentsd = {k: v for k, v in sentsd.items() if v["id"] in keep}
        inters = [m for m in inters if m["id"] in keep]
        for m in inters:
            m["deps"] = [d for d in m["deps"] if d in keep]
    return {"cells": sorted(cells.values(), key=lambda c: c["id"]),''')
# ---- fin_tools: read_shown shared with L*
sub("fin_tools.py", '''    has_table = bool(pg["table"])
    placed = not has_table or a["start"] > pg["tpos"]
    used = len(lines[0])
    last = None
    for i in shown:
        if not placed and i >= pg["tpos"]:
            lines.append(f"[TABLE: {len(pg['table'])} rows x {max(len(r) for r in pg['table'])} cols - use "
                         "table_schema / lookup_table]")
            placed = True
        line = f"[{i}] {_clip(sents[i], L.read_sent_chars)}"
        if used + len(line) + 1 > L.read_chars - 60 and last is not None:
            break
        lines.append(line)
        used += len(line) + 1
        obs.append''', '''    has_table = bool(pg["table"])
    placed = not has_table or a["start"] > pg["tpos"]
    last = None
    for i in read_shown(pg, a["start"], a["n"], L):
        if not placed and i >= pg["tpos"]:
            lines.append(f"[TABLE: {len(pg['table'])} rows x {max(len(r) for r in pg['table'])} cols - use "
                         "table_schema / lookup_table]")
            placed = True
        lines.append(f"[{i}] {_clip(sents[i], L.read_sent_chars)}")
        obs.append''')
sub("fin_tools.py", '''def tool_read(acc: PageAccess, a: dict, L: Limits) -> ToolResult:''', '''def read_shown(pg: dict, start: int, n: int, L: Limits) -> list:
    """Sentence indices read_page(start, n) displays: up to n non-trivial sentences from start, stopping early when
    the character budget would be exceeded (at least one sentence is always shown)."""
    sents = pg["sents"]
    used = len(f"Page {pg['page_id']} ({pg['year']} report), {len(sents)} sentences:")
    out = []
    for i in [i for i, s in enumerate(sents) if not is_trivial(s) and i >= start][:n]:
        line = f"[{i}] {_clip(sents[i], L.read_sent_chars)}"
        if used + len(line) + 1 > L.read_chars - 60 and out:
            break
        out.append(i)
        used += len(line) + 1
    return out


def tool_read(acc: PageAccess, a: dict, L: Limits) -> ToolResult:''')
sub("fin_tools.py", '''    if not placed and shown and shown[-1] == nontriv[-1]:''', '''    if not placed and last is not None and last == nontriv[-1]:''')
# ---- fin_demos: read windows from the tool's own rule
sub("fin_demos.py", '''def read_windows(page: dict, idxs: list) -> int:
    """Greedy cover of required sentence indices by windows of READ_N non-trivial sentences."""
    nontriv = [i for i, s in enumerate(page["sents"]) if not is_trivial(s)]
    todo = sorted(set(idxs))
    n = 0
    while todo:
        st = todo[0]
        win = [i for i in nontriv if i >= st][:READ_N]
        n += 1
        todo = [i for i in todo if i not in win]
        if win and todo and todo[0] <= win[-1]:  # a required sentence that is trivial (never shown): stop
            todo = [i for i in todo if i > win[-1]]
    return n''', '''def read_windows(page: dict, idxs: list) -> int:
    """Greedy cover of required sentence indices by read_page windows (READ_N sentences, same character budget as
    the tool: fin_tools.read_shown)."""
    from fin_tools import Limits, read_shown

    L = Limits()
    todo = sorted(set(idxs))
    n = 0
    while todo:
        win = read_shown(page, todo[0], READ_N, L)
        n += 1
        if not win:
            break
        todo = [i for i in todo if i not in win and i > win[0]]
    return n''')
sub("fin_demos.py", "from fin_data import is_trivial, parse_program, row_label_arg", "from fin_data import parse_program, row_label_arg")
sub("fin_demos.py", "from fin_num import parse_cell\n", "")
print("patched")
