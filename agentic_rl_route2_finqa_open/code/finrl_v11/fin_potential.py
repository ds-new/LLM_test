"""Potential Phi = fraction of required information already obtained (DESIGN_R2.md section 5).

Per question q, N_q = cells + sentences + intermediate results (fin_data.required_info). An item becomes
"obtained" only through what a tool actually returned in this episode:
  cell (r, j) of the gold page    lookup_table returned that cell of the gold page; or a cell on another page with
                                  the same normalised row label and the same value; or read_page returned one of
                                  the gold-page sentences listed in alt_sents (table fragments inside the text)
  sentence i of the gold page     read_page returned sentence i of the gold page, or a sentence (any page) whose
                                  normalised text equals it. Search snippets never count.
  intermediate m                  some calculate node value equals m (rel 1e-4; also x100 / /100) AND every
                                  dependency of m was already obtained at that moment
Got sets only grow; each item counts once. Phi(s) = mean over questions with N_q != {} of |Got_q| / |N_q|
(questions with empty N_q are left out; all empty -> Phi = 0). Phi is in [0, 1]; the reward-side coefficient
(alpha) is applied by the credit code. Terminal Phi := 0 is applied by the credit code as well.
"""

from __future__ import annotations

from fin_num import close


class QTracker:
    def __init__(self, q: dict):
        self.page_id = q["page_id"]
        req = q.get("req") or {}
        self.cells = req.get("cells", [])
        self.sents = req.get("sents", [])
        self.inters = req.get("inters", [])
        self.ids = [c["id"] for c in self.cells] + [s["id"] for s in self.sents] + [m["id"] for m in self.inters]
        self.got: set = set()
        self.alt = {}
        for c in self.cells:
            for i in c.get("alt_sents", []):
                self.alt.setdefault(i, []).append(c["id"])

    @property
    def n(self) -> int:
        return len(self.ids)

    def frac(self) -> float:
        return len(self.got) / len(self.ids) if self.ids else 0.0

    def observe(self, ob) -> list:
        new = []
        kind = ob[0]
        if kind == "cell":
            _, pid, r, j, lab, val, nums = ob
            for c in self.cells:
                if c["id"] in self.got:
                    continue
                if pid == self.page_id and c["row"] == r and c["col"] == j:
                    new.append(c["id"])
                elif pid != self.page_id and lab and lab == c["label"] and val is not None and c["val"] is not None \
                        and close(val, c["val"], 1e-6, 1e-9):
                    new.append(c["id"])
        elif kind == "sent":
            _, pid, i, norm, _nums = ob
            for s in self.sents:
                if s["id"] in self.got:
                    continue
                if (pid == self.page_id and s["i"] == i) or (norm and norm == s["norm"]):
                    new.append(s["id"])
            if pid == self.page_id:
                for cid in self.alt.get(i, []):
                    if cid not in self.got and cid not in new:
                        new.append(cid)
        elif kind == "calc":
            vals = ob[1]
            changed = True
            while changed:  # an intermediate may depend on another one computed in the same expression
                changed = False
                for m in self.inters:
                    if m["id"] in self.got or m["id"] in new:
                        continue
                    if not all(d in self.got or d in new for d in m["deps"]):
                        continue
                    t = m["val"]
                    if any(close(v, t, 1e-4, 1e-9) or close(v, 100 * t, 1e-4, 1e-9) or close(v, t / 100, 1e-4, 1e-9)
                           for v in vals):
                        new.append(m["id"])
                        changed = True
        self.got.update(new)
        return new


class Tracker:
    def __init__(self, questions: list):
        self.qs = [QTracker(q) for q in questions]

    def phi(self) -> float:
        act = [q for q in self.qs if q.n]
        return sum(q.frac() for q in act) / len(act) if act else 0.0

    def per_question(self) -> list:
        return [q.frac() if q.n else None for q in self.qs]

    def observe_all(self, obs: list) -> dict:
        """-> {question_index: [new item ids]} for this tool call (order: observations as returned)."""
        out = {}
        for ob in obs:
            for k, q in enumerate(self.qs):
                new = q.observe(ob)
                if new:
                    out.setdefault(k, []).extend(new)
        return out
