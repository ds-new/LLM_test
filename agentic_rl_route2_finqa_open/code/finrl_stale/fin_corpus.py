"""Page corpus and per-company BM25 index for search_filings (DESIGN_R2.md sections 2-3).

Search units (per page):
  * text passages: 3 consecutive non-trivial sentences; the index holds their words and numbers,
  * table rows: row label + the column headers; the cell VALUES are not indexed (and never displayed by search).
An index covers one company and one visibility set (section 2.3, fin_data.VISIBLE); IDF is computed inside it.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter, OrderedDict

from fin_data import VISIBLE, is_trivial

PASSAGE = 3
_TOK = re.compile(r"[a-z]+|\d[\d,]*\.?\d*")
STOP = frozenset("""a an the of in on at to for from by and or is are was were be been what which who whom how
much many did does do with as that this these those its it their there than then per if into over under
about between during after before total amount""".split())


def tokens(s: str) -> list:
    out = []
    for t in _TOK.findall((s or "").lower()):
        t = t.replace(",", "").rstrip(".")
        if t and t not in STOP:
            out.append(t)
    return out


class Corpus:
    def __init__(self, pages: dict):
        self.pages = pages  # page_id -> page record (fin_data.build_pages)
        self.by_company: dict = {}
        for p in pages.values():
            self.by_company.setdefault(p["company"], []).append(p["page_id"])
        for v in self.by_company.values():
            v.sort()
        self._idx: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._units: dict = {}

    @classmethod
    def load(cls, path: str) -> "Corpus":
        pages = {}
        with open(path) as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    pages[p["page_id"]] = p
        return cls(pages)

    # ------------------------------------------------------------------ units
    def units(self, pid: str) -> list:
        u = self._units.get(pid)
        if u is not None:
            return u
        p = self.pages[pid]
        out = []
        idx = [i for i, s in enumerate(p["sents"]) if not is_trivial(s)]
        for k in range(0, len(idx), PASSAGE):
            grp = idx[k:k + PASSAGE]
            out.append({"page_id": pid, "kind": "text", "start": grp[0], "end": grp[-1],
                        "text": " ".join(p["sents"][i] for i in grp)})
        tab = p["table"] or []
        head = " ".join(str(c) for c in (tab[0][1:] if tab else []))
        for r in range(1, len(tab)):
            lab = str(tab[r][0]).strip() if tab[r] else ""
            if lab:
                out.append({"page_id": pid, "kind": "row", "row": r, "label": lab, "text": lab + " " + head})
        self._units[pid] = out
        return out

    def visible_pages(self, company: str, split: str) -> list:
        vis = set(VISIBLE[split])
        return [pid for pid in self.by_company.get(company, []) if self.pages[pid]["split"] in vis]

    def index(self, company: str, split: str):
        key = (company, split)
        with self._lock:
            ix = self._idx.get(key)
            if ix is not None:
                self._idx.move_to_end(key)
                return ix
        units = [u for pid in self.visible_pages(company, split) for u in self.units(pid)]
        tfs = [Counter(tokens(u["text"])) for u in units]
        df = Counter(t for tf in tfs for t in tf)
        lens = [sum(tf.values()) for tf in tfs]
        avg = (sum(lens) / len(lens)) if lens else 1.0
        ix = (units, tfs, df, lens, avg)
        with self._lock:
            self._idx[key] = ix
            while len(self._idx) > 512:
                self._idx.popitem(last=False)
        return ix

    def search(self, company: str, split: str, query: str, year: str | None = None, k: int = 5) -> list:
        units, tfs, df, lens, avg = self.index(company, split)
        N = len(units)
        q = set(tokens(query))
        scored = []
        for n, (u, tf) in enumerate(zip(units, tfs)):
            if year and self.pages[u["page_id"]]["year"] != str(year):
                continue
            s = 0.0
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * lens[n] / avg))
            if s > 0:
                scored.append((-s, u["page_id"], n))
        scored.sort()
        return [units[n] for _, _, n in scored[:k]]


_CACHE: dict = {}
_CLOCK = threading.Lock()


def get_corpus(path: str) -> Corpus:
    with _CLOCK:
        c = _CACHE.get(path)
        if c is None:
            c = Corpus.load(path)
            _CACHE[path] = c
        return c
