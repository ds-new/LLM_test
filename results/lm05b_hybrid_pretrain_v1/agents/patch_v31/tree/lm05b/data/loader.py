"""Deterministic, resumable mixture loader over tokenized shards (see prepare.py), plus validation streams.

Every optimizer step draws `global_seqs` windows of seq_len+1 tokens. The source of each slot comes from a
multinomial draw seeded by (seed, step); inside a source, windows follow a per-epoch permutation and a cursor.
Ranks read disjoint slots of the same global assignment, so the whole run is a pure function of
(seed, step, cursors): resuming restores the cursors and continues bit-identically.
"""
from __future__ import annotations

import json
import os
import queue
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch


class TokenSource:
    def __init__(self, name: str, path: str, seq_len: int, split: str = "train"):
        """`path` is a shard directory (its meta.json) or a meta file inside one, e.g. a frozen meta_abl.json
        that keeps an ablation's data fixed while the directory keeps growing."""
        self.name, self.path, self.T = name, path, seq_len
        meta_file = path if path.endswith(".json") else os.path.join(path, "meta.json")
        base = os.path.dirname(meta_file)
        with open(meta_file) as f:
            self.meta = json.load(f)
        self.dtype = np.dtype(self.meta["dtype"])
        self.shards = []
        for m in self.meta[split]:
            n = int(m["n_tokens"])
            if n < seq_len + 1:
                continue
            self.shards.append((os.path.join(base, m["file"]), n))
        if not self.shards:
            raise ValueError(f"source {name} ({path}) has no {split} shard with >= {seq_len + 1} tokens")
        self.win_per_shard = np.array([(n - 1) // seq_len for _, n in self.shards], dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(self.win_per_shard)])
        self.n_windows = int(self.cum[-1])
        self._mm: dict[int, np.memmap] = {}
        self._perm_epoch: Optional[int] = None
        self._perm: Optional[np.ndarray] = None

    def _memmap(self, i: int) -> np.memmap:
        if i not in self._mm:
            path, n = self.shards[i]
            self._mm[i] = np.memmap(path, dtype=self.dtype, mode="r", shape=(n,))
        return self._mm[i]

    def window(self, w: int) -> np.ndarray:
        s = int(np.searchsorted(self.cum, w, side="right") - 1)
        off = (w - int(self.cum[s])) * self.T
        return np.asarray(self._memmap(s)[off:off + self.T + 1], dtype=np.int64)

    def perm(self, seed: int, src_idx: int, epoch: int) -> np.ndarray:
        if self._perm_epoch != epoch:
            rng = np.random.default_rng([seed, src_idx, epoch])
            self._perm = rng.permutation(self.n_windows).astype(np.int64)
            self._perm_epoch = epoch
        return self._perm


@dataclass
class Batch:
    inputs: list[torch.Tensor]   # grad_accum tensors [micro_bsz, T]
    targets: list[torch.Tensor]
    state_after: dict
    sources: list[torch.Tensor] = field(default_factory=list)  # v3.1: per micro-batch, the source index of every row


class MixtureLoader:
    def __init__(self, sources: list[tuple[str, str, float]], seq_len: int, micro_bsz: int, grad_accum: int,
                 rank: int = 0, world: int = 1, seed: int = 0, prefetch: bool = True):
        self.sources = [TokenSource(n, p, seq_len) for n, p, _ in sources]
        w = np.array([max(0.0, float(x)) for _, _, x in sources], dtype=np.float64)
        if w.sum() <= 0:
            raise ValueError("mixture weights must sum to > 0")
        self.weights = w / w.sum()
        self.T, self.micro, self.accum = seq_len, micro_bsz, grad_accum
        self.rank, self.world, self.seed = rank, world, seed
        self.global_seqs = micro_bsz * grad_accum * world
        self.state = {"step": 0, "sources": {s.name: {"epoch": 0, "cursor": 0} for s in self.sources}}
        self._prefetch = prefetch
        self._q: Optional[queue.Queue] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # ---------------------------------------------------------------- state
    def state_dict(self) -> dict:
        return json.loads(json.dumps(self.state))

    def load_state_dict(self, sd: dict):
        """Restores cursors of sources present in both mixtures (a new anneal mix keeps shared cursors)."""
        self._shutdown()
        st = {"step": int(sd.get("step", 0)), "sources": {}}
        for s in self.sources:
            st["sources"][s.name] = dict(sd.get("sources", {}).get(s.name, {"epoch": 0, "cursor": 0}))
        self.state = st

    # ---------------------------------------------------------------- production
    def _produce(self, state: dict) -> Batch:
        step = state["step"]
        rng = np.random.default_rng([self.seed, 7919, step])
        counts = rng.multinomial(self.global_seqs, self.weights)
        slots = rng.permutation(np.repeat(np.arange(len(self.sources)), counts))
        new_state = {"step": step + 1, "sources": {k: dict(v) for k, v in state["sources"].items()}}
        window_of_slot = np.empty(self.global_seqs, dtype=np.int64)
        for si, src in enumerate(self.sources):
            idx = np.nonzero(slots == si)[0]
            if idx.size == 0:
                continue
            st = new_state["sources"][src.name]
            wins = []
            need = idx.size
            while need > 0:
                perm = src.perm(self.seed, si, st["epoch"])
                take = min(need, src.n_windows - st["cursor"])
                wins.append(perm[st["cursor"]:st["cursor"] + take])
                st["cursor"] += take
                need -= take
                if st["cursor"] >= src.n_windows:
                    st["epoch"] += 1
                    st["cursor"] = 0
            window_of_slot[idx] = np.concatenate(wins)
        local = self.micro * self.accum
        mine = slice(self.rank * local, (self.rank + 1) * local)
        my_slots, my_wins = slots[mine], window_of_slot[mine]
        arr = np.stack([self.sources[s].window(int(w)) for s, w in zip(my_slots, my_wins)])
        t = torch.from_numpy(arr)
        if torch.cuda.is_available():
            t = t.pin_memory()
        xs = [t[i * self.micro:(i + 1) * self.micro, :-1] for i in range(self.accum)]
        ys = [t[i * self.micro:(i + 1) * self.micro, 1:] for i in range(self.accum)]
        ss = torch.from_numpy(np.ascontiguousarray(my_slots, dtype=np.int64))
        return Batch(xs, ys, new_state, [ss[i * self.micro:(i + 1) * self.micro] for i in range(self.accum)])

    def _worker(self, state: dict):
        while not self._stop.is_set():
            b = self._produce(state)
            state = b.state_after
            while not self._stop.is_set():
                try:
                    self._q.put(b, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def _shutdown(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread, self._q = None, None
            self._stop = threading.Event()

    def next(self) -> Batch:
        if not self._prefetch:
            b = self._produce(self.state)
        else:
            if self._thread is None:
                self._q = queue.Queue(maxsize=2)
                self._thread = threading.Thread(target=self._worker, args=(self.state,), daemon=True)
                self._thread.start()
            b = self._q.get()
        self.state = b.state_after
        return b

    def close(self):
        self._shutdown()


def val_windows(path: str, seq_len: int, max_tokens: int, rank: int, world: int, micro_bsz: int):
    """Yields [B, T+1] int64 windows from a validation shard, strided by T so each target appears once."""
    src = TokenSource("val", path, seq_len, split="val")
    n = min(src.n_windows, max(1, max_tokens // seq_len))
    mine = list(range(rank, n, world))
    for i in range(0, len(mine), micro_bsz):
        yield torch.from_numpy(np.stack([src.window(w) for w in mine[i:i + micro_bsz]]))


# ============================================================================ token byte lengths for BPB
def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def token_byte_lengths(tokenizer_dir: str, vocab_size: int) -> torch.Tensor:
    """UTF-8 byte length of every token id (0 for special tokens), for tokenizer-invariant bits-per-byte."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    inv = {v: k for k, v in _bytes_to_unicode().items()}
    special = set(tok.all_special_ids)
    out = torch.zeros(vocab_size, dtype=torch.int32)
    pieces = tok.convert_ids_to_tokens(list(range(min(vocab_size, len(tok)))))
    for i, piece in enumerate(pieces):
        if i in special or piece is None:
            continue
        if all(ch in inv for ch in piece):
            out[i] = len(piece)  # byte-level BPE: one unicode char per byte
        else:
            out[i] = len(tok.decode([i]).encode("utf-8"))
    return out
