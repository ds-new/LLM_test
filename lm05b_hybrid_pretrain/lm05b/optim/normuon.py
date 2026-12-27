"""NorMuon: Muon with Polar Express orthogonalization, neuron-wise variance normalization, per-head blocks,
Moonlight RMS matching and cautious weight decay.

For each hidden matrix W (fp32 master copy) with gradient G:
    M <- beta*M + (1-beta)*G                      momentum (EMA form)
    U <- (1-beta)*G + beta*M                       Nesterov look-ahead
    for each block B of U (one attention / GDN head, or the whole matrix):
        O_B = PolarExpress(B)                       ~ polar factor, 5 BF16 iterations
        O_B = NorMuon(O_B)                          row-wise EMA second moment, Frobenius norm preserved
        O_B *= rms * sqrt(max(rows_B, cols_B))      element RMS = rms, the same scale AdamW updates have
    W <- W - lr*wd*W*[O*W >= 0] - lr*O               cautious decoupled weight decay

References (via pretrain-index): Muon (Jordan 2024), Moonlight RMS matching (arXiv:2502.16982), Polar Express
(arXiv:2505.16932), NorMuon (arXiv:2510.05491), Cautious Weight Decay (arXiv:2510.12402), per-head Muon (Kimi K3).
"""
from __future__ import annotations

import math
from typing import Optional

import torch

# Minimax-optimal per-iteration odd quintics for 5 iterations (safety factor 2e-2, cushion 2), the values used by
# modded-nanogpt's Polar Express implementation (arXiv:2505.16932). Inputs must be scaled by ||X||_F * 1.02.
POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def polar_express(G: torch.Tensor, steps: int = 5, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Approximate polar factor of each matrix in a [..., m, n] batch. Returns float32."""
    if not 1 <= steps <= len(POLAR_EXPRESS_COEFFS):
        raise ValueError(f"steps must be in [1, {len(POLAR_EXPRESS_COEFFS)}]")
    X = G.to(dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    for a, b, c in POLAR_EXPRESS_COEFFS[:steps]:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.float()


def normuon_normalize(O: torch.Tensor, v: torch.Tensor, beta2: float, eps: float = 1e-10) -> torch.Tensor:
    """O: [nb, m, n] float32 orthogonalized blocks; v: [nb, m, 1] float32 EMA of row mean-squares (in-place)."""
    row_ms = O.square().mean(dim=-1, keepdim=True)
    v.lerp_(row_ms, 1.0 - beta2)
    On = O * v.clamp_min(eps).rsqrt()
    scale = O.norm(dim=(-2, -1), keepdim=True) / On.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    return On * scale


def _runs(sizes: list[int]) -> list[tuple[int, int, int]]:
    """Group consecutive equal block sizes: returns (offset, count, size) runs."""
    runs, off, i = [], 0, 0
    while i < len(sizes):
        j = i
        while j < len(sizes) and sizes[j] == sizes[i]:
            j += 1
        runs.append((off, j - i, sizes[i]))
        off += (j - i) * sizes[i]
        i = j
    return runs


class NorMuon(torch.optim.Optimizer):
    """Each param group carries `blocks`: a list aligned with `params`, each None (whole matrix) or
    ("rows"|"cols", [block sizes]) describing how to partition the matrix before orthogonalization."""

    def __init__(self, param_groups, lr: float = 2e-3, momentum: float = 0.95, nesterov: bool = True,
                 ns_steps: int = 5, rms: float = 0.2, normuon: bool = True, beta2: float = 0.95,
                 weight_decay: float = 0.1, cautious_wd: bool = True, ns_dtype: torch.dtype = torch.bfloat16):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, rms=rms,
                        normuon=normuon, beta2=beta2, weight_decay=weight_decay, cautious_wd=cautious_wd)
        super().__init__(param_groups, defaults)
        self.ns_dtype = ns_dtype
        self.collect_stats = False
        self.stats: dict[str, torch.Tensor] = {}
        for g in self.param_groups:
            blocks = g.setdefault("blocks", [None] * len(g["params"]))
            if len(blocks) != len(g["params"]):
                raise ValueError("`blocks` must align with `params`")
            for p, spec in zip(g["params"], blocks):
                if p.ndim != 2:
                    raise ValueError("NorMuon only handles 2D matrices")
                if spec is not None:
                    axis, sizes = spec
                    dim = 0 if axis == "rows" else 1
                    if sum(sizes) != p.shape[dim]:
                        raise ValueError(f"block sizes {sum(sizes)} != {p.shape[dim]} ({axis})")

    # ---------------------------------------------------------------- core
    def _direction(self, u: torch.Tensor, spec, state: dict, group: dict) -> torch.Tensor:
        """Orthogonalized, normalized, RMS-matched direction (fp32, same shape as u)."""
        out = torch.empty_like(u)
        if spec is None:
            runs, axis = [(0, 1, u.shape[0])], "rows"
        else:
            axis, sizes = spec
            runs = _runs(list(sizes))
        for r, (off, cnt, size) in enumerate(runs):
            if axis == "rows":
                blk = u[off:off + cnt * size].reshape(cnt, size, u.shape[1])
            else:
                blk = u[:, off:off + cnt * size].reshape(u.shape[0], cnt, size).permute(1, 0, 2)
            O = polar_express(blk, group["ns_steps"], self.ns_dtype)
            if group["normuon"]:
                key = f"v{r}"
                if key not in state:
                    state[key] = torch.zeros(O.shape[0], O.shape[1], 1, dtype=torch.float32, device=u.device)
                O = normuon_normalize(O, state[key], group["beta2"])
            O = O * (group["rms"] * math.sqrt(max(O.shape[-2], O.shape[-1])))
            if axis == "rows":
                out[off:off + cnt * size] = O.reshape(cnt * size, u.shape[1])
            else:
                out[:, off:off + cnt * size] = O.permute(1, 0, 2).reshape(u.shape[0], cnt * size)
        return out

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("closure not supported")
        if self.collect_stats:
            self.stats = {}
        for group in self.param_groups:
            lr, wd, beta = group["lr"], group["weight_decay"], group["momentum"]
            label = group.get("label", "muon")
            for p, spec in zip(group["params"], group["blocks"]):
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if "momentum" not in st:
                    st["momentum"] = torch.zeros_like(p, dtype=torch.float32)
                m = st["momentum"]
                m.lerp_(g, 1.0 - beta)
                u = g.lerp(m, beta) if group["nesterov"] else m
                d = self._direction(u, spec, st, group)
                if self.collect_stats:
                    s = self.stats.setdefault(label, torch.zeros(2, device=p.device))
                    s[0] += (lr * d).square().sum()
                    s[1] += p.float().square().sum()
                if wd > 0:
                    if group["cautious_wd"]:
                        mask = (d * p) >= 0
                        p.sub_(p * mask, alpha=lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(d.to(p.dtype), alpha=-lr)
        return None
