"""Gated multi-view text input (branch linh_dev).

The text features of V fine-tuned encoders (concatenated by scripts/concat_text.py, V equal blocks) are not simply
concatenated and projected: every view gets its own normalisation and projection, and a per-utterance reliability
gate mixes them,

    h_i^k = W_k LN_k(x_i^k)                                 (k = 1..V, d_model)
    s_i^k = w^T tanh(U h_i^k)                               (view score, shared U, w)
    pi_i  = softmax_k(s_i^k + log m_i^k),   m_i^k ~ Bernoulli(1 - p)  during training, m = 1 at test
    u_i   = sum_k pi_i^k h_i^k                              (U_t of Eq. 1)

View dropout (m) removes whole encoders at random (at least one is kept), so each view has to be predictive on its
own and the gate learns which encoder to trust for which utterance, the way a multi-encoder ensemble averages them.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiViewText(nn.Module):
    def __init__(self, d_in: int, n_views: int, d: int, view_drop: float = 0.0, hidden: int = 128):
        super().__init__()
        assert d_in % n_views == 0, (d_in, n_views)
        dv = d_in // n_views
        self.n_views, self.view_drop = n_views, view_drop
        self.norm = nn.ModuleList([nn.LayerNorm(dv) for _ in range(n_views)])
        self.proj = nn.ModuleList([nn.Linear(dv, d) for _ in range(n_views)])
        self.score = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, input_dropout: float = 0.0):
        """x (B, L, V*dv) -> u (B, L, d), pi (B, L, V)."""
        xs = x.chunk(self.n_views, -1)
        h = torch.stack([p(F.dropout(n(v), input_dropout, self.training))
                         for v, n, p in zip(xs, self.norm, self.proj)], -2)          # (B, L, V, d)
        s = self.score(h).squeeze(-1)                                                # (B, L, V)
        if self.training and self.view_drop > 0:
            keep = torch.rand_like(s) >= self.view_drop
            none = ~keep.any(-1, keepdim=True)
            forced = F.one_hot(torch.randint(self.n_views, s.shape[:-1], device=s.device), self.n_views).bool()
            keep = keep | (none & forced)
            s = s.masked_fill(~keep, float("-inf"))
        pi = s.softmax(-1)
        return (pi.unsqueeze(-1) * h).sum(-2), pi
