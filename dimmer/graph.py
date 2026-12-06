"""Multimodal relational dialogue graph for DiMMER (branch linh_dev), after CORECT (Nguyen et al., 2023).

Nodes: one per (utterance i, modality m), features H_m[i] from the Bi-Mamba branches. Relations:
  temporal   i <- j in the same modality m, for j in [i - wp, i + wf]; type = (m, sign(j - i)) [x same/other speaker]
  multimodal i <- i across modalities m' -> m (same utterance); type = (m', m)
Layer 1: relational GCN (per-relation weights, mean over each relation's neighbours, plus a root weight).
Layer 2: graph transformer (multi-head attention restricted to the edges, plus a root/skip weight).
Regularisation: dropout inside both layers and DropEdge (training only).
Dense per dialogue (N = M * L nodes, L <= ~110 on IEMOCAP), so no torch_geometric dependency; padding nodes have no
edges and their outputs are zeroed.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultimodalGraph(nn.Module):
    def __init__(self, d: int, n_mods: int, wp: int = 11, wf: int = 5, speaker: bool = False, heads: int = 8,
                 dropout: float = 0.5, edge_drop: float = 0.0):
        super().__init__()
        assert d % heads == 0
        self.edge_drop = edge_drop
        self.M, self.wp, self.wf, self.speaker, self.h = n_mods, wp, wf, speaker, heads
        self.n_temp = 3 * n_mods * (2 if speaker else 1)
        self.R = self.n_temp + n_mods * (n_mods - 1)
        # RGCN: basis-free, one weight per relation
        self.w_rel = nn.Parameter(torch.randn(self.R, d, d) * d ** -0.5)
        self.w_root1 = nn.Linear(d, d)
        # graph transformer
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.w_root2 = nn.Linear(d, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    @torch.no_grad()
    def relations(self, speakers: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(B, N, N) long: relation of edge target n <- source n', -1 for no edge. Node n = m * L + i."""
        B, L = mask.shape
        M, dev = self.M, mask.device
        i = torch.arange(L, device=dev)
        diff = i.view(1, L) - i.view(L, 1)                                   # [target i, source j] = j - i
        win = (diff >= -self.wp) & (diff <= self.wf)
        sgn = diff.sign() + 1                                                # 0 past, 1 self, 2 future
        valid = mask.unsqueeze(2) & mask.unsqueeze(1)                        # (B, L, L)
        rel = torch.full((B, M, L, M, L), -1, dtype=torch.long, device=dev)
        for m in range(M):
            r = (m * 3 + sgn).expand(B, L, L)
            if self.speaker:
                same = (speakers.unsqueeze(2) == speakers.unsqueeze(1)).long()
                r = r * 2 + same
            rel[:, m, :, m, :] = torch.where(win & valid, r, torch.full_like(r, -1))
        eye = torch.eye(L, dtype=torch.bool, device=dev).unsqueeze(0) & valid
        k = self.n_temp
        for m in range(M):            # target modality
            for m2 in range(M):       # source modality
                if m2 != m:
                    rel[:, m, :, m2, :] = torch.where(eye, torch.full((B, L, L), k, device=dev), rel[:, m, :, m2, :])
                    k += 1
        return rel.view(B, M * L, M * L)

    def forward(self, H: list, speakers: torch.Tensor, mask: torch.Tensor) -> list:
        """H: list of M tensors (B, L, d). Returns M tensors (B, L, d)."""
        B, L = mask.shape
        x = torch.cat(H, 1)                                                  # (B, N, d)
        rel = self.relations(speakers, mask)
        if self.training and self.edge_drop > 0:     # DropEdge: remove each edge except self-loops independently
            N = rel.shape[-1]
            drop = (torch.rand(rel.shape, device=rel.device) < self.edge_drop) & \
                ~torch.eye(N, dtype=torch.bool, device=rel.device)
            rel = rel.masked_fill(drop, -1)
        node = mask.repeat(1, self.M).unsqueeze(-1).to(x.dtype)              # (B, N, 1)
        # layer 1: RGCN
        xr = torch.einsum("bnd,rde->bnre", x, self.w_rel.to(x.dtype))        # (B, N, R, d)
        agg = self.w_root1(x)
        for r in range(self.R):
            A = (rel == r).to(x.dtype)
            A = A / A.sum(-1, keepdim=True).clamp(min=1)
            agg = agg + A @ xr[:, :, r]
        x = self.norm1(x + self.drop(F.gelu(agg))) * node
        # layer 2: graph transformer over the same edges
        dh = x.shape[-1] // self.h
        q, k, v = (f(x).view(B, -1, self.h, dh).transpose(1, 2) for f in (self.q, self.k, self.v))
        adj = (rel >= 0).unsqueeze(1)
        adj = adj | torch.eye(adj.shape[-1], dtype=torch.bool, device=x.device)   # padding rows: no NaN
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=adj, dropout_p=self.drop.p if self.training else 0.0)
        att = att.transpose(1, 2).reshape(B, -1, self.h * dh)
        x = self.norm2(x + self.drop(F.leaky_relu(att + self.w_root2(x)))) * node
        return list(x.view(B, self.M, L, -1).unbind(1))
