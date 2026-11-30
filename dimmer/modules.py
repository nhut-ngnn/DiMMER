"""Building blocks of DiMMER, based on BiSSM-CL (Li et al., Information Fusion 135 (2026) 104455).

Equation numbers in comments refer to the paper.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba2 import build_mamba2


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def flip_padded(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse each sequence over its *valid* length only; padding stays at the end.

    x: (B, L, D), lengths: (B,). The operation is an involution, so applying it
    twice restores the input. Because padding stays at the end, a causal scan
    over the flipped sequence never mixes padding into valid positions.
    """
    B, L = x.shape[:2]
    idx = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
    rev = lengths.unsqueeze(1) - 1 - idx
    rev = torch.where(rev >= 0, rev, idx)
    return x.gather(1, rev.unsqueeze(-1).expand_as(x))


class SinusoidalPE(nn.Module):
    """Eq. (2): standard sinusoidal positional encoding over utterance positions."""

    def __init__(self, d: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d // 2])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, L: int) -> torch.Tensor:
        if L > self.pe.size(0):
            raise ValueError(f"Dialogue length {L} exceeds max_len {self.pe.size(0)}")
        return self.pe[:L]


# --------------------------------------------------------------------------- #
# LRBM = Pre-Norm Bi-SSM + Pre-Norm ConvFFN
# --------------------------------------------------------------------------- #
class BiSSM(nn.Module):
    """Bi-SSM sub-block (Eq. 10, Fig. 1 'SSM Block').

    x = LN(U_hat)
    H_fwd = Mamba2_fwd(Linear(x))
    H_bwd = Flip(Mamba2_bwd(Flip(Linear(x))))     # independent parameters
    S_m   = Dropout( Linear(H_fwd + H_bwd) + x )
    """

    def __init__(self, d_model: int, dropout: float, mamba_kw: dict, backend: str = "auto",
                 bidirectional: bool = True):
        super().__init__()
        self.in_linear = nn.Linear(d_model, d_model)
        self.ssm_fwd = build_mamba2(d_model, backend=backend, **mamba_kw)
        # ablation: bidirectional=False keeps the forward (causal) scan only
        self.ssm_bwd = build_mamba2(d_model, backend=backend, **mamba_kw) if bidirectional else None
        self.out_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.in_linear(x)
        h_fwd = self.ssm_fwd(h)
        if self.ssm_bwd is None:
            return self.dropout(self.out_linear(h_fwd) + x)
        h_bwd = flip_padded(self.ssm_bwd(flip_padded(h, lengths)), lengths)
        return self.dropout(self.out_linear(h_fwd + h_bwd) + x)


class ConvFFN(nn.Module):
    """Eq. (11) + Fig. 1 left panel: Linear -> GELU -> (DwConv + skip) -> Linear.

    Sec. 4.2: depthwise conv kernel 5, stride 1, padding 2, constant channel width.
    The conv runs along the utterance axis of the dialogue.
    """

    def __init__(self, d_model: int, d_hidden: int, kernel_size: int = 5, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.dwconv = nn.Conv1d(
            d_hidden, d_hidden, kernel_size, stride=1, padding=kernel_size // 2, groups=d_hidden
        )
        self.fc2 = nn.Linear(d_hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))                       # S''_m = GELU(.)
        h = h * mask.unsqueeze(-1)                    # no leakage from padded utterances
        h = self.dwconv(h.transpose(1, 2)).transpose(1, 2) + h   # D_m = DwConv(S'') + S''
        return self.dropout(self.fc2(h))


class LRBM(nn.Module):
    """Local Region Bi-Mamba block (Sec. 3.3.1).

    S'_m = BiSSM(LN(U_hat)) + U_hat                  (Eq. 10)
    H_m  = ConvFFN(LN(S'_m)) + S'_m                  (Eq. 11-12)
    """

    def __init__(self, d_model: int, d_ffn: int, dropout: float, mamba_kw: dict,
                 dw_kernel: int = 5, backend: str = "auto", use_ssm: bool = True, use_ffn: bool = True,
                 bidirectional: bool = True):
        super().__init__()
        # ablations: use_ssm=False / use_ffn=False drop the sub-block (its residual branch becomes the identity)
        self.norm1 = nn.LayerNorm(d_model) if use_ssm else None
        self.bissm = BiSSM(d_model, dropout, mamba_kw, backend, bidirectional) if use_ssm else None
        self.norm2 = nn.LayerNorm(d_model) if use_ffn else None
        self.ffn = ConvFFN(d_model, d_ffn, dw_kernel, dropout) if use_ffn else None

    def forward(self, u_hat: torch.Tensor, lengths: torch.Tensor, mask: torch.Tensor):
        s_prime = self.bissm(self.norm1(u_hat), lengths) + u_hat if self.bissm is not None else u_hat
        h = self.ffn(self.norm2(s_prime), mask) + s_prime if self.ffn is not None else s_prime
        return h * mask.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# MCAF
# --------------------------------------------------------------------------- #
class MCAF(nn.Module):
    """Multi-source Consistency Attention Fusion (Sec. 3.3.2).

    H_F = W_F [H_t; H_a; H_v] + b_F                        (Eq. 13)
    O_m = LN( MultiHead(Q=H_m, K=H_F, V=H_F) )             (Eq. 14), one MHA per modality
    O_x = O_t + O_a + O_v                                  (Eq. 15)  -> done in the model
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float,
                 modalities=("t", "a", "v"), residual: bool = False):
        super().__init__()
        self.modalities = modalities
        self.fuse = nn.Linear(len(modalities) * d_model, d_model)
        self.attn = nn.ModuleDict(
            {m: nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
             for m in modalities}
        )
        self.norm = nn.ModuleDict({m: nn.LayerNorm(d_model) for m in modalities})
        self.residual = residual  # paper: no residual (Eq. 14); kept as an ablation switch

    def forward(self, H: dict, mask: torch.Tensor):
        H_F = self.fuse(torch.cat([H[m] for m in self.modalities], dim=-1))
        kpm = ~mask  # True = ignore
        out = {}
        for m in self.modalities:
            o, _ = self.attn[m](H[m], H_F, H_F, key_padding_mask=kpm, need_weights=False)
            if self.residual:
                o = o + H[m]
            out[m] = self.norm[m](o) * mask.unsqueeze(-1)
        return out, H_F


class Classifier(nn.Module):
    """Sec. 3.4: FC -> GELU -> (dropout) -> FC to logits (softmax is applied in the loss)."""

    def __init__(self, d_model: int, n_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, n_classes)
        )

    def forward(self, x):
        return self.net(x)
