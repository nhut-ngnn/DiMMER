"""Building blocks of DiMMER: the Compact Bi-Mamba Context Block (CBMB), the Residual Cross-modal Attention
Fusion (RCAF), the classifier heads and the alternative context encoders of the ablation study."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba2 import build_mamba2


def flip_padded(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse each sequence over its valid length only; padding stays at the end.

    x: (B, L, D), lengths: (B,). The operation is an involution. Because padding stays at the end, a causal
    scan over the flipped sequence never mixes padding into valid positions.
    """
    B, L = x.shape[:2]
    idx = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
    rev = lengths.unsqueeze(1) - 1 - idx
    rev = torch.where(rev >= 0, rev, idx)
    return x.gather(1, rev.unsqueeze(-1).expand_as(x))


class SinusoidalPE(nn.Module):
    """Sinusoidal positional encoding over utterance positions."""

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
# CBMB = pre-norm bidirectional SSM block + pre-norm ConvFFN
# --------------------------------------------------------------------------- #
class BiSSM(nn.Module):
    """Bidirectional SSM block.

    h     = Linear(x)
    H_fwd = Mamba2_fwd(h),  H_bwd = Flip(Mamba2_bwd(Flip(h)))     (independent parameters)
    out   = Dropout(Linear(H_fwd + H_bwd) + x)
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
    """Linear -> GELU -> (depthwise Conv1D over the utterance axis + skip) -> Linear."""

    def __init__(self, d_model: int, d_hidden: int, kernel_size: int = 5, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.dwconv = nn.Conv1d(d_hidden, d_hidden, kernel_size, stride=1, padding=kernel_size // 2,
                                groups=d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = h * mask.unsqueeze(-1)                                   # no leakage from padded utterances
        h = self.dwconv(h.transpose(1, 2)).transpose(1, 2) + h
        return self.dropout(self.fc2(h))


class CBMB(nn.Module):
    """Compact Bi-Mamba Context Block.

    S_m = BiSSM(LN(U_m)) + U_m
    H_m = ConvFFN(LN(S_m)) + S_m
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

    def forward(self, u: torch.Tensor, lengths: torch.Tensor, mask: torch.Tensor):
        s = self.bissm(self.norm1(u), lengths) + u if self.bissm is not None else u
        h = self.ffn(self.norm2(s), mask) + s if self.ffn is not None else s
        return h * mask.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# Alternative context encoders (ablation: CBMB replaced)
# --------------------------------------------------------------------------- #
class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder layer over the whole dialogue (no causal mask; padding is masked)."""

    def __init__(self, d_model: int, d_ffn: int, n_heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ffn), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ffn, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, u: torch.Tensor, lengths: torch.Tensor, mask: torch.Tensor):
        x = self.norm1(u)
        a, _ = self.attn(x, x, x, key_padding_mask=~mask, need_weights=False)
        s = u + self.dropout(a)
        h = s + self.dropout(self.ffn(self.norm2(s)))
        return h * mask.unsqueeze(-1)


class GRUBlock(nn.Module):
    """Pre-norm bidirectional GRU (d/2 hidden units per direction) with a residual connection."""

    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * (d_model // 2), d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, u: torch.Tensor, lengths: torch.Tensor, mask: torch.Tensor):
        packed = nn.utils.rnn.pack_padded_sequence(self.norm(u), lengths.clamp(min=1).cpu(), batch_first=True,
                                                   enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=u.shape[1])
        return (u + self.dropout(self.out(h))) * mask.unsqueeze(-1)


# --------------------------------------------------------------------------- #
# RCAF
# --------------------------------------------------------------------------- #
class RCAF(nn.Module):
    """Residual Cross-modal Attention Fusion.

    H_F = Linear([H_t ; H_a ; H_v])
    O_m = LN(MHA_m(Q=H_m, K=H_F, V=H_F) + H_m)      one attention module per modality
    (O_x = O_t + O_a + O_v is computed in the model)
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float,
                 modalities=("t", "a", "v"), residual: bool = True):
        super().__init__()
        self.modalities = modalities
        self.fuse = nn.Linear(len(modalities) * d_model, d_model)
        self.attn = nn.ModuleDict(
            {m: nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True) for m in modalities}
        )
        self.norm = nn.ModuleDict({m: nn.LayerNorm(d_model) for m in modalities})
        self.residual = residual  # ablation switch: False drops the residual connection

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
    """FC -> GELU -> Dropout -> FC to logits (softmax is applied in the loss)."""

    def __init__(self, d_model: int, n_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, n_classes)
        )

    def forward(self, x):
        return self.net(x)
