"""Mamba2 (SSD) block in pure PyTorch, with optional fallback to the official
`mamba_ssm` CUDA kernels.

The pure-PyTorch path follows the chunked "SSD minimal" algorithm from
Dao & Gu (2024), "Transformers are SSMs" (Mamba2). It runs on CPU/GPU without
custom kernels, is differentiable, and is exact (tested against a naive
sequential recurrence in tests/test_all.py).

Block layout (matches the innermost panel of Fig. 1 in BiSSM-CL):

    u ──Linear──► [z | xBC | dt]
                   xBC ─► causal depthwise Conv ─► SiLU ─► SSM(x, B, C, dt) ─┐
                   z   ─────────────────────────► SiLU ──────────────────────⊙─► Norm ─► Linear
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# SSD core
# --------------------------------------------------------------------------- #
def segsum(x: torch.Tensor) -> torch.Tensor:
    """Stable segment sum.

    x: (..., T)  ->  out: (..., T, T) where out[..., i, j] = sum_{k=j+1}^{i} x_k
    for i >= j and -inf for i < j.
    """
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)  # [..., i, j] = x_i
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)


def ssd_chunked(X, A, B, C, chunk_size: int):
    """Chunked SSD scan (exact, causal).

    X: (b, L, h, p)   input already multiplied by dt
    A: (b, L, h)      log-decay already multiplied by dt (A*dt, negative)
    B: (b, L, h, n)
    C: (b, L, h, n)
    returns Y: (b, L, h, p)
    """
    b, L, h, p = X.shape
    pad = (chunk_size - L % chunk_size) % chunk_size
    if pad:
        # zero padding at the END is harmless for a causal scan
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        A = F.pad(A, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
    Lp = L + pad
    c = Lp // chunk_size
    X = X.reshape(b, c, chunk_size, h, p)
    B = B.reshape(b, c, chunk_size, h, -1)
    C = C.reshape(b, c, chunk_size, h, -1)
    A = A.reshape(b, c, chunk_size, h).permute(0, 3, 1, 2)  # (b, h, c, l)
    A_cumsum = torch.cumsum(A, dim=-1)

    # 1) intra-chunk (diagonal blocks)
    Lmat = torch.exp(segsum(A))  # (b, h, c, l, l)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Lmat, X)

    # 2) final state of each chunk
    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)  # (b, h, c, l)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)

    # 3) inter-chunk recurrence
    init = torch.zeros_like(states[:, :1])
    states = torch.cat([init, states], dim=1)  # (b, c+1, h, p, n)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[..., -1], (1, 0))))  # (b, h, c+1, c+1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states = new_states[:, :-1]

    # 4) state -> output
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)

    Y = (Y_diag + Y_off).reshape(b, Lp, h, p)
    return Y[:, :L]


def ssd_sequential_reference(X, A, B, C):
    """Naive O(L) recurrence, used only for testing ssd_chunked."""
    b, L, h, p = X.shape
    n = B.shape[-1]
    state = X.new_zeros(b, h, p, n)
    ys = []
    for t in range(L):
        state = state * torch.exp(A[:, t])[..., None, None] + X[:, t, :, :, None] * B[:, t, :, None, :]
        ys.append(torch.einsum("bhpn,bhn->bhp", state, C[:, t]))
    return torch.stack(ys, dim=1)


# --------------------------------------------------------------------------- #
# Mamba2 block
# --------------------------------------------------------------------------- #
class RMSNormGated(nn.Module):
    """norm(y * silu(z)), as in Mamba2 (the 'Norm' box after the Hadamard product)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, y, z):
        y = y * F.silu(z)
        var = y.pow(2).mean(-1, keepdim=True)
        return y * torch.rsqrt(var + self.eps) * self.weight


class Mamba2Torch(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 128,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        chunk_size: int = 64,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        dt_init_floor: float = 1e-4,
        A_init_range=(1.0, 16.0),
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        assert self.d_inner % headdim == 0, "expand*d_model must be divisible by headdim"
        self.headdim = headdim
        self.nheads = self.d_inner // headdim
        assert self.nheads % ngroups == 0
        self.ngroups = ngroups
        self.chunk_size = chunk_size

        d_in_proj = 2 * self.d_inner + 2 * ngroups * d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)
        self.conv_dim = self.d_inner + 2 * ngroups * d_state
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, d_conv, groups=self.conv_dim, padding=d_conv - 1
        )

        dt = torch.exp(
            torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        A = torch.empty(self.nheads).uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNormGated(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # u: (b, L, d_model)
        b, L, _ = u.shape
        zxbcdt = self.in_proj(u)
        z, xBC, dt = torch.split(zxbcdt, [self.d_inner, self.conv_dim, self.nheads], dim=-1)
        xBC = self.conv1d(xBC.transpose(1, 2))[..., :L].transpose(1, 2)  # causal
        xBC = F.silu(xBC)
        x, Bm, Cm = torch.split(
            xBC, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1
        )
        dt = F.softplus(dt + self.dt_bias)  # (b, L, h)
        A = -torch.exp(self.A_log.float())  # (h,)

        x = x.reshape(b, L, self.nheads, self.headdim)
        rep = self.nheads // self.ngroups
        Bm = Bm.reshape(b, L, self.ngroups, self.d_state).repeat_interleave(rep, dim=2)
        Cm = Cm.reshape(b, L, self.ngroups, self.d_state).repeat_interleave(rep, dim=2)

        y = ssd_chunked(x * dt.unsqueeze(-1), A * dt, Bm, Cm, self.chunk_size)
        y = y + x * self.D[:, None]
        y = y.reshape(b, L, self.d_inner)
        return self.out_proj(self.norm(y, z))


def build_mamba2(d_model: int, backend: str = "auto", **kw) -> nn.Module:
    """backend: 'torch' | 'cuda' (mamba_ssm) | 'auto' (cuda if importable and GPU present)."""
    if backend in ("auto", "cuda"):
        try:
            from mamba_ssm import Mamba2 as Mamba2CUDA  # type: ignore

            if torch.cuda.is_available():
                return Mamba2CUDA(d_model=d_model, **kw)
            if backend == "cuda":
                raise RuntimeError("backend='cuda' requested but no GPU is available")
        except ImportError:
            if backend == "cuda":
                raise
    return Mamba2Torch(d_model=d_model, **kw)
