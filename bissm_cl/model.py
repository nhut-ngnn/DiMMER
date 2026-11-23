"""BiSSM-CL model (operates on utterance-level features of a dialogue)."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .modules import LRBM, MCAF, Classifier, SinusoidalPE

MODALITIES = ("t", "a", "v")


@dataclass
class BiSSMCLConfig:
    # input feature sizes (BERT-base / Wav2Vec2-base / CLIP ViT-B/32 by default)
    d_text: int = 768
    d_audio: int = 768
    d_visual: int = 512
    # model
    d_model: int = 1024            # Sec 4.2: "constant 1024-channel dimension"
    d_ffn: int = 1024
    n_lrbm_layers: int = 1         # Sec 4.2: single LRBM layer
    dw_kernel: int = 5
    n_heads: int = 8               # Table 2
    n_classes: int = 6
    n_speakers: int = 2
    max_len: int = 512
    dropout: float = 0.5
    proj_kernel: int = 1           # Conv1D kernel for Eq. (1); not given in the paper
    # Without the next three the content of frozen BERT/W2V/CLIP features (per-dim std 0.02-0.3)
    # is drowned by PE + speaker embedding and MCAF erases per-utterance information: the model
    # predicts a single class for many epochs (IEMOCAP: test WF1 36.7 -> 58.0 at 30 epochs).
    input_norm: bool = True        # LayerNorm on the raw features before Eq. (1)
    spk_init_std: float = 0.02     # init std of the speaker embedding (nn.Embedding default: 1)
    mcaf_residual: bool = True     # O_m = LN(MHA(H_m, H_F, H_F) + H_m); Eq. (14) has no residual
    attn_dropout: float | None = None  # dropout on MCAF attention weights (None -> dropout)
    modality_dropout: float = 0.0  # training: per dialogue, prob. of zeroing one random modality's input
    modalities: tuple = MODALITIES  # branches that are built (modality ablation): any non-empty subset of t, a, v
    input_dropout: float = 0.0     # dropout on the (normalised) input features, before Eq. (1)
    # module ablations (all True = the full model)
    use_ssm: bool = True           # Bi-SSM sub-block of the LRBM (Eq. 10)
    bidirectional: bool = True     # backward scan of the Bi-SSM (False: forward / causal scan only)
    use_ffn: bool = True           # ConvFFN sub-block of the LRBM (Eq. 11-12)
    use_mcaf: bool = True          # MCAF fusion (Eq. 13-14); False: O_m = H_m, O_x = sum of H_m
    use_pe: bool = True            # positional encoding (Eq. 2)
    use_speaker: bool = True       # speaker embedding (Eq. 3-4)
    grad_ckpt: bool = False        # gradient checkpointing of the LRBM layers (less GPU memory)
    # Mamba2
    d_state: int = 512             # Table 2
    d_conv: int = 4
    expand: int = 2
    headdim: int = 64
    chunk_size: int = 64
    ssm_backend: str = "auto"      # 'torch' | 'cuda' | 'auto'

    def mamba_kw(self):
        return dict(d_state=self.d_state, d_conv=self.d_conv, expand=self.expand,
                    headdim=self.headdim, chunk_size=self.chunk_size)

    def to_dict(self):
        return asdict(self)


class BiSSMCL(nn.Module):
    def __init__(self, cfg: BiSSMCLConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        in_dims = {"t": cfg.d_text, "a": cfg.d_audio, "v": cfg.d_visual}
        self.mods = tuple(m for m in MODALITIES if m in cfg.modalities)
        assert self.mods, cfg.modalities

        # Eq. (1): dimensionality alignment
        self.in_norm = nn.ModuleDict({
            m: nn.LayerNorm(in_dims[m]) if cfg.input_norm else nn.Identity() for m in self.mods
        })
        self.proj = nn.ModuleDict({
            m: nn.Conv1d(in_dims[m], d, cfg.proj_kernel, padding=cfg.proj_kernel // 2)
            for m in self.mods
        })
        # Eq. (2)-(4): positional + speaker embeddings (shared across modalities)
        self.pe = SinusoidalPE(d, cfg.max_len)
        if cfg.use_speaker:
            self.spk = nn.Embedding(cfg.n_speakers, d)   # V_s · onehot(S_j)
            nn.init.normal_(self.spk.weight, std=cfg.spk_init_std)
        # Sec 3.3.1: modality enhancement
        self.lrbm = nn.ModuleDict({
            m: nn.ModuleList([
                LRBM(d, cfg.d_ffn, cfg.dropout, cfg.mamba_kw(), cfg.dw_kernel, cfg.ssm_backend,
                     cfg.use_ssm, cfg.use_ffn, cfg.bidirectional)
                for _ in range(cfg.n_lrbm_layers)
            ])
            for m in self.mods
        })
        # Sec 3.3.2: modality fusion
        attn_dropout = cfg.dropout if cfg.attn_dropout is None else cfg.attn_dropout
        self.mcaf = MCAF(d, cfg.n_heads, attn_dropout, self.mods, cfg.mcaf_residual) if cfg.use_mcaf else None
        # Sec 3.4 / 3.5: classifiers for t, a, v and fused x
        self.cls = nn.ModuleDict({m: Classifier(d, cfg.n_classes, cfg.dropout)
                                  for m in self.mods + ("x",)})

    # ------------------------------------------------------------------ #
    def forward(self, feats: dict, speakers: torch.Tensor, mask: torch.Tensor,
                return_features: bool = False):
        """
        feats:    {'t': (B,L,d_text), 'a': (B,L,d_audio), 'v': (B,L,d_visual)}
        speakers: (B,L) long speaker ids
        mask:     (B,L) bool, True for real utterances
        returns:  {'t','a','v','x'} -> logits (B,L,C)
        """
        mask = mask.bool()
        lengths = mask.sum(1)
        B, L = mask.shape
        pos_spk = torch.zeros(1, L, self.cfg.d_model, device=mask.device)
        if self.cfg.use_pe:
            pos_spk = pos_spk + self.pe(L).unsqueeze(0)
        if self.cfg.use_speaker:
            pos_spk = pos_spk + self.spk(speakers.clamp(min=0))

        keep = {m: 1.0 for m in self.mods}
        if self.training and self.cfg.modality_dropout > 0 and len(self.mods) > 1:
            drop = torch.rand(B, device=mask.device) < self.cfg.modality_dropout
            which = torch.randint(len(self.mods), (B,), device=mask.device)
            keep = {m: (~(drop & (which == i))).float().view(B, 1, 1) for i, m in enumerate(self.mods)}

        H = {}
        for m in self.mods:
            x = F.dropout(self.in_norm[m](feats[m] * keep[m]), self.cfg.input_dropout, self.training)
            u = self.proj[m](x.transpose(1, 2)).transpose(1, 2)              # U_m
            u = (u + pos_spk) * mask.unsqueeze(-1)                       # Û_m, Eq. (5)
            for layer in self.lrbm[m]:
                if self.cfg.grad_ckpt and self.training and torch.is_grad_enabled():
                    u = checkpoint(layer, u, lengths, mask)
                else:
                    u = layer(u, lengths, mask)
            H[m] = u                                                     # H_m

        if self.cfg.use_mcaf:
            O, H_F = self.mcaf(H, mask)
        else:
            O, H_F = dict(H), None
        O["x"] = sum(O[m] for m in self.mods)                            # Eq. (15)
        logits = {m: self.cls[m](O[m]) for m in self.mods + ("x",)}
        if return_features:
            return logits, {"H": H, "H_F": H_F, "O": O}
        return logits

    # ------------------------------------------------------------------ #
    def branch_parameters(self) -> dict:
        """Split parameters into the 4 optimizer groups of Sec. 4.2:
        text / audio / visual branches and the shared fusion block."""
        groups = {"t": [], "a": [], "v": [], "fusion": []}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            parts = name.split(".")
            if parts[0] in ("in_norm", "proj", "lrbm", "cls") and parts[1] in self.mods:
                groups[parts[1]].append(p)
            else:  # mcaf.*, cls.x.*, spk.*
                groups["fusion"].append(p)
        return groups
