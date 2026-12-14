"""DiMMER model (operates on utterance-level features of a dialogue)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .modules import CBMB, RCAF, Classifier, GRUBlock, SinusoidalPE, TransformerBlock

MODALITIES = ("t", "a", "v")

# names used by checkpoints saved before the modules were renamed to the paper's terminology
_LEGACY_CFG = {"n_lrbm_layers": "n_layers", "use_mcaf": "use_rcaf", "mcaf_residual": "rcaf_residual"}
_LEGACY_KEYS = (("lrbm.", "cbmb."), ("mcaf.", "rcaf."))


@dataclass
class DiMMERConfig:
    # input feature sizes (RoBERTa-large / WavLM-large / CLIP ViT-B/32)
    d_text: int = 1024
    d_audio: int = 1024
    d_visual: int = 512
    # model
    d_model: int = 256
    d_ffn: int = 256
    n_layers: int = 1              # context-encoder layers per modality
    context_encoder: str = "cbmb"  # 'cbmb' | ablations: 'transformer' (no causal mask), 'gru' (bidirectional)
    dw_kernel: int = 5             # depthwise conv kernel of the ConvFFN
    n_heads: int = 8
    n_classes: int = 6
    n_speakers: int = 2
    max_len: int = 512
    dropout: float = 0.5
    input_dropout: float = 0.3     # dropout on the normalised input features
    proj_kernel: int = 1           # Conv1D kernel of the input projection
    input_norm: bool = True        # LayerNorm on the input features before the projection
    spk_init_std: float = 0.02     # init std of the speaker embedding
    rcaf_residual: bool = True     # O_m = LN(MHA(H_m, H_F, H_F) + H_m)
    attn_dropout: float | None = None  # dropout on the RCAF attention weights (None -> dropout)
    modalities: tuple = MODALITIES  # branches that are built (modality ablation): any non-empty subset of t, a, v
    # module ablations (all True = the full model)
    use_ssm: bool = True           # bidirectional SSM sub-block of the CBMB
    bidirectional: bool = True     # backward scan (False: forward / causal scan only)
    use_ffn: bool = True           # ConvFFN sub-block of the CBMB
    use_rcaf: bool = True          # RCAF fusion; False: O_m = H_m, O_x = sum of H_m
    use_pe: bool = True            # positional encoding
    use_speaker: bool = True       # speaker embedding
    grad_ckpt: bool = False        # gradient checkpointing of the context encoder (less GPU memory)
    # Mamba2
    d_state: int = 64
    d_conv: int = 4
    expand: int = 2
    headdim: int = 64
    chunk_size: int = 64
    ssm_backend: str = "auto"      # 'torch' | 'cuda' (mamba_ssm) | 'auto'

    def mamba_kw(self):
        return dict(d_state=self.d_state, d_conv=self.d_conv, expand=self.expand,
                    headdim=self.headdim, chunk_size=self.chunk_size)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DiMMERConfig":
        """Build a config from a checkpoint's dict; accepts the legacy field names and ignores unknown fields."""
        d = {_LEGACY_CFG.get(k, k): v for k, v in d.items()}
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        if "modalities" in d:
            d["modalities"] = tuple(d["modalities"])
        return cls(**d)


class DiMMER(nn.Module):
    def __init__(self, cfg: DiMMERConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        in_dims = {"t": cfg.d_text, "a": cfg.d_audio, "v": cfg.d_visual}
        self.mods = tuple(m for m in MODALITIES if m in cfg.modalities)
        assert self.mods, cfg.modalities

        # input embedding: U_m = Conv1D(Dropout(LN(x_m))) + PE + SE(speaker)
        self.in_norm = nn.ModuleDict({
            m: nn.LayerNorm(in_dims[m]) if cfg.input_norm else nn.Identity() for m in self.mods
        })
        self.proj = nn.ModuleDict({
            m: nn.Conv1d(in_dims[m], d, cfg.proj_kernel, padding=cfg.proj_kernel // 2) for m in self.mods
        })
        self.pe = SinusoidalPE(d, cfg.max_len)
        if cfg.use_speaker:
            self.spk = nn.Embedding(cfg.n_speakers, d)
            nn.init.normal_(self.spk.weight, std=cfg.spk_init_std)

        # dialogue context modelling, one encoder per modality
        def context_layer():
            if cfg.context_encoder == "cbmb":
                return CBMB(d, cfg.d_ffn, cfg.dropout, cfg.mamba_kw(), cfg.dw_kernel, cfg.ssm_backend,
                            cfg.use_ssm, cfg.use_ffn, cfg.bidirectional)
            if cfg.context_encoder == "transformer":
                return TransformerBlock(d, cfg.d_ffn, cfg.n_heads, cfg.dropout)
            if cfg.context_encoder == "gru":
                return GRUBlock(d, cfg.dropout)
            raise ValueError(f"unknown context_encoder {cfg.context_encoder!r}")

        self.cbmb = nn.ModuleDict({m: nn.ModuleList([context_layer() for _ in range(cfg.n_layers)])
                                   for m in self.mods})
        # cross-modal fusion
        attn_dropout = cfg.dropout if cfg.attn_dropout is None else cfg.attn_dropout
        self.rcaf = RCAF(d, cfg.n_heads, attn_dropout, self.mods, cfg.rcaf_residual) if cfg.use_rcaf else None
        # classifiers of the unimodal heads and of the fused head x
        self.cls = nn.ModuleDict({m: Classifier(d, cfg.n_classes, cfg.dropout) for m in self.mods + ("x",)})

    # ------------------------------------------------------------------ #
    def forward(self, feats: dict, speakers: torch.Tensor, mask: torch.Tensor, return_features: bool = False):
        """
        feats:    {'t': (B,L,d_text), 'a': (B,L,d_audio), 'v': (B,L,d_visual)}
        speakers: (B,L) long speaker ids
        mask:     (B,L) bool, True for real utterances
        returns:  {'t','a','v','x'} -> logits (B,L,C)
        """
        mask = mask.bool()
        lengths = mask.sum(1)
        L = mask.shape[1]
        pos_spk = torch.zeros(1, L, self.cfg.d_model, device=mask.device)
        if self.cfg.use_pe:
            pos_spk = pos_spk + self.pe(L).unsqueeze(0)
        if self.cfg.use_speaker:
            pos_spk = pos_spk + self.spk(speakers.clamp(min=0))

        H = {}
        for m in self.mods:
            x = F.dropout(self.in_norm[m](feats[m]), self.cfg.input_dropout, self.training)
            u = self.proj[m](x.transpose(1, 2)).transpose(1, 2)
            u = (u + pos_spk) * mask.unsqueeze(-1)
            for layer in self.cbmb[m]:
                if self.cfg.grad_ckpt and self.training and torch.is_grad_enabled():
                    u = checkpoint(layer, u, lengths, mask)
                else:
                    u = layer(u, lengths, mask)
            H[m] = u

        if self.rcaf is not None:
            O, H_F = self.rcaf(H, mask)
        else:
            O, H_F = dict(H), None
        O["x"] = sum(O[m] for m in self.mods)                            # element-wise sum
        logits = {m: self.cls[m](O[m]) for m in self.mods + ("x",)}
        if return_features:
            return logits, {"H": H, "H_F": H_F, "O": O}
        return logits

    # ------------------------------------------------------------------ #
    def load_state_dict(self, state_dict, strict: bool = True):
        """Also accepts checkpoints with the legacy module names (lrbm.*, mcaf.*)."""
        def rename(k):
            for old, new in _LEGACY_KEYS:
                if k.startswith(old):
                    return new + k[len(old):]
            return k
        return super().load_state_dict({rename(k): v for k, v in state_dict.items()}, strict=strict)

    @classmethod
    def from_checkpoint(cls, path: str, map_location="cpu", **overrides) -> "DiMMER":
        """Load a checkpoint written by scripts/train.py ({'model': state_dict, 'cfg': dict})."""
        ck = torch.load(path, map_location=map_location)
        model = cls(DiMMERConfig.from_dict({**ck["cfg"], **overrides}))
        model.load_state_dict(ck["model"])
        return model

    def branch_parameters(self) -> dict:
        """Parameter groups of the branch-wise optimizers: text / audio / visual branches and the shared fusion
        part (RCAF, fused classifier, speaker embedding)."""
        groups = {"t": [], "a": [], "v": [], "fusion": []}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            parts = name.split(".")
            if parts[0] in ("in_norm", "proj", "cbmb", "cls") and parts[1] in self.mods:
                groups[parts[1]].append(p)
            else:
                groups["fusion"].append(p)
        return groups
