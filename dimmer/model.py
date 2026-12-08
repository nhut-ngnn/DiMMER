"""DiMMER model (operates on utterance-level features of a dialogue)."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .graph import MultimodalGraph
from .crf import SpeakerCRF
from .views import MultiViewText
from .aux import AuxHeads
from .modules import LRBM, MCAF, Classifier, SinusoidalPE

MODALITIES = ("t", "a", "v")


@dataclass
class DiMMERConfig:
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
    # how O_x is formed from the O_m (branch linh_dev):
    #   'sum'       Eq. (15), the paper: O_x = sum_m O_m
    #   'gated'     per-utterance modality gate: O_x = M * sum_m g_m O_m, g = softmax(gate([O_t; O_a; O_v]))
    #   'gated_moe' 'gated' + a second per-utterance gate over the logits of the four heads (x, t, a, v):
    #               z_x = sum_k b_k z_k, so the output can fall back on the best single modality per utterance
    # The last gate layers start at zero: 'gated' starts exactly as 'sum'; 'gated_moe' starts as the mean of the heads.
    fusion: str = "sum"
    gate_hidden: int = 256
    # multimodal relational dialogue graph after CORECT (dimmer/graph.py; branch linh_dev):
    #   'none' off; 'pre' H_m <- Graph(H)_m before MCAF (feeds the fusion and the unimodal heads);
    #   'post' parallel branch: O_x <- O_x + sum_m Graph(H)_m
    graph: str = "none"
    graph_wp: int = 11
    graph_wf: int = 5
    graph_speaker: bool = False
    graph_dropout: float | None = None   # None -> dropout
    graph_edge_drop: float = 0.0         # DropEdge probability (training only)
    text_views: int = 1                  # > 1: text = V concatenated encoder views, gated mix (dimmer/views.py)
    view_drop: float = 0.0               # training: probability of dropping each text view
    aux_vad: bool = False                # auxiliary heads on O_x (dimmer/aux.py): VAD regression (IEMOCAP)
    aux_sent: bool = False               # sentiment (MELD)
    aux_shift: bool = False              # emotion shift between consecutive utterances
    crf_dyn: bool = False                # content-dependent CRF transitions (dimmer/crf.py)
    crf: bool = False                    # speaker-aware linear-chain CRF on the fused head (dimmer/crf.py)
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


class DiMMER(nn.Module):
    def __init__(self, cfg: DiMMERConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        in_dims = {"t": cfg.d_text, "a": cfg.d_audio, "v": cfg.d_visual}
        self.mods = tuple(m for m in MODALITIES if m in cfg.modalities)
        assert self.mods, cfg.modalities

        # Eq. (1): dimensionality alignment
        views = cfg.text_views > 1 and "t" in self.mods
        direct = tuple(m for m in self.mods if not (views and m == "t"))
        self.in_norm = nn.ModuleDict({
            m: nn.LayerNorm(in_dims[m]) if cfg.input_norm else nn.Identity() for m in direct
        })
        self.proj = nn.ModuleDict({
            m: nn.Conv1d(in_dims[m], d, cfg.proj_kernel, padding=cfg.proj_kernel // 2)
            for m in direct
        })
        self.text_views = MultiViewText(cfg.d_text, cfg.text_views, d, cfg.view_drop) if views else None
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
        assert cfg.graph in ("none", "pre", "post"), cfg.graph
        self.graph = (MultimodalGraph(d, len(self.mods), cfg.graph_wp, cfg.graph_wf, cfg.graph_speaker, cfg.n_heads,
                                      cfg.dropout if cfg.graph_dropout is None else cfg.graph_dropout,
                                      cfg.graph_edge_drop) if cfg.graph != "none" else None)
        # Sec 3.3.2: modality fusion
        attn_dropout = cfg.dropout if cfg.attn_dropout is None else cfg.attn_dropout
        self.mcaf = MCAF(d, cfg.n_heads, attn_dropout, self.mods, cfg.mcaf_residual) if cfg.use_mcaf else None
        # Sec 3.4 / 3.5: classifiers for t, a, v and fused x
        self.cls = nn.ModuleDict({m: Classifier(d, cfg.n_classes, cfg.dropout)
                                  for m in self.mods + ("x",)})
        # speaker-aware CRF over the fused head (dimmer/crf.py); the logits stay the CRF emissions
        self.crf = (SpeakerCRF(cfg.n_classes, d if cfg.crf_dyn else 0, cfg.dropout) if cfg.crf else None)
        self.aux = (AuxHeads(d, cfg.aux_vad, cfg.aux_sent, cfg.aux_shift, cfg.dropout)
                    if (cfg.aux_vad or cfg.aux_sent or cfg.aux_shift) else None)
        assert cfg.fusion in ("sum", "gated", "gated_moe"), cfg.fusion
        if cfg.fusion != "sum":
            M = len(self.mods)

            def gate(n_out):
                g = nn.Sequential(nn.LayerNorm(M * d), nn.Linear(M * d, cfg.gate_hidden), nn.GELU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(cfg.gate_hidden, n_out))
                nn.init.zeros_(g[-1].weight)
                nn.init.zeros_(g[-1].bias)
                return g

            self.gate = gate(M)
            self.moe_gate = gate(M + 1) if cfg.fusion == "gated_moe" else None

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

        H, gates = {}, {}
        for m in self.mods:
            if m == "t" and self.text_views is not None:
                u, gates["text_views"] = self.text_views(feats[m] * keep[m], self.cfg.input_dropout)
            else:
                x = F.dropout(self.in_norm[m](feats[m] * keep[m]), self.cfg.input_dropout, self.training)
                u = self.proj[m](x.transpose(1, 2)).transpose(1, 2)          # U_m
            u = (u + pos_spk) * mask.unsqueeze(-1)                       # Û_m, Eq. (5)
            for layer in self.lrbm[m]:
                if self.cfg.grad_ckpt and self.training and torch.is_grad_enabled():
                    u = checkpoint(layer, u, lengths, mask)
                else:
                    u = layer(u, lengths, mask)
            H[m] = u                                                     # H_m

        G = None
        if self.graph is not None:
            G = dict(zip(self.mods, self.graph([H[m] for m in self.mods], speakers.clamp(min=0), mask)))
            if self.cfg.graph == "pre":
                H = G
        if self.cfg.use_mcaf:
            O, H_F = self.mcaf(H, mask)
        else:
            O, H_F = dict(H), None
        if self.cfg.fusion == "sum":
            O["x"] = sum(O[m] for m in self.mods)                        # Eq. (15)
        else:
            cat = torch.cat([O[m] for m in self.mods], -1)               # (B, L, M*d)
            g = self.gate(cat).softmax(-1)                               # (B, L, M) modality weights
            O["x"] = len(self.mods) * sum(g[..., i:i + 1] * O[m] for i, m in enumerate(self.mods))
            gates["modality"] = g
        if self.cfg.graph == "post":
            O["x"] = O["x"] + sum(G[m] for m in self.mods)
        logits = {m: self.cls[m](O[m]) for m in self.mods + ("x",)}
        if self.cfg.fusion == "gated_moe":
            b = self.moe_gate(cat).softmax(-1)                           # (B, L, M+1) weights of heads x, t, a, v
            heads = ("x",) + self.mods
            logits["x"] = sum(b[..., i:i + 1] * logits[h] for i, h in enumerate(heads))
            gates["heads"] = b
        if self.aux is not None:
            logits.update(self.aux(O["x"]))
        if self.crf is not None and self.crf.dyn is not None:
            logits["crf_h"] = O["x"]                                     # input of the dynamic CRF transitions
        if return_features:
            return logits, {"H": H, "H_F": H_F, "O": O, "gates": gates}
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
            elif parts[0] == "text_views":
                groups["t"].append(p)
            elif parts[0] == "crf":
                groups.setdefault("crf", []).append(p)
            else:  # mcaf.*, cls.x.*, spk.*
                groups["fusion"].append(p)
        return groups
