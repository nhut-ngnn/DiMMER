"""DiMMER-LLM: an open-weight LLM as the fusion learner inside DiMMER (replaces MCAF / Eq. 15).

Per dialogue the LLM reads, for every utterance i,
    '<speaker>: "<transcript>"'  [T_i] [A_i] [V_i]  [EMO]
where [T_i], [A_i], [V_i] are soft tokens projected from DiMMER's modality states H_t, H_a, H_v (Bi-Mamba LRBM
branches, bidirectional dialogue context) and [EMO] is a learned query token. The LLM's last hidden state at [EMO]
is the fused representation of utterance i -> classifier -> logits 'x' (residual mode: added to the logits of
DiMMER's own MCAF fusion). The unimodal heads t / a / v and the DiMMER
loss (CE + unimodal CE + mutual KL) are unchanged; gradients flow from the LLM back into the Mamba branches.
The LLM is causal: [EMO]_i attends to the transcripts of utterances <= i, but the soft tokens already carry the
future context of the bidirectional SSM.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .model import DiMMER


class SoftToken(nn.Module):
    """d_model -> LLM embedding space, RMS-normalised to the scale of the LLM's token embeddings."""

    def __init__(self, d_in: int, d_llm: int, emb_rms: float):
        super().__init__()
        self.lin = nn.Linear(d_in, d_llm)
        self.gain = nn.Parameter(torch.tensor(float(emb_rms)))

    def forward(self, x):
        y = self.lin(x)
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * self.gain


class DiMMERLLM(nn.Module):
    def __init__(self, dimmer: DiMMER, llm: nn.Module, tokenizer, label_names, max_utt_tokens: int = 64,
                 residual: bool = False):
        """residual=False: the LLM is the fusion (DiMMER built without MCAF).
        residual=True : DiMMER keeps its own fusion and the LLM adds a correction, x = x_DiMMER + head(LLM); the
                        head's last layer starts at zero, so training starts from the plain DiMMER model."""
        super().__init__()
        self.residual = residual
        self.dimmer = dimmer
        self.llm = llm          # a (peft-wrapped) decoder returning last_hidden_state
        self.tok = tokenizer
        self.max_utt_tokens = max_utt_tokens
        emb = llm.get_input_embeddings()
        D = emb.weight.shape[1]
        rms = emb.weight.detach().float().pow(2).mean().sqrt().item()
        d = dimmer.cfg.d_model
        self.mods = dimmer.mods
        self.soft = nn.ModuleDict({m: SoftToken(d, D, rms) for m in self.mods})
        self.emo = nn.Parameter(torch.randn(D) * rms)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Dropout(dimmer.cfg.dropout), nn.Linear(D, dimmer.cfg.n_classes))
        if residual:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        self.prefix = ("Emotion recognition in a conversation. Possible emotions: " + ", ".join(label_names) +
                       ". Each utterance is followed by its text, audio and visual embeddings and an emotion slot.\n")

    def _ids(self, s, n=None):
        ids = self.tok(s, add_special_tokens=False)["input_ids"]
        return ids[:n] if n else ids

    def forward(self, feats, speakers, mask, texts, speaker_names):
        """Batch of ONE dialogue. texts / speaker_names: lists of length N (the real utterances)."""
        logits, aux = self.dimmer(feats, speakers, mask, return_features=True)
        H = aux["H"]                       # Bi-Mamba states of each modality
        N = int(mask[0].sum())
        dev = mask.device
        emb = self.llm.get_input_embeddings()
        dt = emb.weight.dtype
        soft = {m: self.soft[m](H[m][0, :N].float()).to(dt) for m in self.mods}   # (N, D)
        pieces, emo_pos, pos = [], [], 0
        pre = torch.tensor(self._ids(self.prefix), device=dev)
        pieces.append(emb(pre)); pos += len(pre)
        for i in range(N):
            ids = torch.tensor(self._ids(f'{speaker_names[i]}: "', None) +
                               self._ids(texts[i], self.max_utt_tokens) + self._ids('"'), device=dev)
            pieces.append(emb(ids)); pos += len(ids)
            for m in self.mods:
                pieces.append(soft[m][i:i + 1]); pos += 1
            pieces.append(self.emo.to(dt).unsqueeze(0)); emo_pos.append(pos); pos += 1
            nl = torch.tensor(self._ids("\n"), device=dev)
            pieces.append(emb(nl)); pos += len(nl)
        x = torch.cat(pieces, 0).unsqueeze(0)                                     # (1, T, D)
        h = self.llm(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], device=dev, dtype=torch.long),
                     use_cache=False).last_hidden_state
        z = self.head(h[0, torch.tensor(emo_pos, device=dev)].float())           # (N, C)
        out = {m: logits[m] for m in self.mods}
        xl = logits["x"].clone() if self.residual else torch.zeros_like(logits["x"])
        xl[0, :N] = xl[0, :N] + z
        out["x"] = xl
        return out


class LLMStacker(nn.Module):
    """Second stage of DiMMER-LLM with cross-fitting: the LLM reads the transcript and DiMMER's beliefs and corrects
    them. Per utterance: '<speaker>: "<transcript>"' [P_x] [P_t] [P_a] [P_v] [EMO], where P_h are soft tokens from
    DiMMER's class probabilities of head h (cross-fitted: out-of-fold for training dialogues). Output logits:
    log P_x + head(h_[EMO]), the head starting at zero (= DiMMER's prediction)."""

    def __init__(self, llm: nn.Module, tokenizer, label_names, n_classes: int, heads=("x", "t", "a", "v"),
                 max_utt_tokens: int = 64, dropout: float = 0.1):
        super().__init__()
        self.llm, self.tok, self.heads, self.max_utt_tokens = llm, tokenizer, heads, max_utt_tokens
        emb = llm.get_input_embeddings()
        D = emb.weight.shape[1]
        rms = emb.weight.detach().float().pow(2).mean().sqrt().item()
        self.soft = nn.ModuleDict({h: SoftToken(n_classes, D, rms) for h in heads})
        self.emo = nn.Parameter(torch.randn(D) * rms)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Dropout(dropout), nn.Linear(D, n_classes))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.prefix = ("Emotion recognition in a conversation. Possible emotions: " + ", ".join(label_names) +
                       ". Each utterance is followed by a multimodal model's beliefs (fused, text, audio, visual) "
                       "and an emotion slot.\n")

    def _ids(self, s, n=None):
        ids = self.tok(s, add_special_tokens=False)["input_ids"]
        return ids[:n] if n else ids

    def forward(self, probs: dict, texts, speaker_names):
        """probs: head -> (N, C) tensor of DiMMER probabilities for one dialogue. Returns (N, C) logits."""
        dev = self.emo.device
        emb = self.llm.get_input_embeddings()
        dt = emb.weight.dtype
        N = probs["x"].shape[0]
        soft = {h: self.soft[h](torch.log(probs[h].float().clamp_min(1e-6))).to(dt) for h in self.heads}
        pieces, emo_pos, pos = [emb(torch.tensor(self._ids(self.prefix), device=dev))], [], 0
        pos = pieces[0].shape[0]
        nl = self._ids("\n")
        for i in range(N):
            ids = torch.tensor(self._ids(f'{speaker_names[i]}: "') + self._ids(texts[i], self.max_utt_tokens) +
                               self._ids('"'), device=dev)
            pieces.append(emb(ids)); pos += len(ids)
            for h in self.heads:
                pieces.append(soft[h][i:i + 1]); pos += 1
            pieces.append(self.emo.to(dt).unsqueeze(0)); emo_pos.append(pos); pos += 1
            pieces.append(emb(torch.tensor(nl, device=dev))); pos += len(nl)
        x = torch.cat(pieces, 0).unsqueeze(0)
        h = self.llm(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], device=dev, dtype=torch.long),
                     use_cache=False).last_hidden_state
        z = self.head(h[0, torch.tensor(emo_pos, device=dev)].float())
        return torch.log(probs["x"].float().clamp_min(1e-6)) + z
