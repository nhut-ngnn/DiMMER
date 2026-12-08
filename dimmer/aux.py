"""Auxiliary objectives from labels that come with the datasets (branch linh_dev), on the fused states O_x.

Affect multi-task (L_aff):
  IEMOCAP  v_hat_i = W_vad O_x,i in R^3 (valence, arousal, dominance, rescaled (v - 3) / 2),
           L_aff = 1 - 1/3 sum_d CCC(v_hat_d, v_d),
           CCC(a, b) = 2 cov(a, b) / (var(a) + var(b) + (mean(a) - mean(b))^2)   (concordance correlation)
  MELD     L_aff = CE(W_sent O_x,i, sentiment_i)   (negative / neutral / positive)
Emotion shift (L_shift): for consecutive labelled utterances (t-1, t) of a dialogue,
           p_t = sigmoid(w^T [h_t * h_{t-1} ; |h_t - h_{t-1}|] + b),  L_shift = BCE(p_t, 1[y_t != y_{t-1}])
Total:     L = L_DiMMER (+ lambda L_crf) + gamma_a L_aff + gamma_s L_shift
The categorical emotion is still predicted by the fused head alone; the auxiliary heads only shape O_x.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AuxHeads(nn.Module):
    def __init__(self, d: int, vad: bool, sent: bool, shift: bool, dropout: float):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.vad = nn.Linear(d, 3) if vad else None
        self.sent = nn.Linear(d, 3) if sent else None
        self.shift = nn.Sequential(nn.Linear(2 * d, d // 4), nn.GELU(), nn.Linear(d // 4, 1)) if shift else None

    def forward(self, h: torch.Tensor) -> dict:
        h = self.drop(h)
        out = {}
        if self.vad is not None:
            out["aux_vad"] = self.vad(h)
        if self.sent is not None:
            out["aux_sent"] = self.sent(h)
        if self.shift is not None:
            prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
            out["aux_shift"] = self.shift(torch.cat([h * prev, (h - prev).abs()], -1)).squeeze(-1)
        return out


def ccc_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    ok = valid & ~torch.isnan(target).any(-1)
    if ok.sum() < 2:
        return pred.sum() * 0
    p, t = pred[ok].float(), target[ok].float()
    pm, tm = p.mean(0), t.mean(0)
    cov = ((p - pm) * (t - tm)).mean(0)
    ccc = 2 * cov / (p.var(0, unbiased=False) + t.var(0, unbiased=False) + (pm - tm) ** 2 + 1e-8)
    return 1 - ccc.mean()


def aux_losses(out: dict, b: dict) -> dict:
    mask = b["mask"].bool()
    losses = {}
    if "aux_vad" in out and "vad" in b:
        losses["aff"] = ccc_loss(out["aux_vad"], b["vad"], mask)
    if "aux_sent" in out and "sent" in b:
        ok = mask & (b["sent"] >= 0)
        losses["aff"] = F.cross_entropy(out["aux_sent"][ok], b["sent"][ok]) if ok.any() else out["aux_sent"].sum() * 0
    if "aux_shift" in out:
        y = b["labels"]
        ok = mask & (y >= 0)
        pair = torch.zeros_like(ok)
        pair[:, 1:] = ok[:, 1:] & ok[:, :-1]
        tgt = torch.zeros_like(y, dtype=torch.float)
        tgt[:, 1:] = (y[:, 1:] != y[:, :-1]).float()
        losses["shift"] = (F.binary_cross_entropy_with_logits(out["aux_shift"][pair], tgt[pair])
                           if pair.any() else out["aux_shift"].sum() * 0)
    return losses
