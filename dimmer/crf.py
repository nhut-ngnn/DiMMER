"""Speaker-aware linear-chain CRF over the emotions of a dialogue (branch linh_dev).

Emotions in a conversation are not independent: a speaker tends to keep his emotion (inertia) and the listener tends
to pick it up (contagion). DiMMER's fused head scores every utterance on its own (z_t = logits of O_x); the CRF adds a
transition score that depends on whether consecutive utterances come from the same speaker:

    s(y_1..n | x) = sum_t z_t[y_t] + sum_{t>=2} A^{r_t}[y_{t-1}, y_t],     r_t = 1[spk_t == spk_{t-1}]
    P(y | x)      = exp s(y | x) / Z(x),     Z(x) = sum_y' exp s(y' | x)        (forward algorithm)

A^1 (same speaker, inertia) and A^0 (speaker change, contagion) are C x C matrices, initialised at 0 so the CRF
starts as the independent softmax. Utterances without a label (e.g. IEMOCAP 4-class 'fru') are marginalised:

    L_crf = -log sum_{y consistent with the gold labels} P(y | x) = log Z(x) - log Z_gold(x)

normalised by the number of labelled utterances. Prediction uses the posterior marginals
p(y_t = c | x) = exp(alpha_t[c] + beta_t[c] - log Z) (forward-backward), i.e. the decoding that maximises the
expected number of correct utterances; they are also the probabilities saved for ensembles.
"""
from __future__ import annotations

import torch
import torch.nn as nn

NEG = -1e4


class SpeakerCRF(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.trans = nn.Parameter(torch.zeros(2, n_classes, n_classes))   # [other speaker, same speaker]

    def _transitions(self, speakers: torch.Tensor) -> torch.Tensor:
        """(B, L, C, C): A_t used between t-1 and t (row = y_{t-1}); A_0 unused."""
        same = torch.zeros_like(speakers)
        same[:, 1:] = (speakers[:, 1:] == speakers[:, :-1]).long()
        return self.trans[same]

    @staticmethod
    def _forward(e: torch.Tensor, A: torch.Tensor, mask: torch.Tensor):
        """alphas (B, L, C) and log Z (B,). Padding is at the end: alpha is carried unchanged over it."""
        alpha = e[:, 0]
        out = [alpha]
        for t in range(1, e.shape[1]):
            new = torch.logsumexp(alpha.unsqueeze(-1) + A[:, t], dim=1) + e[:, t]
            alpha = torch.where(mask[:, t, None], new, alpha)
            out.append(alpha)
        return torch.stack(out, 1), torch.logsumexp(alpha, -1)

    def nll(self, logits: torch.Tensor, speakers: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor):
        mask = mask.bool()
        e = logits.float()
        A = self._transitions(speakers)
        known = mask & (labels >= 0)
        if not known.any():
            return e.sum() * 0
        gold = torch.full_like(e, NEG).scatter(-1, labels.clamp(min=0).unsqueeze(-1), 0.0)
        e_gold = torch.where(known.unsqueeze(-1), e + gold, e)
        _, logz = self._forward(e, A, mask)
        _, logz_gold = self._forward(e_gold, A, mask)
        has = mask[:, 0]
        return (logz - logz_gold)[has].sum() / known.sum()

    def marginals(self, logits: torch.Tensor, speakers: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """log p(y_t | x), (B, L, C)."""
        mask = mask.bool()
        e = logits.float()
        A = self._transitions(speakers)
        alphas, logz = self._forward(e, A, mask)
        L = e.shape[1]
        beta = torch.zeros_like(e[:, 0])
        betas = [beta]
        for t in range(L - 2, -1, -1):
            new = torch.logsumexp(A[:, t + 1] + (e[:, t + 1] + beta).unsqueeze(1), dim=2)
            beta = torch.where(mask[:, t + 1, None], new, torch.zeros_like(new))
            betas.append(beta)
        betas = torch.stack(betas[::-1], 1)
        return alphas + betas - logz[:, None, None]
