"""Training-time additions to the DiMMER objective / update (branch linh_dev). All are off by default.

OGM-GE  (Peng et al., CVPR 2022): on-the-fly gradient modulation of the modality branches.
        s_m = sum_i softmax(z_m,i)[y_i] over the batch, rho_m = s_m / mean_{m' != m} s_m',
        k_m = 1 - tanh(alpha * relu(rho_m - 1));  grad(theta_m) <- k_m * grad(theta_m) + N(0, std(grad(theta_m))^2)
        (the noise term only when the branch is slowed down, as in the 'GE' variant).
R-Drop  (Liang et al., NeurIPS 2021): two forward passes (different dropout masks),
        L = (L^1 + L^2) / 2 + alpha * 1/2 [KL(p^1 || p^2) + KL(p^2 || p^1)]  on the fused head.
SupCon  (Khosla et al., NeurIPS 2020; SPCL for ERC): on the L2-normalised fused utterance states h_i of a batch,
        L = - mean_i 1/|P(i)| sum_{p in P(i)} log( exp(h_i.h_p / tau) / sum_{a != i} exp(h_i.h_a / tau) ),
        P(i) = the other utterances of the batch with the label of i.
SAM     (Foret et al., ICLR 2021): min_w max_{||e|| <= rho} L(w + e), e = rho * g / ||g||: gradient of the loss at
        the perturbed weights, applied to the original weights.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def ogm_coefficients(logits: dict, labels: torch.Tensor, mask: torch.Tensor, mods, alpha: float) -> dict:
    ok = mask.bool() & (labels >= 0)
    y = labels[ok]
    s = {m: logits[m][ok].float().softmax(-1).gather(1, y[:, None]).sum().detach() for m in mods}
    out = {}
    for m in mods:
        others = torch.stack([s[o] for o in mods if o != m]).mean()
        rho = s[m] / others.clamp_min(1e-8)
        out[m] = float(1 - torch.tanh(alpha * F.relu(rho - 1)))
    return out


@torch.no_grad()
def ogm_apply(groups: dict, coeffs: dict, noise: bool = True):
    """groups: branch name -> parameters (model.branch_parameters()); coeffs: modality -> k_m."""
    for m, k in coeffs.items():
        if k >= 1.0:
            continue
        for p in groups.get(m, []):
            if p.grad is None:
                continue
            p.grad.mul_(k)
            if noise and p.grad.numel() > 1:
                p.grad.add_(torch.randn_like(p.grad) * p.grad.std())


def rdrop_kl(z1: torch.Tensor, z2: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    ok = mask.bool() & (labels >= 0)
    a, b = z1[ok].float().log_softmax(-1), z2[ok].float().log_softmax(-1)
    return 0.5 * (F.kl_div(a, b, log_target=True, reduction="batchmean") +
                  F.kl_div(b, a, log_target=True, reduction="batchmean"))


def supcon(h: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    ok = mask.bool() & (labels >= 0)
    z = F.normalize(h[ok].float(), dim=-1)
    y = labels[ok]
    n = z.shape[0]
    if n < 2:
        return z.sum() * 0
    sim = z @ z.t() / tau
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, float("-inf"))
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    has = pos.any(1)
    if not has.any():
        return z.sum() * 0
    lp = logp.masked_fill(~pos, 0.0).sum(1) / pos.sum(1).clamp_min(1)
    return -lp[has].mean()


class SAM:
    """Two-step sharpness-aware update around any optimizer: first_step() after the first backward (moves the
    weights to w + e), second_step() after the backward at the perturbed weights (moves them back to w; the caller
    then runs the optimizer step with the gradient taken at w + e)."""

    def __init__(self, params, rho: float = 0.05):
        self.params = [p for p in params if p.requires_grad]
        self.rho = rho
        self.e = {}

    @torch.no_grad()
    def first_step(self):
        gs = [p.grad for p in self.params if p.grad is not None]
        norm = torch.norm(torch.stack([g.norm(2) for g in gs]), 2) + 1e-12
        for p in self.params:
            if p.grad is None:
                continue
            e = p.grad * (self.rho / norm)
            p.add_(e)
            self.e[p] = e

    @torch.no_grad()
    def second_step(self):
        for p, e in self.e.items():
            p.sub_(e)
        self.e = {}
