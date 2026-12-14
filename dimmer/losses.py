"""Training objective of DiMMER: fused CE + unimodal CE + mutual collaborative KL."""
from __future__ import annotations

import torch.nn.functional as F

UNI = ("t", "a", "v")


def dimmer_loss(logits: dict, labels, mask, tau: float = 1.0, lambdas=(0.25, 0.5), detach_teacher: bool = False):
    """
    L = CE(Y_x) + lambda1 * sum_m CE(Y_m) + lambda2 * sum_m L_m^KL,    m in {t, a, v}

    L_m^KL = mean_{k != m, k in {t, a, v, x}} KL(P_m^tau || P_k^tau)

    The KL terms are symmetric among t / a / v (each pair appears in both directions) and pull each unimodal head
    towards the fused head x. detach_teacher=True stops the gradient through P_k (ablation); by default every pair
    exchanges gradients both ways.

    logits: {'t','a','v','x'} -> (B, L, C) (a subset of t / a / v for the modality ablation)
    labels: (B, L), -1 = no label;  mask: (B, L) bool
    returns (total loss, dict of the individual terms as floats)
    """
    valid = mask.bool() & (labels >= 0)
    y = labels[valid]
    uni = tuple(m for m in UNI if m in logits)
    heads = uni + ("x",)
    z = {m: logits[m][valid] for m in heads}

    l_task = F.cross_entropy(z["x"], y)
    l_ce = {m: F.cross_entropy(z[m], y) for m in uni}

    logp = {m: F.log_softmax(z[m] / tau, dim=-1) for m in heads}

    def kl(s: str, t: str):
        ls, lt = logp[s], (logp[t].detach() if detach_teacher else logp[t])
        return (ls.exp() * (ls - lt)).sum(-1).mean()

    l_kl = {m: sum(kl(m, k) for k in heads if k != m) / (len(heads) - 1) for m in uni}

    lam1, lam2 = lambdas
    total = l_task + lam1 * sum(l_ce.values()) + lam2 * sum(l_kl.values())
    parts = {"task": l_task.item()}
    parts.update({f"ce_{m}": v.item() for m, v in l_ce.items()})
    parts.update({f"kl_{m}": v.item() for m, v in l_kl.items()})
    return total, parts
