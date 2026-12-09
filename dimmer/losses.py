"""Training objective of DiMMER (collaborative learning of BiSSM-CL, Sec. 3.4-3.5, Eq. 17-25)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

UNI = ("t", "a", "v")
ALL = ("t", "a", "v", "x")


def dimmer_loss(
    logits: dict,
    labels: torch.Tensor,
    mask: torch.Tensor,
    tau: float = 1.0,
    lambdas=(1.0, 1.0),
    kl_direction: str = "paper",
    detach_teacher: bool = False,
    tau_sq: bool = False,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    logit_adjust: torch.Tensor | None = None,
    kl_mode: str = "mutual",
    task_loss: str = "ce",
    gce_q: float = 0.7,
    sce_ab=(1.0, 1.0),
    soft_f1: float = 0.0,
):
    """
    L = L_task + lambda1 * sum_m L_m^ce + lambda2 * sum_m L_m^cl    (Eq. 25)

    lambdas = (lambda1, lambda2): weights of the unimodal CE terms and of the collaborative KL terms; the fused
    CE term L_task has weight 1.

    L_m^cl = 1/3 * sum_{k != m, k in {t,a,v,x}} KL(P_m || P_k)  (Eq. 21-24)

    kl_direction:
      'paper' -> KL(P_student || P_teacher) = sum p_m log(p_m/p_k), exactly Eq. (21)
      'kd'    -> KL(P_teacher || P_student), the usual Hinton-KD direction
    detach_teacher: stop gradients through the teacher distribution (standard in
      mutual learning; the paper does not say). Default False: every pair exchanges
      gradients both ways, so the fused head x is also pulled towards t / a / v
      (IEMOCAP, 8 paired seeds: valid higher in 7/8, test WF1 70.15 +- 0.41 vs 69.51 +- 1.05).
    tau_sq: multiply KL by tau^2 (Hinton scaling; not mentioned in the paper).
    logit_adjust: (C,) tensor tau_la * log(prior) added to the logits inside the CE terms only (logit-adjusted
      loss, Menon et al. 2021); inference uses the raw logits, which shifts decisions towards rare classes
      (IEMOCAP happy, MELD fear / disgust).
    task_loss: classification loss of every head (noise-robust losses for MELD's noisy labels):
      'ce'  -> cross-entropy;
      'gce' -> generalized CE (Zhang & Sabuncu 2018), L_q = (1 - p_y^q) / q: q -> 0 gives CE, q = 1 gives MAE
               (bounded, robust to label noise), gradient = p_y^q * grad CE, i.e. confident-wrong samples are
               down-weighted;
      'sce' -> symmetric CE (Wang et al. 2019), alpha CE + beta RCE, RCE = -sum_k p_k log q_k with log 0 := -4
               (= 4 (1 - p_y), an MAE term).
    soft_f1 > 0: adds soft_f1 * (1 - soft weighted F1) on the fused head, with expected counts over the batch
      TP_c = sum_i p_ic y_ic, FP_c = sum_i p_ic (1 - y_ic), FN_c = sum_i (1 - p_ic) y_ic,
      F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c), weights = class frequencies in the batch (the test metric).
    kl_mode: 'mutual' (default, Eq. 18: every unimodal head vs. every other head, gradients both ways unless
      detach_teacher); 'fused_teacher': each unimodal head only distils from the detached fused head, so a weak
      branch (visual, ~35 WF1) can no longer pull the fused prediction towards it.
    """
    valid = mask.bool() & (labels >= 0)
    y = labels[valid]
    uni = tuple(m for m in UNI if m in logits)        # modalities of the model (modality ablation: a subset)
    heads = uni + ("x",)
    z = {m: logits[m][valid] for m in heads}

    la = 0.0 if logit_adjust is None else logit_adjust
    def ce(z_):
        z_ = z_ + la
        if task_loss == "ce":
            return F.cross_entropy(z_, y, weight=class_weights, label_smoothing=label_smoothing)
        p_y = F.softmax(z_.float(), -1).gather(1, y[:, None]).squeeze(1).clamp_min(1e-7)
        if task_loss == "gce":
            return ((1 - p_y.pow(gce_q)) / gce_q).mean()
        if task_loss == "sce":
            a, b = sce_ab
            return a * F.cross_entropy(z_, y, label_smoothing=label_smoothing) + b * (4.0 * (1 - p_y)).mean()
        raise ValueError(task_loss)
    l_task = ce(z["x"])                                                     # Eq. (17)
    l_ce = {m: ce(z[m]) for m in uni}                                       # Eq. (19)

    logp = {m: F.log_softmax(z[m] / tau, dim=-1) for m in heads}            # Eq. (20)

    def kl(s: str, t: str):
        ls = logp[s]
        lt = logp[t].detach() if detach_teacher else logp[t]
        if kl_direction == "paper":
            v = (ls.exp() * (ls - lt)).sum(-1).mean()
        elif kl_direction == "kd":
            v = (lt.exp() * (lt - ls)).sum(-1).mean()
        else:
            raise ValueError(kl_direction)
        return v * (tau ** 2 if tau_sq else 1.0)

    # Eq. (22-24): mean over the other heads (= 1/3 sum with the three modalities)
    if kl_mode == "mutual":
        l_cl = {m: sum(kl(m, k) for k in heads if k != m) / (len(heads) - 1) for m in uni}
    elif kl_mode == "fused_teacher":
        lx = logp["x"].detach()
        l_cl = {}
        for m in uni:
            ls = logp[m]
            v = (lx.exp() * (lx - ls)).sum(-1).mean()       # KL(P_x || P_m), teacher = fused head
            l_cl[m] = v * (tau ** 2 if tau_sq else 1.0)
    else:
        raise ValueError(kl_mode)

    lam1, lam2 = lambdas
    total = l_task + lam1 * sum(l_ce.values()) + lam2 * sum(l_cl.values())
    parts = {"task": l_task.item()}
    if soft_f1 > 0:
        p = F.softmax(z["x"].float(), -1)
        oh = F.one_hot(y, p.shape[1]).float()
        tp = (p * oh).sum(0)
        fp = (p * (1 - oh)).sum(0)
        fn = ((1 - p) * oh).sum(0)
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
        w = oh.sum(0) / oh.sum()
        l_f1 = 1 - (w * f1).sum()
        total = total + soft_f1 * l_f1
        parts["soft_f1"] = l_f1.item()
    parts.update({f"ce_{m}": v.item() for m, v in l_ce.items()})
    parts.update({f"cl_{m}": v.item() for m, v in l_cl.items()})
    return total, parts
