"""Branch-wise optimizers (Sec. 4.2): 3 Adam for t/a/v branches + 1 Adam for fusion,
each with its own LR scheduler."""
from __future__ import annotations

import torch


class MultiOptimizer:
    def __init__(self, model, lr: float, lrs: dict | None = None, weight_decay: float = 0.0,
                 scheduler: str = "none", epochs: int = 50, mode: str = "independent"):
        """mode: 'independent' (4 optimizers, paper default), 'hybrid' (2: unimodal / fusion),
        'shared' (1) -> the three settings ablated in Table 6."""
        lrs = lrs or {}
        groups = model.branch_parameters()
        if mode == "hybrid":
            groups = {"uni": groups["t"] + groups["a"] + groups["v"], "fusion": groups["fusion"]}
        elif mode == "shared":
            groups = {"all": [p for g in groups.values() for p in g]}
        self.groups = groups
        self.opts = {
            g: torch.optim.Adam(ps, lr=lrs.get(g, lr), weight_decay=weight_decay)
            for g, ps in groups.items() if ps
        }
        self.scheds = {}
        for g, o in self.opts.items():
            if scheduler == "cosine":
                self.scheds[g] = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=epochs)
            elif scheduler == "step":
                self.scheds[g] = torch.optim.lr_scheduler.StepLR(o, step_size=max(1, epochs // 3), gamma=0.5)

    def zero_grad(self):
        for o in self.opts.values():
            o.zero_grad(set_to_none=True)

    def step(self):
        for o in self.opts.values():
            o.step()

    def epoch_end(self):
        for s in self.scheds.values():
            s.step()

    @torch.no_grad()
    def grad_norms(self) -> dict:
        """Per-branch gradient L2 norm (to reproduce Fig. 2)."""
        out = {}
        for g, ps in self.groups.items():
            sq = [p.grad.pow(2).sum() for p in ps if p.grad is not None]
            out[g] = torch.sqrt(torch.stack(sq).sum()).item() if sq else 0.0
        return out

    def state_dict(self):
        return {g: o.state_dict() for g, o in self.opts.items()}

    def load_state_dict(self, sd):
        for g, o in self.opts.items():
            o.load_state_dict(sd[g])
