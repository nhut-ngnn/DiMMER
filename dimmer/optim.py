"""Branch-wise optimizers: one Adam per modality branch (t / a / v) and one for the fusion part, constant lr."""
from __future__ import annotations

import torch


class MultiOptimizer:
    def __init__(self, model, lr: float, lrs: dict | None = None):
        lrs = lrs or {}
        self.groups = {g: ps for g, ps in model.branch_parameters().items() if ps}  # modality ablation: no empty groups
        self.opts = {g: torch.optim.Adam(ps, lr=lrs.get(g, lr)) for g, ps in self.groups.items()}

    def zero_grad(self):
        for o in self.opts.values():
            o.zero_grad(set_to_none=True)

    def step(self):
        for o in self.opts.values():
            o.step()

    @torch.no_grad()
    def grad_norms(self) -> dict:
        """Gradient L2 norm of each branch."""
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
