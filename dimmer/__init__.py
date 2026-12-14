from .losses import dimmer_loss
from .model import MODALITIES, DiMMER, DiMMERConfig
from .optim import MultiOptimizer

# dataset-specific settings of the reported results
PRESETS = {
    "iemocap": dict(model=dict(n_classes=6, n_speakers=2, dropout=0.5),
                    train=dict(batch_size=8, lr=1e-4, tau=1.0, lambdas=(0.25, 0.5))),
    "meld": dict(model=dict(n_classes=7, dropout=0.4),
                 train=dict(batch_size=8, lr=5e-6, tau=10.0, lambdas=(0.25, 0.5))),
}

__all__ = ["DiMMER", "DiMMERConfig", "MODALITIES", "dimmer_loss", "MultiOptimizer", "PRESETS"]
