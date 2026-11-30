from .model import DiMMER, DiMMERConfig, MODALITIES
from .losses import dimmer_loss
from .optim import MultiOptimizer

# Table 2 of the paper (+ feature sizes for BERT-base / Wav2Vec2-base / CLIP ViT-B/32)
PRESETS = {
    "iemocap": dict(model=dict(n_classes=6, n_speakers=2, dropout=0.5),
                    train=dict(batch_size=16, lr=1e-4, tau=1.0, lambdas=(0.25, 0.5))),  # paper: 1,1
    "meld": dict(model=dict(n_classes=7, dropout=0.4),
                 train=dict(batch_size=8, lr=5e-6, tau=10.0, lambdas=(0.25, 0.5))),  # lambdas: IEMOCAP ablation
}

__all__ = ["DiMMER", "DiMMERConfig", "MODALITIES", "dimmer_loss", "MultiOptimizer", "PRESETS"]
