"""t-SNE of the IEMOCAP test utterances for the baseline checkpoints in weights/ (CORECT, M3NET, DiGemo).

The representation is the input of each model's final emotion classifier (captured with a forward hook), the
same position as O_x for DiMMER in scripts/plot_tsne.py:
  M3NET   input of the last linear layer that outputs the 6 classes (smax_fc, or hidfc after smax_fc)
  DiGemo  input of fusion_cls_layer (the fused feature)
  CORECT  input of clf.lin2 (hidden layer of its classifier), with its training batch size as for its accuracy
Models, test data and forward passes come from scripts/infer_jetson.py.

  python scripts/plot_tsne_baselines.py --models corect,m3net,digemo --out_dir figures
  -> figures/IEMOCAP_tsne_{corect,m3net,digemo}.{pdf,png}
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_jetson import BUILDERS  # noqa: E402
from plot_tsne import plot  # noqa: E402

NAMES = ["Happy", "Sad", "Neutral", "Angry", "Excited", "Frustrated"]   # label ids 0-5 of all IEMOCAP pickles
N_CLASSES = len(NAMES)


def head_module(name, model):
    if name == "digemo":
        return model.fusion_cls_layer
    if name == "corect":
        return model.clf.lin2
    if name == "m3net":   # hyper graph: smax_fc -> classes; otherwise hidfc(smax_fc(.)) -> classes
        return model.smax_fc if model.smax_fc.out_features == N_CLASSES else model.hidfc
    raise ValueError(name)


@torch.no_grad()
def extract(name, dev):
    # M3NET and DiGemo both ship a top-level "model" module: drop the previous baseline's modules first
    base = os.path.join(os.path.dirname(HERE), "baselines")
    for k in [k for k, m in sys.modules.items() if (getattr(m, "__file__", None) or "").startswith(base)]:
        del sys.modules[k]
    sys.path[:] = [p for p in sys.path if not p.startswith(base)]
    model, batches, forward, acc_batches, _ = BUILDERS[name](torch, dev)
    model.to(dev).eval()
    feats = []
    hook = head_module(name, model).register_forward_hook(lambda m, inp, out: feats.append(inp[0].detach()))
    Z, Y, P = [], [], []
    for b in acc_batches or batches:
        feats.clear()
        pred, gold = forward(model, b)
        assert len(feats) == 1, f"{name}: classifier called {len(feats)} times"
        z = feats[0].reshape(-1, feats[0].shape[-1])
        assert len(z) == len(gold), f"{name}: {len(z)} features for {len(gold)} labels"
        Z.append(z.cpu()); Y.append(gold.cpu()); P.append(pred.cpu())
    hook.remove()
    z, y, p = torch.cat(Z).float().numpy(), torch.cat(Y).numpy(), torch.cat(P).numpy()
    print(f"{name}: {len(y)} test utterances, feature dim {z.shape[1]}, WA {100 * (y == p).mean():.2f}, "
          f"WF1 {100 * f1_score(y, p, average='weighted'):.2f}")
    return z, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="corect,m3net,digemo")
    ap.add_argument("--out_dir", default="figures")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--perplexity", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device(args.device)
    for name in args.models.split(","):
        z, y = extract(name, dev)
        plot(z, y, NAMES, os.path.join(args.out_dir, f"IEMOCAP_tsne_{name}"), args.perplexity, args.seed)


if __name__ == "__main__":
    main()
