"""t-SNE of the test utterances of a trained DiMMER run (best.pt of scripts/train.py).

Two spaces:
  fused  the fused representation O_x = O_t + O_a + O_v (Eq. 15), i.e. the input of the final classifier
  input  the input features [z(x_t); z(x_a); z(x_v)] (each modality z-scored), for a before/after comparison

  python scripts/plot_tsne.py --run runs/seeds_42_65_128_258_1025/iemocap_s65_seed65_20261115-161858 \
      --out figures/IEMOCAP_tsne
  -> figures/IEMOCAP_tsne.{pdf,png} (fused) and figures/IEMOCAP_tsne_input.{pdf,png} (with --space both)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import f1_score, silhouette_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dimmer import DiMMER, DiMMERConfig  # noqa: E402
from dimmer.data import DialogueDataset, collate, load_features, loso_ids, split_ids  # noqa: E402

NAMES = {"hap": "Happy", "sad": "Sad", "neu": "Neutral", "ang": "Angry", "exc": "Excited", "fru": "Frustrated"}
COLORS = ["#2a78d6", "#d98a2b", "#3a9a5b", "#c8423b", "#8e5bb5", "#8c6d4f", "#d4699f"]   # one per class


@torch.no_grad()
def extract(run, dev):
    """Test-set fused features, input features, labels and predictions of the run's best checkpoint."""
    conf = json.load(open(os.path.join(run, "config.json")))
    a = conf["args"]
    data = load_features(a["data"])
    if a["dataset"] == "iemocap" and a.get("loso_session", 5) > 0:
        _, _, test_ids = loso_ids(data["dialogues"], a["loso_session"], a["valid_ratio"], a["split_seed"])
    else:
        _, _, test_ids = split_ids(data, a["valid_ratio"], a["split_seed"])
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu")
    model = DiMMER(DiMMERConfig(**ck["cfg"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    dl = DataLoader(DialogueDataset(data, test_ids), batch_size=8, shuffle=False, collate_fn=collate)
    Z, X, Y, P = [], {m: [] for m in "tav"}, [], []
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        logits, hid = model({m: b[m] for m in "tav"}, b["speakers"], b["mask"], return_features=True)
        valid = b["mask"] & (b["labels"] >= 0)
        Z.append(hid["O"]["x"][valid].cpu())
        for m in "tav":
            X[m].append(b[m][valid].cpu())
        Y.append(b["labels"][valid].cpu())
        P.append(logits["x"].argmax(-1)[valid].cpu())
    zs = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)  # noqa: E731
    inp = torch.cat([zs(torch.cat(X[m])) for m in "tav"], -1).numpy()
    y, p = torch.cat(Y).numpy(), torch.cat(P).numpy()
    names = [NAMES.get(n, n.capitalize()) for n in data["label_names"]]
    print(f"{run}: {len(y)} test utterances, WA {100 * (y == p).mean():.2f}, "
          f"WF1 {100 * f1_score(y, p, average='weighted'):.2f}")
    return torch.cat(Z).numpy(), inp, y, names


def plot(emb, y, names, out, perplexity, seed):
    xy = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=seed,
              n_iter=1000).fit_transform(emb)
    print(f"  {os.path.basename(out)}: silhouette (2-D t-SNE, true labels) = {silhouette_score(xy, y):.3f}")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 11, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    order = np.argsort(np.bincount(y))[::-1]          # largest class first, so small classes stay visible on top
    for c in order:
        k = y == c
        ax.scatter(xy[k, 0], xy[k, 1], s=6, color=COLORS[c % len(COLORS)], alpha=0.75, linewidths=0,
                   label=names[c], rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    h, l = ax.get_legend_handles_labels()
    idx = sorted(range(len(l)), key=lambda i: names.index(l[i]))   # legend in the dataset's class order
    ncol = 3 if len(names) <= 6 else 4
    ax.legend([h[i] for i in idx], [l[i] for i in idx], loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=ncol, frameon=False, fontsize=13, markerscale=3.5, handletextpad=0.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.16)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for ext, dpi in (("pdf", 600), ("png", 600)):
        fig.savefig(f"{out}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("  saved", f"{out}.pdf", f"{out}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory with config.json and best.pt")
    ap.add_argument("--out", required=True, help="path without extension")
    ap.add_argument("--space", choices=["fused", "input", "both"], default="both")
    ap.add_argument("--perplexity", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z, inp, y, names = extract(args.run, dev)
    if args.space in ("fused", "both"):
        plot(z, y, names, args.out, args.perplexity, args.seed)
    if args.space in ("input", "both"):
        plot(inp, y, names, args.out + "_input", args.perplexity, args.seed)


if __name__ == "__main__":
    main()
