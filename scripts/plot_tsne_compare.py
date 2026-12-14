"""t-SNE of the test utterances: baselines next to DiMMER, one figure with a shared legend.

Each panel embeds the input of the model's final emotion classifier (DiMMER: O_x), with the same t-SNE settings
for all models.
  IEMOCAP  baselines from weights/ (plot_tsne_baselines.py)
  MELD     baselines from results/tsne/meld_<model>.npz (extract_meld_baselines.py)

  python scripts/plot_tsne_compare.py --dataset iemocap --dimmer_run runs/<iemocap run>
      -> figures/IEMOCAP_tsne_compare{,_row}.{pdf,png}
  python scripts/plot_tsne_compare.py --dataset meld --dimmer_run runs/<meld run>
      -> figures/MELD_tsne_compare{,_row}.{pdf,png}
  --single: one figure per model instead (same t-SNE layout as the panels)
            -> figures/<DATASET>_tsne_{corect,m3net,digemo}.{pdf,png} and figures/<DATASET>_tsne.{pdf,png} (DiMMER)
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_tsne  # noqa: E402
import plot_tsne_baselines  # noqa: E402

PANELS = [("corect", "CORECT"), ("m3net", "M3NET"), ("digemo", "DiGemo"), ("dimmer", "DiMMER (Ours)")]
COLORS = plot_tsne.COLORS
DATASETS = {
    "iemocap": dict(names=plot_tsne_baselines.NAMES),
    "meld": dict(names=["Neutral", "Surprise", "Fear", "Sadness", "Joy", "Disgust", "Anger"]),
}


def draw(xys, names, out, layout):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 11, "pdf.fonttype": 42, "ps.fonttype": 42})
    rows, cols, size = (2, 2, (7.0, 7.6)) if layout == "grid" else (1, 4, (14.0, 4.1))
    fig, axes = plt.subplots(rows, cols, figsize=size)
    for k, (ax, (key, title)) in enumerate(zip(axes.flat, PANELS)):
        xy, y = xys[key]
        for c in np.argsort(np.bincount(y))[::-1]:          # largest class first, small classes on top
            m = y == c
            ax.scatter(xy[m, 0], xy[m, 1], s=4, color=COLORS[c], alpha=0.75, linewidths=0, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.8)
        ax.set_xlabel(title if layout == "row" else f"({'abcd'[k]}) {title}", fontsize=14, labelpad=6,
                      fontweight="bold" if key == "dimmer" else "normal")
    handles = [Line2D([], [], ls="", marker="o", ms=8, color=COLORS[c], alpha=0.85) for c in range(len(names))]
    ncol = len(names) if layout == "row" or len(names) <= 6 else 4
    fig.legend(handles, names, loc="lower center", ncol=ncol, frameon=False, fontsize=13,
               handletextpad=0.1, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, (0.06 if ncol == len(names) else 0.1) if layout == "grid" else 0.1, 1, 1), w_pad=0.8, h_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", f"{out}.pdf", f"{out}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="iemocap")
    ap.add_argument("--dimmer_run", required=True, help="run directory of scripts/train.py (config.json + best.pt)")
    ap.add_argument("--meld_dir", default="results/tsne", help="MELD: meld_<model>.npz of extract_meld_baselines.py")
    ap.add_argument("--out", default=None, help="default: figures/<DATASET>_tsne_compare")
    ap.add_argument("--perplexity", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single", action="store_true", help="one figure per model instead of the comparison")
    args = ap.parse_args()
    cfg = DATASETS[args.dataset]
    out = args.out or f"figures/{args.dataset.upper()}_tsne_compare"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = {}
    for key, _ in PANELS:
        if key == "dimmer":
            z, _, y, _ = plot_tsne.extract(args.dimmer_run, dev)
        elif args.dataset == "iemocap":
            z, y = plot_tsne_baselines.extract(key, dev)
        else:
            d = np.load(os.path.join(args.meld_dir, f"meld_{key}.npz"))
            z, y = d["z"], d["y"]
        feats[key] = (z, y)
    if args.single:
        for key, (z, y) in feats.items():
            name = f"figures/{args.dataset.upper()}_tsne" + ("" if key == "dimmer" else f"_{key}")
            plot_tsne.plot(z, y, cfg["names"], name, args.perplexity, args.seed)
        return
    xys = {k: (TSNE(n_components=2, perplexity=args.perplexity, init="pca", learning_rate="auto",
                    random_state=args.seed, n_iter=1000).fit_transform(z), y) for k, (z, y) in feats.items()}
    draw(xys, cfg["names"], out, "grid")
    draw(xys, cfg["names"], out + "_row", "row")


if __name__ == "__main__":
    main()
