"""Radar chart of the per-class F1 of DiMMER and the baselines on IEMOCAP (6 classes) or MELD (7 classes).

Scores are the reported per-class F1 / WA / WF1 of each model (edit DATASETS to change them); the first model is
DiMMER, drawn on top in blue with a light fill.

  python scripts/plot_radar.py --dataset iemocap      -> figures/IEMOCAP_radar.{pdf,png}
  python scripts/plot_radar.py --dataset meld         -> figures/MELD_radar.{pdf,png}
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# classes, {model: (per-class F1 in class order, WA, WF1)}, radial range (rmin, rmax, tick step)
DATASETS = {
    "iemocap": dict(
        classes=["Happy", "Sad", "Neutral", "Angry", "Excited", "Frustrated"],
        results={
            "DiMMER (Ours)": ([50.75, 84.97, 73.80, 64.72, 71.55, 70.87], 71.39, 71.40),
            "CORECT": ([56.83, 80.04, 65.96, 65.28, 69.20, 61.63], 66.08, 66.08),
            "M3NET": ([52.92, 80.41, 68.94, 64.09, 77.03, 60.89], 69.01, 68.85),
            "DiGemo": ([51.96, 78.77, 68.19, 67.52, 75.76, 68.15], 69.50, 69.66),
        },
        range=(40, 90, 10)),
    "meld": dict(
        classes=["Neutral", "Surprise", "Fear", "Sadness", "Joy", "Disgust", "Anger"],
        results={
            "DiMMER (Ours)": ([80.49, 57.99, 23.91, 44.07, 65.29, 21.28, 56.92], 68.05, 67.18),
            "CORECT": ([78.72, 56.85, 29.09, 36.84, 63.31, 33.33, 52.41], 66.08, 65.41),
            "M3NET": ([79.40, 59.42, 14.93, 36.54, 63.41, 27.66, 53.60], 67.16, 65.38),
            "DiGemo": ([79.71, 56.96, 18.92, 42.14, 62.84, 26.53, 52.24], 66.55, 65.49),
        },
        range=(0, 90, 15)),
}
COLORS = ["#2a78d6", "#d98a2b", "#3a9a5b", "#8e5bb5"]
STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="iemocap")
    ap.add_argument("--out", default=None, help="path without extension (default figures/<DATASET>_radar)")
    ap.add_argument("--rmin", type=float, default=None)
    ap.add_argument("--rmax", type=float, default=None)
    ap.add_argument("--rstep", type=float, default=None)
    args = ap.parse_args()
    cfg = DATASETS[args.dataset]
    classes, results = cfg["classes"], cfg["results"]
    rmin, rmax, rstep = (v if a is None else a for v, a in zip(cfg["range"], (args.rmin, args.rmax, args.rstep)))
    out = args.out or f"figures/{args.dataset.upper()}_radar"

    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 11, "pdf.fonttype": 42, "ps.fonttype": 42})
    n = len(classes)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    fig, ax = plt.subplots(figsize=(4.6, 4.6), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)        # first class at the top, clockwise
    ax.set_theta_direction(-1)

    for i, (name, (f1, _, _)) in reversed(list(enumerate(results.items()))):   # DiMMER drawn last (on top)
        vals = f1 + f1[:1]
        c, main = COLORS[i % len(COLORS)], i == 0
        ax.plot(ang + ang[:1], vals, color=c, ls=STYLES[i % len(STYLES)], lw=1.8 if main else 1.2,
                marker=MARKERS[i % len(MARKERS)], ms=4.5 if main else 3.5, label=name, zorder=3 if main else 2)
        if main:
            ax.fill(ang + ang[:1], vals, color=c, alpha=0.10, zorder=1)

    ax.set_xticks(ang)
    ax.set_xticklabels(classes, fontsize=15)
    ax.tick_params(axis="x", pad=12)
    ax.set_ylim(rmin, rmax)
    ticks = np.arange(rmin + rstep, rmax + 1e-6, rstep)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks], fontsize=10, color="0.4")
    ax.set_rlabel_position(360 / n / 2)   # radial labels between the first two class axes
    ax.grid(color="0.8", lw=0.6)
    ax.spines["polar"].set_color("0.6")
    h, l = ax.get_legend_handles_labels()   # drawn in reverse order: put DiMMER first
    h, l = h[::-1], l[::-1]
    h, l = [h[0], h[2], h[1], h[3]], [l[0], l[2], l[1], l[3]]   # 2x2, column-major -> rows: DiMMER CORECT / M3NET DiGemo
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.15 if n % 2 == 0 else -0.08), ncol=2,
              frameon=False, fontsize=13, handlelength=2.2, columnspacing=1.2, handletextpad=0.4, labelspacing=0.3)
    fig.subplots_adjust(left=0.12, right=0.88, top=0.88, bottom=0.12)   # fixed polar size; bbox_inches adds labels
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for ext, dpi in (("pdf", None), ("png", 600)):
        fig.savefig(f"{out}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    print("saved", f"{out}.pdf", f"{out}.png")


if __name__ == "__main__":
    main()
