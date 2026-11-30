"""Plot the loss-weight ablation on IEMOCAP (test = session 5), one figure per weight: WA and WF1 against
lambda2 (lambda3 = 0.5) and against lambda3 (lambda2 = 0.25), lambda1 = 1.

lambda2 weights the unimodal CE terms, lambda3 the collaborative KL terms (Eq. 25). The default point
(0.25, 0.5) is the reported run (WA 71.39 / WF1 71.40); the other points are means of 3 seeds (0.75: runs in
runs/abl_lambda/, the rest: the 5x5 grid of the README, "Lưới γ").

  python scripts/plot_lambda_ablation.py --out_dir figures
  -> figures/IEMOCAP_ablation_lambda2.{pdf,png}, figures/IEMOCAP_ablation_lambda3.{pdf,png}
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LAMBDAS = [0, 0.25, 0.5, 0.75, 1]
# test (WA, WF1) for lambda2 in LAMBDAS at lambda3 = 0.5
VARY_L2 = [(68.64, 68.25), (71.39, 71.40), (70.39, 70.34), (70.39, 70.31), (70.10, 70.03)]
# test (WA, WF1) for lambda3 in LAMBDAS at lambda2 = 0.25
VARY_L3 = [(69.69, 69.63), (69.56, 69.49), (71.39, 71.40), (70.53, 70.35), (70.41, 70.27)]
SERIES = ((r"WA$\uparrow$", "#2a78d6", "o"), (r"WF1$\uparrow$", "#eb6834", "s"))   # blue circles, orange squares; ↑ = higher is better


def plot(values, xlabel, chosen, out):
    """Wide academic figure (4.6 x 2.4 in): serif (STIX, Times-like), ticks inside on the bottom and left axes."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 11, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "ytick.minor.size": 2, "xtick.minor.visible": False,
        "ytick.minor.visible": True, "legend.fontsize": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.6, 2.4))   # wide, like the paper figure it imitates
    ax.axvline(chosen, color="0.55", ls="--", lw=0.8, zorder=1)
    for i, (name, color, marker) in enumerate(SERIES):
        ys = [v[i] for v in values]
        ax.plot(LAMBDAS, ys, color=color, marker=marker, ms=4.5, lw=1.2, mec=color, mfc="white", mew=1.1,
                label=name, zorder=3)
        for x, y in zip(LAMBDAS, ys):   # WA above the point, WF1 below: the two curves are close
            ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 5.5 if i == 0 else -5.5), textcoords="offset points",
                        ha="center", va="bottom" if i == 0 else "top", fontsize=9.5, color=color, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    ax.set_xticks(LAMBDAS)
    ax.set_xticklabels([f"{v:g}" for v in LAMBDAS])
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(67.6, 72.1)
    ax.set_yticks([68, 69, 70, 71, 72])                    # labelled every 1%, unlabelled minor ticks every 0.5%
    ax.yaxis.set_minor_locator(plt.MultipleLocator(0.5))
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("Performance (%)", fontsize=12)
    ax.grid(True, axis="y", ls=":", lw=0.5, color="0.8", zorder=0)
    ax.legend(loc="lower right", frameon=True, fancybox=False, edgecolor="black", framealpha=1,
              borderpad=0.4, handlelength=2.2).get_frame().set_linewidth(0.6)
    fig.tight_layout(pad=0.3)
    for ext, dpi in (("pdf", None), ("png", 600)):
        fig.savefig(f"{out}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", f"{out}.pdf", f"{out}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plot(VARY_L2, r"$\lambda_1$ (unimodal CE loss weight)", 0.25, os.path.join(args.out_dir, "IEMOCAP_ablation_lambda2"))
    plot(VARY_L3, r"$\lambda_2$ (collaborative KL loss weight)", 0.5, os.path.join(args.out_dir, "IEMOCAP_ablation_lambda3"))


if __name__ == "__main__":
    main()
