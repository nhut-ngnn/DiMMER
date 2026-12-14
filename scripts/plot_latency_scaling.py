"""Latency vs utterances per dialogue, one panel per device, from JSON files of
`infer_jetson.py --lengths 10,20,50,100,150,200 --out <file>` (run once per device).

  python scripts/plot_latency_scaling.py results/jetson_orin.json:"Jetson AGX Orin" \\
      results/jetson_thor.json:"Jetson AGX Thor" --out figures/latency_scaling
  -> figures/latency_scaling.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# legend order and styles: baselines grey with distinct dashes, DiMMER (ours) blue and thicker
STYLE = {
    "corect": ("CORECT", dict(color="0.55", ls=(0, (5, 2)), lw=1.6)),
    "m3net": ("M3NET", dict(color="0.55", ls=(0, (1, 2)), lw=1.8)),
    "digemo": ("DiGemo", dict(color="0.55", ls=(0, (6, 2, 1, 2)), lw=1.6)),
    "dimmer": ("DiMMER", dict(color="#2a78d6", ls="-", lw=2.4)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="result JSON, optionally followed by :<panel title>")
    ap.add_argument("--out", default="figures/latency_scaling", help="path without extension (.pdf and .png)")
    ap.add_argument("--stat", default="latency_ms", choices=["latency_ms", "latency_ms_min"],
                    help="median (default) or minimum of the timed passes")
    ap.add_argument("--vline", type=float, default=50, help="dotted vertical line (e.g. typical dialogue length)")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 11, "axes.linewidth": 0.8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    panels = []
    for item in args.inputs:
        path, _, title = item.partition(":")
        res = json.load(open(path))
        panels.append((title or res["device_info"].get("gpu", os.path.basename(path)), res["results"]))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.0), sharey=True, squeeze=False)
    for ax, (title, results) in zip(axes[0], panels):
        by_model = {r["model"]: r["latency_vs_length"] for r in results if r.get("latency_vs_length")}
        for key, (label, style) in STYLE.items():
            if key in by_model:
                pts = by_model[key]
                ax.plot([p["utterances"] for p in pts], [p[args.stat] for p in pts], marker="o", ms=4.5,
                        label=label, zorder=3 if key == "dimmer" else 2, **style)
        ax.axvline(args.vline, color="0.3", ls=":", lw=0.8, zorder=1)
        ns = sorted({p["utterances"] for pts in by_model.values() for p in pts})
        ax.set_xticks([n for n in (10, 50, 100, 200) if n in ns] or ns)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Utterances per dialogue")
        ax.grid(True, color="0.9", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel(r"Latency (ms) $\downarrow$")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=3)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for ext, dpi in (("pdf", None), ("png", 300)):
        fig.savefig(f"{args.out}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    print("saved", f"{args.out}.pdf", f"{args.out}.png")


if __name__ == "__main__":
    main()
