"""Valid-fitted decision biases (post-hoc, no retraining, test never used for fitting).

WF1 weighs every class by its support, and a model trained with CE is not tuned to the WF1 decision rule. For each
run we fit one bias per class on the VALID split and apply it unchanged to test:

    y_hat = argmax_c  log p(c | x) + b_c,      b = argmax_b WF1_valid(b)   (coordinate ascent on a grid, b_0 = 0)

The same procedure is applied to every config (DiMMER and the baselines), so the comparison stays fair. Seed
ensembles: b is fitted on the averaged valid probabilities and applied to the averaged test probabilities.

  python scripts/calibrate_bias.py runs/upgrade --match 'meld_mt'
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score

GRID = np.round(np.arange(-2.0, 2.0001, 0.1), 2)


def wf1(y, s):
    return 100 * f1_score(y, s.argmax(-1), average="weighted")


def fit_bias(y, logp, sweeps=3):
    C = logp.shape[1]
    b = np.zeros(C)
    best = wf1(y, logp)
    for _ in range(sweeps):
        changed = False
        for c in range(1, C):        # b_0 fixed: only C-1 degrees of freedom
            for g in GRID:
                t = b.copy()
                t[c] = g
                v = wf1(y, logp + t)
                if v > best + 1e-9 or (abs(v - best) <= 1e-9 and abs(g) < abs(b[c])):
                    if v > best + 1e-9:
                        changed = True
                    best, b = v, t
        if not changed:
            break
    return b, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--match", default="")
    ap.add_argument("--min_seeds", type=int, default=5)
    args = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.run_dir, "*", "best_probs.npz"))):
        run = os.path.basename(os.path.dirname(f))
        if not os.path.exists(os.path.join(os.path.dirname(f), "summary.json")):
            continue
        m = re.match(r"(.+)_seed(\d+)_\d{8}-\d{6}$", run)
        if m and re.search(args.match, m.group(1)):
            groups[m.group(1)].append(f)
    print(f"{'config':48s} {'n':>2s} {'single':>12s} {'single+b':>12s} {'ens':>6s} {'ens+b':>6s}")
    for cfg in sorted(groups):
        zs = [np.load(f) for f in groups[cfg]]
        if len(zs) < args.min_seeds or not all("valid_probs" in z for z in zs):
            continue
        yt, yv = zs[0]["test_y"], zs[0]["valid_y"]
        lg = lambda p: np.log(np.clip(p, 1e-8, None))  # noqa: E731
        raw, cal = [], []
        for z in zs:
            b, _ = fit_bias(yv, lg(z["valid_probs"]))
            raw.append(wf1(yt, lg(z["test_probs"])))
            cal.append(wf1(yt, lg(z["test_probs"]) + b))
        pv = lg(np.mean([z["valid_probs"] for z in zs], 0))
        pt = lg(np.mean([z["test_probs"] for z in zs], 0))
        b, _ = fit_bias(yv, pv)
        raw, cal = np.array(raw), np.array(cal)
        print(f"{cfg:48s} {len(zs):2d} {raw.mean():6.2f}±{raw.std():4.2f} {cal.mean():6.2f}±{cal.std():4.2f} "
              f"{wf1(yt, pt):6.2f} {wf1(yt, pt + b):6.2f}")


if __name__ == "__main__":
    main()
