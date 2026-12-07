"""Seed ensembles: for every config (run name without seed / timestamp), average the test class probabilities of
all its seeds (best_probs.npz from scripts/train.py or scripts/train_baseline.py) and score the average.
No selection on test: every seed of a config is used, each at its valid-selected epoch.

  python scripts/ensemble_seeds.py runs/upgrade --match 'cf_aft'
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def score(y, prob):
    p = prob.argmax(-1)
    return (100 * accuracy_score(y, p), 100 * balanced_accuracy_score(y, p), 100 * f1_score(y, p, average="weighted"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--match", default="", help="regex on the config name")
    ap.add_argument("--min_seeds", type=int, default=5)
    ap.add_argument("--pool", default=None,
                    help="name: average ALL matching configs as one ensemble (e.g. several text encoders); the "
                         "configs and the regex must be fixed before looking at test")
    args = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.run_dir, "*", "best_probs.npz"))):
        run = os.path.basename(os.path.dirname(f))
        if not os.path.exists(os.path.join(os.path.dirname(f), "summary.json")):
            continue
        m = re.match(r"(.+)_seed(\d+)_\d{8}-\d{6}$", run)
        if m and re.search(args.match, m.group(1)):
            groups[args.pool or m.group(1)].append(f)
    print(f"{'config':45s} {'n':>2s} {'single WF1':>13s} {'ens WA':>7s} {'ens UA':>7s} {'ens WF1':>8s} {'gain':>6s}  ens valid WF1")
    for cfg in sorted(groups):
        fs = groups[cfg]
        if len(fs) < args.min_seeds:
            continue
        zs = [np.load(f) for f in fs]
        y = zs[0]["test_y"]
        assert all(np.array_equal(z["test_y"], y) for z in zs), cfg
        single = np.array([score(y, z["test_probs"])[2] for z in zs])
        wa, ua, wf1 = score(y, np.mean([z["test_probs"] for z in zs], 0))
        vwf1 = (score(zs[0]["valid_y"], np.mean([z["valid_probs"] for z in zs], 0))[2]
                if all("valid_probs" in z for z in zs) else float("nan"))
        print(f"{cfg:45s} {len(fs):2d} {single.mean():6.2f}±{single.std():4.2f} {wa:7.2f} {ua:7.2f} {wf1:8.2f} "
              f"{wf1 - single.mean():+6.2f}  valid {vwf1:6.2f}")


if __name__ == "__main__":
    main()
