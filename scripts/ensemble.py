"""Average the class probabilities of several runs (best_probs.npz written by train.py).

Runs are ranked on VALID weighted-F1 and the top-k are averaged; k is also chosen on valid. All runs must
share the same valid / test dialogues (same --loso_session, --valid_ratio and --split_seed).

  python scripts/ensemble.py runs/iemocap_final_seed*
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score


def scores(y, probs):
    """-> WA (accuracy), UA (mean per-class recall), WF1 (weighted F1), in %."""
    p = probs.argmax(-1)
    return (100 * accuracy_score(y, p), 100 * balanced_accuracy_score(y, p),
            100 * f1_score(y, p, average="weighted"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--k", type=int, default=0, help="number of runs to average (0 = choose on valid)")
    args = ap.parse_args()

    runs = []
    for r in args.runs:
        f = os.path.join(r, "best_probs.npz")
        if os.path.exists(f):
            z = np.load(f)
            runs.append((scores(z["valid_y"], z["valid_probs"])[2], r, z))
    if not runs:
        raise SystemExit("no best_probs.npz found")
    runs.sort(key=lambda t: -t[0])
    vy, ty = runs[0][2]["valid_y"], runs[0][2]["test_y"]
    for _, r, z in runs:
        assert np.array_equal(z["valid_y"], vy) and np.array_equal(z["test_y"], ty), f"{r}: different split"

    print(f"{'k':>3} | {'valid WA / UA / WF1':>22s} | {'test WA / UA / WF1':>22s}")
    best_k, best_v = 1, -1
    for k in range(1, len(runs) + 1):
        vp = np.mean([z["valid_probs"] for _, _, z in runs[:k]], 0)
        tp = np.mean([z["test_probs"] for _, _, z in runs[:k]], 0)
        (va, vu, vf), (ta, tu, tf) = scores(vy, vp), scores(ty, tp)
        print(f"{k:3d} | {va:6.2f} / {vu:6.2f} / {vf:6.2f} | {ta:6.2f} / {tu:6.2f} / {tf:6.2f}")
        if vf > best_v:
            best_k, best_v = k, vf
    k = args.k or best_k
    tp = np.mean([z["test_probs"] for _, _, z in runs[:k]], 0)
    ta, tu, tf = scores(ty, tp)
    print(f"\nensemble of the top {k} runs ({'given' if args.k else 'chosen on valid'}): "
          f"test WA {ta:.2f} | UA {tu:.2f} | WF1 {tf:.2f}")
    names = list(runs[0][2]["label_names"]) if "label_names" in runs[0][2] else None
    print(classification_report(ty, tp.argmax(-1), labels=list(range(tp.shape[1])), digits=4,
                                zero_division=0, target_names=names))
    print("members:", json.dumps([r for _, r, _ in runs[:k]], indent=1))


if __name__ == "__main__":
    main()
