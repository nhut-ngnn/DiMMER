"""Mean +- std of the test metrics of several runs, grouped by the --tag of train.py.

  python scripts/summarize_runs.py runs/upgrade
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory holding the run directories")
    args = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.root, "*", "summary.json"))):
        cfg = json.load(open(os.path.join(os.path.dirname(f), "config.json")))
        tag = f"{cfg['args']['dataset']}:{cfg['args']['tag'] or 'default'}"
        sm = json.load(open(f))
        groups[tag].append({**sm["test"], "valid_wf1": sm.get("select_wf1", sm.get("valid", {}).get("wf1", float("nan")))})
    print(f"{'config':40s} {'n':>2s} {'WA':>13s} {'UA':>13s} {'WF1':>13s} {'valid WF1':>13s}")
    for tag, rs in sorted(groups.items()):
        cells = []
        for k in ("wa", "ua", "wf1", "valid_wf1"):
            v = np.array([r[k] for r in rs])
            cells.append(f"{v.mean():6.2f}±{v.std(ddof=1) if len(v) > 1 else 0:4.2f}")
        print(f"{tag:40s} {len(rs):2d} " + " ".join(f"{c:>13s}" for c in cells))


if __name__ == "__main__":
    main()
