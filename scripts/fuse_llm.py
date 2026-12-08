"""Late fusion of DiMMER seed-ensemble probabilities with LLM classifier probabilities.

The fusion weight w (p ~ exp((1-w) log p_dimmer + w log p_llm)) is chosen on valid WF1 only; test is scored once.

  python scripts/fuse_llm.py --dimmer 'runs/upgrade/meld_mt_graph_post_crf1_aff05sh05_c05_seed*' \
      --llm runs/llm_erc/meld_q7_s0 [runs/llm_erc/...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def score(y, p):
    q = p.argmax(-1)
    return (100 * accuracy_score(y, q), 100 * balanced_accuracy_score(y, q), 100 * f1_score(y, q, average="weighted"))


def uid_order(data, split):
    out = []
    for did in data["splits"][split]:
        d = data["dialogues"][did]
        out += [u for u, y in zip(d["utt_ids"], d["labels"]) if int(y) >= 0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dimmer", required=True, help="glob of DiMMER run dirs (best_probs.npz)")
    ap.add_argument("--llm", nargs="+", required=True, help="llm_erc.py output dirs (probs.npz), averaged")
    args = ap.parse_args()
    runs = sorted(glob.glob(args.dimmer))
    cfg = json.load(open(os.path.join(runs[0], "config.json")))
    data = pickle.load(open(cfg["args"]["data"], "rb"))
    zs = [np.load(f"{r}/best_probs.npz") for r in runs]
    P = {}
    for s in ("valid", "test"):
        order = uid_order(data, s)
        y = zs[0][f"{s}_y"]
        assert len(order) == len(y)
        pd = np.mean([z[f"{s}_probs"] for z in zs], 0)
        pls = []
        for d in args.llm:
            z = np.load(f"{d}/probs.npz")
            pos = {u: i for i, u in enumerate(z[f"{s}_uids"])}
            ix = np.array([pos[u] for u in order])
            assert np.array_equal(z[f"{s}_y"][ix], y), "label mismatch between DiMMER and LLM order"
            pls.append(z[f"{s}_probs"][ix])
        P[s] = (y, pd, np.mean(pls, 0))
    eps = 1e-8
    fuse = lambda pd, pl, w: np.exp((1 - w) * np.log(pd + eps) + w * np.log(pl + eps))
    ws = np.round(np.arange(0, 1.0001, 0.05), 2)
    vs = [score(P["valid"][0], fuse(P["valid"][1], P["valid"][2], w))[2] for w in ws]
    wb = ws[int(np.argmax(vs))]
    print(f"DiMMER ens ({len(runs)} runs): valid {score(P['valid'][0], P['valid'][1])[2]:.2f} "
          f"test {score(P['test'][0], P['test'][1])}")
    print(f"LLM ({len(args.llm)}):          valid {score(P['valid'][0], P['valid'][2])[2]:.2f} "
          f"test {score(P['test'][0], P['test'][2])}")
    print("valid WF1 by w:", dict(zip(ws.tolist(), np.round(vs, 2).tolist())))
    print(f"fusion w={wb} (chosen on valid {max(vs):.2f}): test WA/UA/WF1 = "
          f"{score(P['test'][0], fuse(P['test'][1], P['test'][2], wb))}")


if __name__ == "__main__":
    main()
