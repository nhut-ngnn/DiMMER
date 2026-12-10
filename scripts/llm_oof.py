"""Turn the held-out-fold probabilities of cross-fitted llm_erc.py runs (--fold k) into oof.npz files, the
teacher format of scripts/train.py --distill (one (n_utt, C) array per train dialogue, NaN rows for unlabelled).

  python scripts/llm_oof.py --data feats/meld_mtext_wavlm_aux.pkl --runs runs/llm_erc/meld_q7_cf*
  python scripts/train.py ... --distill 'runs/llm_erc/meld_q7_cf*'
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    data = pickle.load(open(args.data, "rb"))
    u2d = {u: (did, i) for did, x in data["dialogues"].items() for i, u in enumerate(x["utt_ids"])}
    for r in args.runs:
        z = np.load(f"{r}/probs.npz")
        out = {}
        for u, p in zip(z["train_uids"], z["train_probs"]):
            did, i = u2d[str(u)]
            if did not in out:
                out[did] = np.full((len(data["dialogues"][did]["utt_ids"]), p.shape[0]), np.nan, np.float32)
            out[did][i] = p
        dids = sorted(out)
        probs = np.empty(len(dids), dtype=object)
        probs[:] = [out[d] for d in dids]
        np.savez(f"{r}/oof.npz", dids=np.array(dids, dtype=object), probs=probs)
        print(f"{r}: {len(dids)} dialogues")


if __name__ == "__main__":
    main()
