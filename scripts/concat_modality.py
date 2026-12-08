"""Append the features of one modality from other pickles to a base pickle (same utterances): multi-view input for
that modality. Labels, speakers, auxiliary labels and the other modalities come from the base pickle.

  python scripts/concat_modality.py --base feats/iemocap_cf_aft_aux.pkl --mod audio \
      --add feats/iemocap_rft_wavlm.pkl --out feats/iemocap_ma_cf_aux.pkl
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--mod", required=True, choices=["text", "audio", "visual"])
    ap.add_argument("--add", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = pickle.load(open(args.base, "rb"))
    adds = [pickle.load(open(f, "rb")) for f in args.add]
    for did, x in out["dialogues"].items():
        parts = [np.asarray(x[args.mod], dtype=np.float32)]
        for d in adds:   # matched by utterance id (the base may hold a subset, e.g. IEMOCAP 4-class)
            y = d["dialogues"][did]
            row = {u: i for i, u in enumerate(y["utt_ids"])}
            parts.append(np.asarray(y[args.mod], dtype=np.float32)[[row[u] for u in x["utt_ids"]]])
        x[args.mod] = np.concatenate(parts, -1)
    out["dims"] = {**out["dims"], args.mod: out["dims"][args.mod] + sum(d["dims"][args.mod] for d in adds)}
    out["encoders"] = {**out.get("encoders", {}), f"concat_{args.mod}": [args.base] + args.add}
    pickle.dump(out, open(args.out, "wb"))
    print(f"saved {args.out}: {args.mod} dim {out['dims'][args.mod]}, {len(out['dialogues'])} dialogues")


if __name__ == "__main__":
    main()
