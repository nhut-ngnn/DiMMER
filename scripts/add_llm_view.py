"""Append LLM last-token features (scripts/llm_erc.py feats.npz) to the text features of a feature pickle.

Several feats.npz may be given (e.g. cross-fitted folds + the full model): for every utterance the first file that
holds it wins, so list fold files before the full-model file.

  python scripts/add_llm_view.py --base feats/meld_mtext_wavlm_aux.pkl \
      --feats runs/llm_erc/meld_q7_s0/feats.npz --out feats/meld_mtext_llm.pkl
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--feats", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replace", action="store_true", help="LLM features replace the text features")
    args = ap.parse_args()
    table = {}
    for f in args.feats:
        z = np.load(f)
        for s in ("train", "valid", "test"):
            if f"{s}_feats" not in z.files:
                continue
            for u, v in zip(z[f"{s}_uids"], z[f"{s}_feats"]):
                table.setdefault(str(u), v.astype(np.float32))
    dim = len(next(iter(table.values())))
    data = pickle.load(open(args.base, "rb"))
    miss = 0
    for did, x in data["dialogues"].items():
        rows = []
        for u in x["utt_ids"]:
            v = table.get(u)
            if v is None:
                miss += 1
                v = np.zeros(dim, np.float32)
            rows.append(v)
        x["text"] = (np.stack(rows) if args.replace
                     else np.concatenate([np.asarray(x["text"], np.float32), np.stack(rows)], -1))
    data["dims"] = {**data["dims"], "text": dim if args.replace else data["dims"]["text"] + dim}
    data["encoders"] = {**data.get("encoders", {}), "llm_view": args.feats}
    pickle.dump(data, open(args.out, "wb"))
    print(f"saved {args.out}: text dim {data['dims']['text']}, {miss} utterances without LLM features")


if __name__ == "__main__":
    main()
