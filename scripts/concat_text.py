"""Concatenate the text features of several feature pickles (same dialogues / utterances; audio and visual from the
first): one model then sees several text encoders at once (multi-view text input).

  python scripts/concat_text.py --inputs feats/meld_rft_wavlm.pkl feats/meld_rob0_wavlm.pkl ... --out feats/meld_mtext.pkl
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = [pickle.load(open(f, "rb")) for f in args.inputs]
    out = data[0]
    for did, x in out["dialogues"].items():
        for d in data[1:]:
            assert d["dialogues"][did]["utt_ids"] == x["utt_ids"], did
            assert d["dialogues"][did]["labels"] == x["labels"], did
        x["text"] = np.concatenate([np.asarray(d["dialogues"][did]["text"], dtype=np.float32) for d in data], -1)
    out["dims"] = {**out["dims"], "text": sum(d["dims"]["text"] for d in data)}
    out["encoders"] = {**out.get("encoders", {}), "concat_text": args.inputs}
    pickle.dump(out, open(args.out, "wb"))
    print(f"saved {args.out}: text dim {out['dims']['text']}, {len(out['dialogues'])} dialogues")


if __name__ == "__main__":
    main()
