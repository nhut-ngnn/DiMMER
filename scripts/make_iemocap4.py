"""IEMOCAP 4-class features (ang / hap+exc / neu / sad) from 6-class features, no re-extraction.

  python scripts/make_iemocap4.py feats/iemocap_rft_aft.pkl feats/iemocap4_rft_aft.pkl            # standard
  python scripts/make_iemocap4.py feats/iemocap_rft_aft.pkl feats/iemocap4ctx_rft_aft.pkl --keep_context

Standard protocol: 'exc' is merged into 'hap' and 'fru' utterances are removed from the dialogues.
--keep_context: 'fru' utterances stay in the dialogue as unlabelled context (label -1: not trained on, not
scored), so the model still sees their text/audio/video but never their label.
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np

NEW = ["hap", "sad", "neu", "ang"]
MAP = {"hap": "hap", "exc": "hap", "sad": "sad", "neu": "neu", "ang": "ang"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep_context", action="store_true")
    args = ap.parse_args()
    data = pickle.load(open(args.src, "rb"))
    old = list(data["label_names"])
    assert set(old) == {"hap", "sad", "neu", "ang", "exc", "fru"}, old
    remap = np.array([NEW.index(MAP[n]) if n in MAP else -1 for n in old])

    dias, n_kept, n_ctx = {}, 0, 0
    for did, x in data["dialogues"].items():
        y = np.array([remap[l] if l >= 0 else -1 for l in x["labels"]], dtype=np.int64)
        if args.keep_context:
            keep = np.ones(len(y), bool)
        else:
            keep = y >= 0
        if not keep.any():
            continue
        x2 = dict(x)
        for k in ("text", "audio", "visual"):
            x2[k] = np.asarray(x[k])[keep]
        x2["speakers"] = [s for s, k in zip(x["speakers"], keep) if k]
        x2["utt_ids"] = [u for u, k in zip(x["utt_ids"], keep) if k]
        x2["labels"] = [int(l) for l in y[keep]]
        n_kept += int((y[keep] >= 0).sum())
        n_ctx += int((y[keep] < 0).sum())
        dias[did] = x2

    out = dict(data)
    out["dialogues"] = dias
    out["label_names"] = NEW
    out["splits"] = {k: [d for d in v if d in dias] for k, v in data["splits"].items()}
    pickle.dump(out, open(args.dst, "wb"))
    cnt = np.bincount([l for x in dias.values() for l in x["labels"] if l >= 0], minlength=4)
    print(f"saved {args.dst}: {len(dias)} dialogues, {n_kept} labelled utterances "
          f"({dict(zip(NEW, cnt.tolist()))}), {n_ctx} unlabelled context utterances")


if __name__ == "__main__":
    main()
