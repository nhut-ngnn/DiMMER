"""Attach the auxiliary labels that ship with the datasets to a feature pickle (by utterance id):
  IEMOCAP: dimensional valence / arousal / dominance (EmoEvaluation, 1-5 scale) -> x['vad'] (N, 3), (v - 3) / 2
  MELD:    sentiment (negative / neutral / positive, *_sent_emo.csv)          -> x['sent'] (N,)
No other data: these annotations come with the corpora.

  python scripts/add_aux_labels.py --data feats/iemocap_cf_aft.pkl --iemocap_root /workspace/raw/IEMOCAP_full_release \
      --out feats/iemocap_cf_aft_aux.pkl
  python scripts/add_aux_labels.py --data feats/meld_mtext_wavlm.pkl --meld_root /workspace/raw/MELD.Raw --out ...
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import pickle
import re

import numpy as np

SENT = {"negative": 0, "neutral": 1, "positive": 2}


def iemocap_vad(root):
    out = {}
    for f in glob.glob(os.path.join(root, "Session*", "dialog", "EmoEvaluation", "*.txt")):
        for line in open(f, encoding="utf-8", errors="ignore"):
            m = re.match(r"\[[\d.]+ - [\d.]+\]\t(\S+)\t\S+\t\[([\d.]+), ([\d.]+), ([\d.]+)\]", line)
            if m:
                out[m.group(1)] = [float(m.group(i)) for i in (2, 3, 4)]
    return out


def meld_sent(root):
    out = {}
    for split in ("train", "dev", "test"):
        with open(os.path.join(root, f"{split}_sent_emo.csv"), encoding="utf-8", errors="ignore") as fh:
            for r in csv.DictReader(fh):
                out[(split, int(r["Dialogue_ID"]), int(r["Utterance_ID"]))] = SENT[r["Sentiment"].strip().lower()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iemocap_root")
    ap.add_argument("--meld_root")
    args = ap.parse_args()
    data = pickle.load(open(args.data, "rb"))
    n = miss = 0
    if args.iemocap_root:
        vad = iemocap_vad(args.iemocap_root)
        for x in data["dialogues"].values():
            v = []
            for u in x["utt_ids"]:
                n += 1
                if u in vad:
                    v.append([(a - 3.0) / 2.0 for a in vad[u]])
                else:
                    miss += 1
                    v.append([np.nan] * 3)
            x["vad"] = np.asarray(v, dtype=np.float32)
    else:
        sent = meld_sent(args.meld_root)
        for x in data["dialogues"].values():
            s = []
            for u in x["utt_ids"]:
                n += 1
                m = re.match(r"(train|dev|valid|test)_dia(\d+)_utt(\d+)$", u)
                key = ({"valid": "dev"}.get(m.group(1), m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
                if key in sent:
                    s.append(sent[key])
                else:
                    miss += 1
                    s.append(-1)
            x["sent"] = np.asarray(s, dtype=np.int64)
    print(f"{n} utterances, {miss} without an auxiliary label")
    assert miss < 0.01 * n, miss
    pickle.dump(data, open(args.out, "wb"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
