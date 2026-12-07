"""Cross-fitted encoder features for IEMOCAP: every training utterance gets text / audio features from encoders that
were fine-tuned WITHOUT its session, so DiMMER is trained on features as noisy as the test features.

  python scripts/assemble_crossfit_feats.py --full feats/iemocap_rft_aft.pkl \
      --text feats/cf/text_k{k}.pkl --audio feats/cf/audio_k{k}.pkl --out feats/iemocap_cf_aft.pkl
Sessions 1-4: text / audio from the fold-k encoders (fine-tuned on the other three of sessions 1-4).
Session 5 (test): the full encoders (fine-tuned on sessions 1-4), unchanged. Visual (frozen CLIP) unchanged.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dimmer.data import session_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--text", required=True, help="pattern with {k}")
    ap.add_argument("--audio", default=None, help="pattern with {k}; omitted: audio kept from --full")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test_session", type=int, default=5)
    args = ap.parse_args()
    data = pickle.load(open(args.full, "rb"))
    folds = sorted({session_of(d) for d in data["dialogues"]} - {args.test_session})
    for k in folds:
        T = pickle.load(open(args.text.format(k=k), "rb"))["dialogues"]
        A = pickle.load(open(args.audio.format(k=k), "rb"))["dialogues"] if args.audio else None
        n = 0
        for did, x in data["dialogues"].items():
            if session_of(did) == k:
                assert T[did]["utt_ids"] == x["utt_ids"]
                x["text"] = T[did]["text"]
                if A is not None:
                    assert A[did]["utt_ids"] == x["utt_ids"]
                    x["audio"] = A[did]["audio"]
                n += 1
        print(f"session {k}: {n} dialogues from the fold-{k} encoders")
    data["encoders"] = {**data.get("encoders", {}), "crossfit": vars(args)}
    pickle.dump(data, open(args.out, "wb"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
