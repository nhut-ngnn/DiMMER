"""Encoder cross-fitting for MELD: training dialogues get text features from a RoBERTa that never saw them.

MELD has a fixed train / dev / test split, so the test features are clean already, but the text encoder was fine-tuned
on the train dialogues and their features are 'too good' (DiMMER then learns to trust them more than it should).
  # 1) K fold manifests: fold-k train dialogues -> split 'test', other train -> 'train', dev -> 'valid' (encoder
  #    selection), MELD test -> 'heldout' (never used by finetune_text.py, only exported)
  python scripts/crossfit_meld.py folds --manifest data/meld/meld.jsonl --k 4 --out_dir data/meld/cf
  # 2) for k: python scripts/finetune_text.py --manifest data/meld/cf/meld_k<k>.jsonl ... --out feats/cf_meld/text_k<k>.pkl
  # 3) train dialogues of fold k <- text of the fold-k encoder; dev / test keep the full encoder's features
  python scripts/crossfit_meld.py assemble --full feats/meld_rft_wavlm.pkl --folds data/meld/cf/folds.json \
      --text 'feats/cf_meld/text_k{k}.pkl' --out feats/meld_cf_wavlm.pkl
Audio (frozen WavLM layers) and visual (frozen CLIP) are not fine-tuned and are kept.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("folds")
    f.add_argument("--manifest", required=True)
    f.add_argument("--k", type=int, default=4)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out_dir", required=True)
    a = sub.add_parser("assemble")
    a.add_argument("--full", required=True)
    a.add_argument("--folds", required=True)
    a.add_argument("--text", required=True, help="pattern with {k}")
    a.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.cmd == "folds":
        rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
        train = sorted({r["dialogue_id"] for r in rows if r["split"] == "train"})
        random.Random(args.seed).shuffle(train)
        fold = {d: 1 + i % args.k for i, d in enumerate(train)}
        os.makedirs(args.out_dir, exist_ok=True)
        json.dump(fold, open(os.path.join(args.out_dir, "folds.json"), "w"))
        for k in range(1, args.k + 1):
            with open(os.path.join(args.out_dir, f"meld_k{k}.jsonl"), "w", encoding="utf-8") as o:
                for r in rows:
                    s = r["split"]
                    if s == "train" and fold[r["dialogue_id"]] == k:
                        s = "test"
                    elif s == "test":
                        s = "heldout"
                    o.write(json.dumps({**r, "split": s}, ensure_ascii=False) + "\n")
            print(f"fold {k}: {sum(v == k for v in fold.values())} held-out train dialogues")
        return

    data = pickle.load(open(args.full, "rb"))
    fold = json.load(open(args.folds))
    for k in sorted(set(fold.values())):
        T = pickle.load(open(args.text.format(k=k), "rb"))["dialogues"]
        n = 0
        for did, x in data["dialogues"].items():
            if fold.get(did) == k:
                assert T[did]["utt_ids"] == x["utt_ids"]
                x["text"] = T[did]["text"]
                n += 1
        print(f"fold {k}: {n} train dialogues from the fold-{k} text encoder")
    assert sum(1 for d in data["dialogues"] if d in fold) == len(fold)
    data["encoders"] = {**data.get("encoders", {}), "crossfit": vars(args)}
    pickle.dump(data, open(args.out, "wb"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
